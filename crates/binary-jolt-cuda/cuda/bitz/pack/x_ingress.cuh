#pragma once

// Xbigint 21-word event packing, prebound count validation on device, and
// word-major gather into BigintPayloadLayout plus 48-byte port side data.
namespace x_ingress {

constexpr unsigned kClasses = 10;
constexpr unsigned kEventWords = 21;
constexpr unsigned kPortSideWords = 6;
constexpr unsigned kMaxLogicalWords = 21;
constexpr unsigned kTile = 256;

struct Launch {
  U events;
  U wide_slab;
  U port_side;
  U tile_counts;
  U failure_latch;
  U live;
  U events_words;
  U tile_count_words;
  U active_rows;
  U wide_bytes;
  uint32_t prebound_counts[kClasses];
  uint32_t class_logical_offset[kClasses];
  uint32_t class_pointer_offset[kClasses];
  uint32_t class_words[kClasses];
  U class_excess_mask[kClasses];
  U class_moduli[kClasses][4];
  uint8_t class_is_inv[kClasses];
  uint8_t class_slack_shift[kClasses];
  uint32_t failure_bit;
};
static_assert(sizeof(Launch) == 664, "x_ingress::Launch ABI");

struct ReplayBigintStream {
  U headers;
  U old_words;
  U deltas;
  U offset;
  uint32_t count;
  uint32_t cls;
  uint32_t old_stride;
  uint32_t pad;
};
static_assert(sizeof(ReplayBigintStream) == 48, "x_ingress::ReplayBigintStream ABI");

struct PackReplayArgs {
  ReplayBigintStream streams[kClasses];
  U events;
  U events_words;
  U active_rows;
  U failure_latch;
  uint32_t stream_count;
  uint32_t failure_bit;
};
static_assert(sizeof(PackReplayArgs) == 520, "x_ingress::PackReplayArgs ABI");

DEVICE_TRACE_FN void latch_fail(U latch_addr, uint32_t bit) {
  if (!latch_addr) return;
  atomicOr(reinterpret_cast<uint32_t*>(latch_addr), bit);
}

DEVICE_TRACE_FN U mul64_hi(U x, U y) { return __umul64hi(x, y); }

DEVICE_TRACE_FN void mul_256(const U a[4], const U b[4], U prod[8]) {
  for (unsigned i = 0; i < 8; ++i) prod[i] = 0;
  for (unsigned i = 0; i < 4; ++i) {
    U carry = 0;
    for (unsigned j = 0; j < 4; ++j) {
      const U lo = a[i] * b[j];
      const U hi = mul64_hi(a[i], b[j]);
      const U s1 = prod[i + j] + lo;
      const U c1 = U(s1 < prod[i + j]);
      const U s2 = s1 + carry;
      const U c2 = U(s2 < s1);
      prod[i + j] = s2;
      carry = hi + c1 + c2;
    }
    prod[i + 4] = carry;
  }
}

DEVICE_TRACE_FN bool ge_5_4(const U r[5], const U m[4]) {
  if (r[4] != 0) return true;
  for (int i = 3; i >= 0; --i) {
    if (r[i] != m[i]) return r[i] > m[i];
  }
  return true;
}

DEVICE_TRACE_FN void sub_5_4(U r[5], const U m[4]) {
  U borrow = 0;
  for (unsigned i = 0; i < 4; ++i) {
    const U sub = m[i] + borrow;
    const U b1 = U(sub < m[i]);
    const U b2 = U(r[i] < sub);
    r[i] -= sub;
    borrow = b1 | b2;
  }
  r[4] -= borrow;
}

DEVICE_TRACE_FN void div_rem_512_256(const U prod[8], const U mod[4], U q[5], U rem[4]) {
  U r[5] = {0, 0, 0, 0, 0};
  for (unsigned i = 0; i < 5; ++i) q[i] = 0;
  for (int bit = 511; bit >= 0; --bit) {
    const U in = (prod[bit >> 6] >> (bit & 63)) & U(1);
    r[4] = (r[4] << 1) | (r[3] >> 63);
    r[3] = (r[3] << 1) | (r[2] >> 63);
    r[2] = (r[2] << 1) | (r[1] >> 63);
    r[1] = (r[1] << 1) | (r[0] >> 63);
    r[0] = (r[0] << 1) | in;
    if (ge_5_4(r, mod)) {
      sub_5_4(r, mod);
      if (bit < 320) q[bit >> 6] |= U(1) << (bit & 63);
    }
  }
  for (unsigned i = 0; i < 4; ++i) rem[i] = r[i];
}

// Computes `slack = (mod - 1) - c`; returns false if `c >= mod`.
DEVICE_TRACE_FN bool compute_slack(const U mod[4], const U c[4], U slack[4]) {
  U borrow = 1;
  for (unsigned i = 0; i < 4; ++i) {
    const U sub = c[i] + borrow;
    const U b1 = U(sub < c[i]);
    const U b2 = U(mod[i] < sub);
    slack[i] = mod[i] - sub;
    borrow = b1 | b2;
  }
  return borrow == 0;
}

DEVICE_TRACE_FN unsigned event_class(const Launch& a, U idx, uint32_t& pointer) {
  if (!a.events || idx >= a.events_words / kEventWords) {
    latch_fail(a.failure_latch, a.failure_bit);
    return kClasses;
  }
  const U* ev = reinterpret_cast<const U*>(a.events) + idx * kEventWords;
  const uint32_t h0 = uint32_t(ev[0]);
  const U cycle = U(h0 & 0x03ffffffu);
  const unsigned cls = unsigned(h0 >> 26);
  pointer = uint32_t(ev[2]);
  // The cycle pointer names the call itself and must fall strictly inside the
  // admitted active row prefix.
  if (cls >= kClasses || cycle >= a.active_rows || (ev[2] >> 32) != 0 || U(pointer) != cycle ||
      ev[19] != 0 || ev[20] != 0) {
    latch_fail(a.failure_latch, a.failure_bit);
    return kClasses;
  }
  const unsigned words = a.class_words[cls];
  if (words == 0 || words > kMaxLogicalWords) {
    latch_fail(a.failure_latch, a.failure_bit);
    return kClasses;
  }
  if (a.class_is_inv[cls] && (ev[15] | ev[16] | ev[17] | ev[18]) != 0) {
    latch_fail(a.failure_latch, a.failure_bit);
    return kClasses;
  }
  return cls;
}

DEVICE_TRACE_FN bool derive_logical_from_view(const U mod[4],
                                              uint8_t is_inv,
                                              uint8_t slack_shift,
                                              U excess_mask,
                                              const U* old_words,
                                              const U* deltas,
                                              U logical[kMaxLogicalWords]) {
  for (unsigned i = 0; i < kMaxLogicalWords; ++i) logical[i] = 0;
  U c_new[4], slack[4], prod[8], q[5], rem[4];
  if (is_inv) {
    const U* b = old_words;
    const U* c_old = old_words + 4;
    for (unsigned k = 0; k < 4; ++k) c_new[k] = c_old[k] ^ deltas[k];
    if (!compute_slack(mod, c_new, slack)) return false;
    mul_256(c_new, b, prod);
    div_rem_512_256(prod, mod, q, rem);
    if (rem[0] != 1 || rem[1] != 0 || rem[2] != 0 || rem[3] != 0 || q[4] != 0) return false;
    for (unsigned k = 0; k < 4; ++k) {
      logical[k] = b[k];
      logical[4 + k] = c_new[k];
      logical[8 + k] = slack[k];
      logical[12 + k] = q[k];
    }
    return (logical[15] & excess_mask) == 0;
  }
  const U* lhs = old_words;
  const U* rhs = old_words + 4;
  const U* c_old = old_words + 8;
  for (unsigned k = 0; k < 4; ++k) c_new[k] = c_old[k] ^ deltas[k];
  if (!compute_slack(mod, c_new, slack)) return false;
  mul_256(lhs, rhs, prod);
  div_rem_512_256(prod, mod, q, rem);
  if (rem[0] != c_new[0] || rem[1] != c_new[1] || rem[2] != c_new[2] || rem[3] != c_new[3]) {
    return false;
  }
  for (unsigned k = 0; k < 4; ++k) {
    logical[k] = lhs[k];
    logical[4 + k] = rhs[k];
    logical[8 + k] = c_new[k];
    logical[12 + k] = slack[k];
  }
  const unsigned s = slack_shift;
  if (s == 0) {
    for (unsigned k = 0; k < 5; ++k) logical[16 + k] = q[k];
  } else {
    if (s >= 64 || (slack[3] >> (64 - s)) != 0) return false;
    logical[15] |= q[0] << (64 - s);
    for (unsigned k = 0; k < 4; ++k) {
      logical[16 + k] = (q[k] >> s) | (q[k + 1] << (64 - s));
    }
    logical[20] = q[4] >> s;
  }
  return (logical[20] & excess_mask) == 0;
}

DEVICE_TRACE_FN bool derive_logical(const Launch& a, unsigned cls, const U* ev, U logical[kMaxLogicalWords]) {
  return derive_logical_from_view(
      a.class_moduli[cls],
      a.class_is_inv[cls],
      a.class_slack_shift[cls],
      a.class_excess_mask[cls],
      ev + 7,
      ev + 3,
      logical);
}

DEVICE_TRACE_FN void write_event(const Launch& a, U idx, unsigned cls, uint32_t pointer, U dst) {
  const U count = U(a.prebound_counts[cls]);
  const unsigned words = a.class_words[cls];
  const U logical_off = U(a.class_logical_offset[cls]);
  const U ptr_off = U(a.class_pointer_offset[cls]);
  if (dst >= count || logical_off + count * words * sizeof(U) > a.wide_bytes ||
      ptr_off + count * sizeof(uint32_t) > a.wide_bytes) {
    latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  const U* ev = reinterpret_cast<const U*>(a.events) + idx * kEventWords;
  U logical[kMaxLogicalWords];
  if (!derive_logical(a, cls, ev, logical)) {
    latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  uint8_t* wide = reinterpret_cast<uint8_t*>(a.wide_slab);
  for (unsigned w = 0; w < words; ++w) {
    reinterpret_cast<U*>(wide + logical_off)[U(w) * count + dst] = logical[w];
  }
  reinterpret_cast<uint32_t*>(wide + ptr_off)[dst] = pointer;
  // 48-byte port side data: three u32 bases padded to two words, then four deltas.
  U* side = reinterpret_cast<U*>(a.port_side) + idx * kPortSideWords;
  const uint32_t base0 = uint32_t(ev[0] >> 32);
  const uint32_t base1 = uint32_t(ev[1]);
  const uint32_t base2 = uint32_t(ev[1] >> 32);
  side[0] = U(base0) | (U(base1) << 32);
  side[1] = U(base2);
  for (unsigned k = 0; k < 4; ++k) side[2 + k] = ev[3 + k];
}

DEVICE_TRACE_FN void pack_replay_entry(const PackReplayArgs& a, const ReplayBigintStream& s, U i) {
  if (!a.events || !s.headers || !s.old_words || !s.deltas || s.cls >= kClasses ||
      (s.old_stride != 8 && s.old_stride != 12) ||
      (s.offset + i + 1) * kEventWords > a.events_words) {
    latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  const uint32_t* h = reinterpret_cast<const uint32_t*>(s.headers) + 4 * i;
  const U* d = reinterpret_cast<const U*>(s.deltas) + 4 * i;
  const U* o = reinterpret_cast<const U*>(s.old_words) + U(s.old_stride) * i;
  const U cycle = U(h[0] & 0x03ffffffu);
  if (cycle >= a.active_rows) {
    latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  U* ev = reinterpret_cast<U*>(a.events) + (s.offset + i) * kEventWords;
  ev[0] = (cycle | (U(s.cls) << 26)) | (U(h[1]) << 32);
  ev[1] = U(h[2]) | (U(h[3]) << 32);
  ev[2] = cycle;
  for (unsigned k = 0; k < 4; ++k) ev[3 + k] = d[k];
  for (unsigned k = 0; k < s.old_stride; ++k) ev[7 + k] = o[k];
  for (unsigned k = 7 + s.old_stride; k < kEventWords; ++k) ev[k] = 0;
}

__global__ void x_ingress_census(Launch a) {
  __shared__ unsigned counts[kClasses];
  if (threadIdx.x < kClasses) counts[threadIdx.x] = 0;
  __syncthreads();
  const U idx = U(blockIdx.x) * kTile + threadIdx.x;
  if (idx < a.live) {
    uint32_t ptr = 0;
    const unsigned cls = event_class(a, idx, ptr);
    if (cls < kClasses) atomicAdd(counts + cls, 1u);
  }
  __syncthreads();
  if (threadIdx.x < kClasses) {
    const U slot = U(blockIdx.x) * kClasses + threadIdx.x;
    if (slot < a.tile_count_words) {
      reinterpret_cast<uint32_t*>(a.tile_counts)[slot] = counts[threadIdx.x];
    } else {
      latch_fail(a.failure_latch, a.failure_bit);
    }
  }
}

__global__ void x_ingress_prefix(Launch a, U tiles) {
  const unsigned cls = threadIdx.x;
  if (cls >= kClasses) return;
  if (tiles * kClasses > a.tile_count_words || a.live > a.events_words / kEventWords) {
    latch_fail(a.failure_latch, a.failure_bit);
    return;
  }
  auto* tc = reinterpret_cast<uint32_t*>(a.tile_counts);
  U total = 0;
  for (U t = 0; t < tiles; ++t) {
    const U c = U(tc[t * kClasses + cls]);
    tc[t * kClasses + cls] = uint32_t(total);
    total += c;
  }
  if (total != U(a.prebound_counts[cls])) latch_fail(a.failure_latch, a.failure_bit);
}

__global__ void x_ingress_scatter(Launch a) {
  __shared__ unsigned warp_counts[8 * kClasses];
  const unsigned tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const U idx = U(blockIdx.x) * kTile + tid;
  uint32_t ptr = 0;
  const unsigned cls = idx < a.live ? event_class(a, idx, ptr) : kClasses;
  unsigned same = 0;
  for (unsigned c = 0; c < kClasses; ++c) {
    const unsigned votes = __ballot_sync(0xffffffffu, cls == c);
    if (lane == 0) warp_counts[warp * kClasses + c] = __popc(votes);
    if (cls == c) same = votes;
  }
  __syncthreads();
  if (cls < kClasses) {
    const U slot = U(blockIdx.x) * kClasses + cls;
    if (slot >= a.tile_count_words) {
      latch_fail(a.failure_latch, a.failure_bit);
      return;
    }
    U rank = __popc(same & ((1u << lane) - 1));
    for (unsigned w = 0; w < warp; ++w) rank += warp_counts[w * kClasses + cls];
    const U base = U(reinterpret_cast<const uint32_t*>(a.tile_counts)[slot]);
    write_event(a, idx, cls, ptr, base + rank);
  }
}

__global__ void x_pack_replay_kernel(PackReplayArgs a) {
  const unsigned s = blockIdx.y;
  if (s >= a.stream_count || s >= kClasses) return;
  const U i = U(blockIdx.x) * kTile + threadIdx.x;
  if (i < U(a.streams[s].count)) pack_replay_entry(a, a.streams[s], i);
}

extern "C" int binary_jolt_x_pack_replay_launch(const PackReplayArgs* args, void* stream) {
  if (!args || args->stream_count > kClasses) return int(cudaErrorInvalidValue);
  U max_count = 0;
  for (unsigned s = 0; s < args->stream_count; ++s) {
    if (U(args->streams[s].count) > max_count) max_count = U(args->streams[s].count);
  }
  if (!args->stream_count || !max_count) return int(cudaSuccess);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  const unsigned bx = unsigned((max_count + kTile - 1) / kTile);
  x_pack_replay_kernel<<<dim3(bx, args->stream_count, 1), kTile, 0, s>>>(*args);
  return int(cudaGetLastError());
}

extern "C" int binary_jolt_x_ingress_launch(const Launch* args, void* stream) {
  auto s = reinterpret_cast<cudaStream_t>(stream);
  const U tiles = args->live ? (args->live + kTile - 1) / kTile : 0;
  if (tiles) x_ingress_census<<<unsigned(tiles), kTile, 0, s>>>(*args);
  x_ingress_prefix<<<1, 32, 0, s>>>(*args, tiles);
  if (tiles) x_ingress_scatter<<<unsigned(tiles), kTile, 0, s>>>(*args);
  return int(cudaGetLastError());
}

struct AdviceRectDesc {
  U row;
  uint32_t start;
  uint32_t end;
  uint32_t first_bit;
  uint32_t width;
  uint16_t column;
  uint16_t log_columns;
  uint32_t pad;
};
static_assert(sizeof(AdviceRectDesc) == 32, "x_ingress::AdviceRectDesc ABI");

struct PtrBlockDesc {
  U row;
  uint32_t start;
  uint32_t end;
  uint32_t col_first;
  uint32_t col_end;
  uint16_t column;
  uint16_t log_columns;
  uint16_t digit_start;
  uint8_t digit_count;
  uint8_t source_slot;
};
static_assert(sizeof(PtrBlockDesc) == 32, "x_ingress::PtrBlockDesc ABI");

struct PtrDigitDesc {
  uint32_t shift;
  uint32_t mask;
  uint32_t ind_start;
  uint32_t pad;
};
static_assert(sizeof(PtrDigitDesc) == 16, "x_ingress::PtrDigitDesc ABI");

struct DeltaSpanDesc {
  U row;
  uint32_t start;
  uint32_t end;
  uint16_t column;
  uint16_t log_columns;
  uint32_t lane_shift;
  uint32_t pad0;
  uint32_t pad1;
};
static_assert(sizeof(DeltaSpanDesc) == 32, "x_ingress::DeltaSpanDesc ABI");

struct ScatterClassArgs {
  U committed_rows;
  U headers;
  U old_words;
  U deltas;
  U fault;
  U advice_rects;
  U ptr_blocks;
  U ptr_digits;
  U delta_spans;
  U total_rows;
  U excess_mask;
  U mod[4];
  U source_max[4];
  uint32_t live;
  uint32_t old_stride;
  uint32_t words;
  uint32_t advice_count;
  uint32_t ptr_block_count;
  uint32_t delta_span_count;
  uint32_t failure_bit;
  uint8_t is_inv;
  uint8_t slack_shift;
  uint8_t expected_flavour;
  uint8_t accessors;
};
static_assert(sizeof(ScatterClassArgs) == 184, "x_ingress::ScatterClassArgs ABI");

DEVICE_TRACE_FN bool or_committed_word(U* committed_rows,
                                       U total_rows,
                                       U row,
                                       unsigned word_col,
                                       U mask) {
  if (row >= total_rows || word_col >= 4u) return false;
  if (mask != 0) {
    atomicOr(reinterpret_cast<unsigned long long*>(committed_rows + row * 4u + word_col),
             static_cast<unsigned long long>(mask));
  }
  return true;
}

__global__ void x_scatter_class_kernel(ScatterClassArgs a) {
  const uint32_t g = blockIdx.x * kTile + threadIdx.x;
  if (g >= a.live) return;
  const bool stride_ok =
      (a.is_inv != 0 && a.accessors == 2u && a.old_stride == 8u) ||
      (a.is_inv == 0 && a.accessors == 3u && a.old_stride == 12u);
  if (!a.committed_rows || !a.headers || !a.old_words || !a.deltas || a.words != 4u || !stride_ok ||
      (a.advice_count != 0 && !a.advice_rects) ||
      (a.ptr_block_count != 0 && (!a.ptr_blocks || !a.ptr_digits)) ||
      (a.delta_span_count != 0 && !a.delta_spans)) {
    latch_fail(a.fault, a.failure_bit);
    return;
  }
  const uint32_t* h = reinterpret_cast<const uint32_t*>(a.headers) + U(g) * 4u;
  const unsigned flavour = unsigned(h[0] >> 26);
  const U cycle = U(h[0] & 0x03ffffffu);
  if (flavour != unsigned(a.expected_flavour) || cycle >= a.source_max[0]) {
    latch_fail(a.fault, a.failure_bit);
    return;
  }
  for (unsigned p = 0; p < a.accessors; ++p) {
    if (U(h[1u + p]) >= a.source_max[1u + p]) {
      latch_fail(a.fault, a.failure_bit);
      return;
    }
  }
  if (a.accessors == 2u && h[3] != 0u) {
    latch_fail(a.fault, a.failure_bit);
    return;
  }
  const U* old_w = reinterpret_cast<const U*>(a.old_words) + U(g) * U(a.old_stride);
  const U* delta_w = reinterpret_cast<const U*>(a.deltas) + U(g) * 4u;
  U logical[kMaxLogicalWords];
  if (!derive_logical_from_view(
          a.mod, a.is_inv, a.slack_shift, a.excess_mask, old_w, delta_w, logical)) {
    latch_fail(a.fault, a.failure_bit);
    return;
  }

  U* committed = reinterpret_cast<U*>(a.committed_rows);
  const AdviceRectDesc* advice = reinterpret_cast<const AdviceRectDesc*>(a.advice_rects);
  for (uint32_t ri = 0; ri < a.advice_count; ++ri) {
    const AdviceRectDesc r = advice[ri];
    if (g < r.start || g >= r.end) continue;
    if (r.log_columns > 8u || unsigned(r.column) + (1u << r.log_columns) > 256u) {
      latch_fail(a.fault, a.failure_bit);
      return;
    }
    const U local_idx = U(g - r.start);
    const U offset = local_idx * U(r.width);
    const U col_mask = (U(1) << r.log_columns) - 1u;
    if (r.log_columns >= 6u && (r.first_bit & 63u) == 0u && (r.width & 63u) == 0u &&
        (r.column & 63u) == 0u) {
      for (uint32_t bit = 0; bit < r.width; bit += 64u) {
        const unsigned src_word = (r.first_bit + bit) >> 6;
        if (src_word >= kMaxLogicalWords) {
          latch_fail(a.fault, a.failure_bit);
          return;
        }
        const U val = logical[src_word];
        if (val == 0u) continue;
        const U pos = offset + U(bit);
        const U row = r.row + (pos >> r.log_columns);
        const unsigned col = unsigned(r.column) + unsigned(pos & col_mask);
        if (!or_committed_word(committed, a.total_rows, row, col >> 6, val)) {
          latch_fail(a.fault, a.failure_bit);
          return;
        }
      }
    } else if (r.log_columns < 6u && (r.first_bit & 63u) == 0u && (r.width & 63u) == 0u &&
               ((r.column & 63u) + (1u << r.log_columns) <= 64u)) {
      const unsigned cols = 1u << r.log_columns;
      const U mask = (U(1) << cols) - 1u;
      const unsigned rows_per_word = 64u / cols;
      const unsigned word_col = unsigned(r.column) >> 6;
      const unsigned bit_shift = unsigned(r.column) & 63u;
      for (uint32_t bit = 0; bit < r.width; bit += 64u) {
        const unsigned src_word = (r.first_bit + bit) >> 6;
        if (src_word >= kMaxLogicalWords) {
          latch_fail(a.fault, a.failure_bit);
          return;
        }
        U rest = logical[src_word];
        if (rest == 0u) continue;
        const U row_base = r.row + ((offset + U(bit)) >> r.log_columns);
        for (unsigned k = 0; k < rows_per_word && rest != 0u; ++k) {
          const U chunk = rest & mask;
          if (chunk != 0u &&
              !or_committed_word(committed, a.total_rows, row_base + U(k), word_col, chunk << bit_shift)) {
            latch_fail(a.fault, a.failure_bit);
            return;
          }
          rest >>= cols;
        }
      }
    } else {
      for (uint32_t bit = 0; bit < r.width; ++bit) {
        const unsigned src_bit = r.first_bit + bit;
        const unsigned src_word = src_bit >> 6;
        if (src_word >= kMaxLogicalWords) {
          latch_fail(a.fault, a.failure_bit);
          return;
        }
        if (((logical[src_word] >> (src_bit & 63u)) & U(1)) == 0u) continue;
        const U pos = offset + U(bit);
        const U row = r.row + (pos >> r.log_columns);
        const unsigned col = unsigned(r.column) + unsigned(pos & col_mask);
        if (!or_committed_word(committed, a.total_rows, row, col >> 6, U(1) << (col & 63u))) {
          latch_fail(a.fault, a.failure_bit);
          return;
        }
      }
    }
  }

  const PtrBlockDesc* blocks = reinterpret_cast<const PtrBlockDesc*>(a.ptr_blocks);
  const PtrDigitDesc* digits = reinterpret_cast<const PtrDigitDesc*>(a.ptr_digits);
  for (uint32_t bi = 0; bi < a.ptr_block_count; ++bi) {
    const PtrBlockDesc b = blocks[bi];
    if (g < b.start || g >= b.end) continue;
    if (b.log_columns > 8u || unsigned(b.column) + (1u << b.log_columns) > 256u ||
        b.source_slot > a.accessors || b.col_end <= b.col_first) {
      latch_fail(a.fault, a.failure_bit);
      return;
    }
    const U value = b.source_slot == 0u ? cycle : U(h[b.source_slot]);
    const U local_idx = U(g - b.start);
    const U stride = U(b.col_end - b.col_first);
    const U base_offset = local_idx * stride;
    const U col_mask = (U(1) << b.log_columns) - 1u;
    for (unsigned di = 0; di < b.digit_count; ++di) {
      const PtrDigitDesc d = digits[unsigned(b.digit_start) + di];
      const U digit = (value >> d.shift) & U(d.mask);
      if (digit == 0u) continue;
      const U indicator = U(d.ind_start) + digit - 1u;
      if (indicator >= U(b.col_first) && indicator < U(b.col_end)) {
        const U pos = base_offset + (indicator - U(b.col_first));
        const U row = b.row + (pos >> b.log_columns);
        const unsigned col = unsigned(b.column) + unsigned(pos & col_mask);
        if (!or_committed_word(committed, a.total_rows, row, col >> 6, U(1) << (col & 63u))) {
          latch_fail(a.fault, a.failure_bit);
          return;
        }
      }
    }
  }

  const DeltaSpanDesc* spans = reinterpret_cast<const DeltaSpanDesc*>(a.delta_spans);
  for (uint32_t si = 0; si < a.delta_span_count; ++si) {
    const DeltaSpanDesc ds = spans[si];
    if (g < ds.start || g >= ds.end) continue;
    if (ds.log_columns > 8u || unsigned(ds.column) + (1u << ds.log_columns) > 256u) {
      latch_fail(a.fault, a.failure_bit);
      return;
    }
    const U local_idx = U(g - ds.start);
    const U first = local_idx << ds.lane_shift;
    const U col_mask = (U(1) << ds.log_columns) - 1u;
    if (ds.log_columns >= 6u && (ds.column & 63u) == 0u) {
      for (unsigned lane = 0; lane < 4u; ++lane) {
        const U word = delta_w[lane];
        if (word == 0u) continue;
        const U pos = first + (U(lane) << 6);
        const U row = ds.row + (pos >> ds.log_columns);
        const unsigned col = unsigned(ds.column) + unsigned(pos & col_mask);
        if (!or_committed_word(committed, a.total_rows, row, col >> 6, word)) {
          latch_fail(a.fault, a.failure_bit);
          return;
        }
      }
    } else if (ds.log_columns < 6u && ((ds.column & 63u) + (1u << ds.log_columns) <= 64u)) {
      const unsigned cols = 1u << ds.log_columns;
      const U mask = (U(1) << cols) - 1u;
      const unsigned rows_per_word = 64u / cols;
      const unsigned word_col = unsigned(ds.column) >> 6;
      const unsigned bit_shift = unsigned(ds.column) & 63u;
      for (unsigned lane = 0; lane < 4u; ++lane) {
        U rest = delta_w[lane];
        if (rest == 0u) continue;
        const U row_base = ds.row + ((first + (U(lane) << 6)) >> ds.log_columns);
        for (unsigned k = 0; k < rows_per_word && rest != 0u; ++k) {
          const U chunk = rest & mask;
          if (chunk != 0u &&
              !or_committed_word(committed, a.total_rows, row_base + U(k), word_col, chunk << bit_shift)) {
            latch_fail(a.fault, a.failure_bit);
            return;
          }
          rest >>= cols;
        }
      }
    } else {
      for (unsigned lane = 0; lane < 4u; ++lane) {
        const U word = delta_w[lane];
        if (word == 0u) continue;
        for (unsigned bit = 0; bit < 64u; ++bit) {
          if (((word >> bit) & U(1)) == 0u) continue;
          const U pos = first + (U(lane) << 6) + U(bit);
          const U row = ds.row + (pos >> ds.log_columns);
          const unsigned col = unsigned(ds.column) + unsigned(pos & col_mask);
          if (!or_committed_word(committed, a.total_rows, row, col >> 6, U(1) << (col & 63u))) {
            latch_fail(a.fault, a.failure_bit);
            return;
          }
        }
      }
    }
  }
}

extern "C" int binary_jolt_x_scatter_bands_launch(const ScatterClassArgs* args, void* stream) {
  if (!args) return int(cudaErrorInvalidValue);
  if (args->live == 0u) return int(cudaSuccess);
  auto s = reinterpret_cast<cudaStream_t>(stream);
  const unsigned blocks = (args->live + kTile - 1u) / kTile;
  x_scatter_class_kernel<<<blocks, kTile, 0, s>>>(*args);
  return int(cudaGetLastError());
}

}  // namespace x_ingress
