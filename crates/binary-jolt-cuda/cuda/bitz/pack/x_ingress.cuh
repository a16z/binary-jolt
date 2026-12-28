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

// Exact quotient and remainder of (u1 * 2^64 + u0) / d for normalized d >= 2^63 and u1 < d.
DEVICE_TRACE_FN U div_128_64(U u1, U u0, U d, U& r) {
  constexpr U b = U(1) << 32;
  const U d1 = d >> 32;
  const U d0 = d & U(0xffffffffu);
  const U un1 = u0 >> 32;
  const U un0 = u0 & U(0xffffffffu);

  U q1 = u1 / d1;
  U rhat = u1 - q1 * d1;
  while (q1 >= b || q1 * d0 > b * rhat + un1) {
    --q1;
    rhat += d1;
    if (rhat >= b) break;
  }
  const U un21 = u1 * b + un1 - q1 * d;

  U q0 = un21 / d1;
  rhat = un21 - q0 * d1;
  while (q0 >= b || q0 * d0 > b * rhat + un0) {
    --q0;
    rhat += d1;
    if (rhat >= b) break;
  }
  r = un21 * b + un0 - q0 * d;
  return q1 * b + q0;
}

DEVICE_TRACE_FN void div_rem_512_256(const U prod[8], const U mod[4], U q[5], U rem[4]) {
  for (unsigned i = 0; i < 5; ++i) q[i] = 0;
  for (unsigned i = 0; i < 4; ++i) rem[i] = 0;
  unsigned n = 4;
  while (n > 0 && mod[n - 1] == 0) --n;
  if (n == 0) return;

  const unsigned s = unsigned(__clzll(static_cast<long long>(mod[n - 1])));
  U u[9];
  if (s == 0) {
    for (unsigned i = 0; i < 8; ++i) u[i] = prod[i];
    u[8] = 0;
  } else {
    u[0] = prod[0] << s;
    for (unsigned i = 1; i < 8; ++i) u[i] = (prod[i] << s) | (prod[i - 1] >> (64 - s));
    u[8] = prod[7] >> (64 - s);
  }

  if (n == 1) {
    const U dn = mod[0] << s;
    U r = u[8];
    for (int j = 7; j >= 0; --j) {
      const U qj = div_128_64(r, u[j], dn, r);
      if (j < 5) q[j] = qj;
    }
    rem[0] = r >> s;
    return;
  }

  U v[4];
  if (s == 0) {
    for (unsigned i = 0; i < n; ++i) v[i] = mod[i];
  } else {
    v[0] = mod[0] << s;
    for (unsigned i = 1; i < n; ++i) v[i] = (mod[i] << s) | (mod[i - 1] >> (64 - s));
  }

  for (int j = int(8 - n); j >= 0; --j) {
    U qhat, rhat;
    bool refine = true;
    if (u[j + n] >= v[n - 1]) {
      qhat = ~U(0);
      rhat = u[j + n - 1] + v[n - 1];
      refine = rhat >= v[n - 1];
    } else {
      qhat = div_128_64(u[j + n], u[j + n - 1], v[n - 1], rhat);
    }
    if (refine) {
      U p_lo = qhat * v[n - 2];
      U p_hi = mul64_hi(qhat, v[n - 2]);
      while (p_hi > rhat || (p_hi == rhat && p_lo > u[j + n - 2])) {
        --qhat;
        const U next_r = rhat + v[n - 1];
        if (next_r < rhat) break;
        rhat = next_r;
        p_lo = qhat * v[n - 2];
        p_hi = mul64_hi(qhat, v[n - 2]);
      }
    }

    U borrow = 0;
    for (unsigned i = 0; i < n; ++i) {
      const U p_lo = qhat * v[i];
      const U p_hi = mul64_hi(qhat, v[i]);
      const U sub = p_lo + borrow;
      const U c1 = U(sub < p_lo);
      const U c2 = U(u[j + i] < sub);
      u[j + i] -= sub;
      borrow = p_hi + c1 + c2;
    }
    const bool neg = u[j + n] < borrow;
    u[j + n] -= borrow;
    if (neg) {
      --qhat;
      U carry = 0;
      for (unsigned i = 0; i < n; ++i) {
        const U s1 = u[j + i] + v[i];
        const U c1 = U(s1 < u[j + i]);
        const U s2 = s1 + carry;
        const U c2 = U(s2 < s1);
        u[j + i] = s2;
        carry = c1 | c2;
      }
      u[j + n] += carry;
    }
    if (j < 5) q[j] = qhat;
  }

  if (s == 0) {
    for (unsigned i = 0; i < n; ++i) rem[i] = u[i];
  } else {
    for (unsigned i = 0; i + 1 < n; ++i) rem[i] = (u[i] >> s) | (u[i + 1] << (64 - s));
    rem[n - 1] = u[n - 1] >> s;
  }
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

DEVICE_TRACE_FN bool derive_logical(const Launch& a, unsigned cls, const U* ev, U logical[kMaxLogicalWords]) {
  for (unsigned i = 0; i < kMaxLogicalWords; ++i) logical[i] = 0;
  const U* mod = a.class_moduli[cls];
  const U* deltas = ev + 3;
  U c_new[4], slack[4], prod[8], q[5], rem[4];
  if (a.class_is_inv[cls]) {
    const U* b = ev + 7;
    const U* c_old = ev + 11;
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
    return (logical[15] & a.class_excess_mask[cls]) == 0;
  }
  const U* lhs = ev + 7;
  const U* rhs = ev + 11;
  const U* c_old = ev + 15;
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
  const unsigned s = a.class_slack_shift[cls];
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
  return (logical[20] & a.class_excess_mask[cls]) == 0;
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

}  // namespace x_ingress
