#pragma once

// The grid writes disjoint bank ranges and XOR partials.
struct ForestGrid {
  unsigned end[16], blocks;

  __device__ __forceinline__ unsigned locate(uint64_t& rank, uint64_t& stride) const {
    unsigned f = 0;
    while (blockIdx.x >= end[f]) ++f;
    const unsigned base = f ? end[f-1] : 0;
    rank = (blockIdx.x-base)*blockDim.x+threadIdx.x;
    stride = (end[f]-base)*blockDim.x;
    return f;
  }

  __device__ __forceinline__ unsigned locate_block(unsigned& block, unsigned& nblocks) const {
    unsigned f = 0;
    while (blockIdx.x >= end[f]) ++f;
    const unsigned base = f ? end[f-1] : 0;
    block = blockIdx.x-base;
    nblocks = end[f]-base;
    return f;
  }
};

BJC_BATCH bool forest_active(const BatchCursor& b, unsigned f) {
  return b.next <= b.columns+batch_parent_bits(b,f) &&
      (b.next < b.shapes[f].columns || b.next >= b.columns);
}

BJC_BATCH unsigned forest_begin(ForestWriter& w, unsigned* fault, uint64_t index, F128 rho) {
  auto& n = w.node;
  auto& b = w.b;
  if (*fault) return *fault;
  if (!n.front || n.front->input.fault != fault || n.banks != w.banks ||
      n.front != b.front) return unsigned(BatchStatus::Stale);
  auto& tape = *reinterpret_cast<bjc_bitz::Tape*>(w.args.tape);
  const unsigned status = w.prepare(tape,ResidentOp::Round,index,&rho);
  if (status) return status;
  if (!n.admit(fault,unsigned(ResidentOp::Round))) return *fault;
  if (!batch_running(b)) return unsigned(bjc_bitz::Status::Stale);
  if (b.stage != BatchStage::Rounds || batch_same_step(b,b.produced) ||
      !n.output || n.capacity < 4*b.forests) return unsigned(BatchStatus::Order);
  if (b.next) {
    if (!b.bound || b.next > b.bound_capacity || b.next > sizeof(b.leaf_point)/sizeof(F128) ||
        b.bound != b.bound_source || !batch_draws(b,b.next-1)) return unsigned(BatchStatus::Stale);
    b.leaf_point[b.next-1] = b.bound[b.next-1];
  }
  return 0;
}

// Store the shortest suffix first. Lengths 2j and 2j+1 use 2 and 3
// tables of size 2^j respectively, so a suffix has a closed-form offset.
BJC_BATCH uint64_t forest_eq_offset(unsigned n) {
  return (uint64_t(n & 1 ? 7 : 5) << (n/2))-5;
}

BJC_BATCH bjc_intervals::Equality forest_equality(const ForestBank& bank, unsigned k, unsigned vars) {
  return {bank.point+k,vars > 2 ? bank.equality+forest_eq_offset(vars) : nullptr,vars,(vars+1)/2};
}

BJC_BATCH bool forest_admit(ForestWriter& w, unsigned* fault, uint64_t index, F128 rho) {
  __shared__ unsigned status;
  if (!threadIdx.x) {
    status = forest_begin(w,fault,index,rho);
    if (status) bjc_records::latch(fault,status);
  }
  __syncthreads();
  if (status) return false;
  const unsigned f = threadIdx.x;
  auto& b = w.b;
  if (!b.next && f >= 32 && f-32 < b.axes[b.layer]+b.slot_log)
    w.inverses()[f-32] = forest_inverse(b.point[f-32]);
  if (f < b.forests && forest_active(b,f)) {
    auto& bank = w.banks[f];
    auto* reply = w.node.output+4*f;
    const unsigned arity = batch_arity(b,f);
    const auto checked = bank.forest == f ? bank.check_round(b,reply,arity) : BatchStatus::Geometry;
    if (checked != BatchStatus::Ok) {
      bjc_records::latch(fault,unsigned(checked));
    } else {
      const auto r = bank.geometry(b);
      for (unsigned h = 0; h < 4; ++h)
        reply[h] = b.next < r.stop && arity > 1 && h < arity ? BatchOne : F128{};
      if (!r.k && bank.column_log) {
        const unsigned cols = bank.column_log-1;
        const unsigned vars = cols+r.parents;
        if (vars > bank.point_capacity ||
            (vars > 2 && forest_eq_offset(vars+1) > bank.equality_capacity))
          bjc_records::latch(fault,unsigned(BatchStatus::Geometry));
        else for (unsigned j = 0; j < vars; ++j)
          bank.point[j] = b.point[j < cols ? 1+j : b.columns+j-cols];
      }
    }
  }
  __syncthreads();
  if (!threadIdx.x) status = *fault;
  __syncthreads();
  return !status;
}

__global__ void forest_round_prepare(ForestWriter* w, unsigned* fault, uint64_t index, F128 rho,
                                     const F128* rho_dev = nullptr) {
  if (rho_dev) rho = *rho_dev;
  forest_admit(*w,fault,index,rho);
}

__global__ void forest_patterns(ForestWriter* w, unsigned* fault, const __grid_constant__ ForestGrid grid) {
  if (*fault) return;
  uint64_t rank, stride;
  const unsigned f = grid.locate(rank,stride);
  const auto& b = w->b;
  const auto& bank = w->banks[f];
  const auto r = bank.geometry(b);
  if (batch_arity(b,f) == 1) return;
  if (r.k && r.stored) {
    // The last byte table is separable by nibbles. Store the two
    // challenge-scaled contributions in the retired pattern buffer.
    const uint64_t rows = uint64_t(1)<<(bank.row_log-r.height);
    if (r.k != r.first || r.height+r.k != 4 || rows*32 > bank.pattern_capacity[0] ||
        rows*256 > bank.pattern_capacity[1]) {
      if (!rank) bjc_records::latch(fault,unsigned(BatchStatus::Geometry));
      return;
    }
    for (uint64_t i = rank; i < rows*32; i += stride) {
      const auto* t = bank.patterns[1]+(i>>5)*256;
      bank.patterns[0][i] = f128_mul(b.leaf_point[r.prior],t[(i&15)<<((i&16)?4:0)]);
    }
    return;
  }
  if (!r.k) {
    const unsigned width = 1u << (r.height < bank.table_log ? r.height : bank.table_log);
    const uint64_t entries = uint64_t(1)<<width;
    const uint64_t count = ((uint64_t(1)<<bank.row_log)/width)*entries;
    if (bank.pattern_capacity[0] < count) {
      if (!rank) bjc_records::latch(fault,unsigned(BatchStatus::Geometry));
      return;
    }
    for (uint64_t i = rank; i < count; i += stride) {
      const auto* x = bank.bases+(i>>width)*width;
      F128 product = BatchOne;
      for (unsigned j = 0; j < width; ++j)
        if ((i>>j)&1) product = f128_mul(product,x[j]);
      bank.patterns[0][i] = product;
    }
    return;
  }
  const unsigned half = 1u << (r.height+r.k-1);
  const uint64_t entries = uint64_t(1)<<half;
  const uint64_t count = uint64_t(1)<<(bank.row_log-r.height);
  const unsigned side = r.k%2;
  const auto* src = bank.patterns[1-side];
  auto* dst = bank.patterns[side];
  if (src == dst || count*entries > bank.pattern_capacity[1-side] ||
      count*entries*entries > bank.pattern_capacity[side]) {
    if (!rank) bjc_records::latch(fault,unsigned(BatchStatus::Geometry));
    return;
  }
  for (uint64_t i = rank; i < count*entries*entries; i += stride) {
    const auto* table = src+(i>>(2*half))*entries;
    dst[i] = fold(table[i&(entries-1)],table[(i>>half)&(entries-1)],b.leaf_point[r.prior]);
  }
}

__device__ __forceinline__ bjc::BitzBitReader forest_reader(const ForestBank& bank, uint64_t* runs) {
  const auto& view = bank.bits;
  const bool stage = view.compact == 1 && view.rectangles <= STAGED_RUNS;
  if (stage)
    for (unsigned i = threadIdx.x; i < view.rectangles; i += blockDim.x)
      bjc::bitz_run(view,i,runs+i*bjc::BITZ_RUN_WORDS);
  __syncthreads();
  return {stage ? runs : nullptr,~uint64_t(0)};
}

template<bool Physical>
__device__ __forceinline__ const bjc_intervals::Span& forest_cached_find(
    const bjc_intervals::Map& map, uint64_t index, unsigned& si) {
  if (si < map.length) {
    const auto& s = map.spans[si];
    const uint64_t lo = Physical ? s.base : s.first;
    const uint64_t hi = Physical ? s.base+s.jobs() : s.end;
    if (index >= lo && index < hi) return s;
    if (si+1 < map.length && index >= hi) {
      const auto& n = map.spans[si+1];
      const uint64_t nhi = Physical ? n.base+n.jobs() : n.end;
      if (index < nhi) { ++si; return n; }
    }
  }
  const auto& found = map.find<Physical>(index);
  const uint64_t pos = static_cast<uint64_t>(&found-map.spans);
  si = pos < 0xffffffffu ? unsigned(pos) : 0xffffffffu;
  return found;
}

template<unsigned A>
__device__ __forceinline__ void forest_fold_col(const bjc_intervals::Bank<A,true>& src,
                                                uint64_t group, uint64_t col, F128 rho,
                                                unsigned& si, F128 (&out)[A]) {
  const auto& run = forest_cached_find<false>(src.map,2*col,si);
  if (2*col+1 < run.end && run.recipe != 1) {
    src.read_run(run,group,2*col,out);
    return;
  }
  F128 hi[A];
  src.read_pair_at(run,group,2*col,out,hi);
  #pragma unroll
  for (unsigned h = 0; h < A; ++h) out[h] = fold(out[h],hi[h],rho);
}

template<unsigned A, bool Columns>
__device__ __forceinline__ void forest_eval_add(bool at_one, const F128 (&lo)[A],
                                                const F128 (&hi)[A], F128 weight,
                                                F128 (&sums)[A]) {
  if constexpr (A == 4) {
    // Weight one linear factor before forming the polynomial.
    F128 u[2]{f128_mul(weight,lo[0]),lo[1]};
    F128 v[2]{f128_mul(weight,hi[0]),hi[1]};
    F128 low_e[4], high_e[4];
    evals<2>(at_one,u,v,low_e);
    evals<2>(at_one,lo+2,hi+2,high_e);
    #pragma unroll
    for (unsigned h = 0; h < 4; ++h)
      sums[h] = f128_add(sums[h],f128_add(f128_mul(low_e[h],high_e[h]),weight));
  } else {
    F128 eval[4];
    evals<A>(at_one,lo,hi,eval);
    #pragma unroll
    for (unsigned h = 0; h < A; ++h) {
      if constexpr (A > 1 || !Columns) eval[h].lo ^= 1;
      sums[h] = f128_add(sums[h],f128_mul(weight,eval[h]));
    }
  }
}

template<unsigned A, bool Columns>
__device__ __forceinline__ void forest_eval_weight_add(bool at_one, const F128 (&lo)[A],
                                                       const F128 (&hi)[A],
                                                       const bjc_intervals::Equality& eq,
                                                       uint64_t first, uint64_t end,
                                                       F128 (&sums)[A]) {
  if constexpr (A == 4) {
    // A full warp in one outer equality bucket shares its final scale.
    const unsigned mask = __activemask();
    const auto outer = first >> eq.inner_log;
    const auto head = __shfl_sync(mask,outer,__ffs(mask)-1);
    if (mask == 0xffffffffu && eq.halves && __all_sync(mask,end == first+1 && outer == head)) {
      const uint64_t n = uint64_t(1)<<eq.inner_log;
      F128 local[4]{}, selected{};
      forest_eval_add<4,Columns>(at_one,lo,hi,eq.halves[first&(n-1)],local);
      #pragma unroll
      for (unsigned h = 0; h < 4; ++h) {
        const auto value = bjc::warp_reduce_xor(local[h]);
        if ((threadIdx.x&31) == h) selected = value;
      }
      if ((threadIdx.x&31) < 4) {
        const auto term = f128_mul(eq.halves[n+outer],selected);
        #pragma unroll
        for (unsigned h = 0; h < 4; ++h)
          if ((threadIdx.x&31) == h) sums[h] = f128_add(sums[h],term);
      }
      return;
    }
  }
  forest_eval_add<A,Columns>(at_one,lo,hi,eq.mass(first,end),sums);
}

BJC_BATCH void forest_stripes(const ForestBank& bank, uint64_t rank, uint64_t stride,
                              bjc::BitzBitReader& reader) {
  const uint64_t groups = uint64_t(1)<<(bank.row_log-2);
  for (uint64_t i = rank; i < bank.tiles.work*groups; i += stride) {
    const auto& run = bank.tiles.find<true>(i/groups);
    const uint64_t col = (run.first+i/groups-run.base)*16;
    uint64_t word = 0;
    if (groups >= 16) {
      // A half warp transposes sixteen columns of sixteen four-bit groups.
      const unsigned lane = threadIdx.x & 15;
      const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0xffffu;
      const uint64_t at = ((col+lane)<<bank.row_log)+4*((i%groups)-lane);
      const auto data = bjc::bitz_bits(bank.bits,at,64,reader);
      #pragma unroll
      for (unsigned j = 0; j < 16; ++j) {
        const auto src = __shfl_sync(mask,data,j,16);
        word |= ((src>>(4*lane))&15)<<(4*j);
      }
    } else {
      for (unsigned j = 0; j < 16; ++j)
        word |= bjc::bitz_bits(bank.bits,((col+j)<<bank.row_log)+4*(i%groups),4,reader)<<(4*j);
    }
    bank.stripes[stripe_index(bank.tiles.work,i/groups,i%groups)] = word;
  }
}

template<unsigned A>
__device__ __forceinline__ void forest_dense_fold(const ForestBank& bank, const ForestBank::Round& r,
                                                  F128 rho, uint64_t rank, uint64_t stride) {
  const auto work = r.current.work;
  if (!work || !r.groups) return;
  const auto& previous = r.k == 1 ? bank.initial : bank.maps[r.k-2];
  const bjc_intervals::Bank<A,true> src{previous,bank.values(r,r.k-1)};
  const uint64_t total = r.groups*work;
  const uint64_t d_group = stride/work, d_slot = stride%work;
  uint64_t group = rank/work, slot = rank%work;
  unsigned si_cur = 0, si_prev = 0;
  for (uint64_t i = rank; i < total; i += stride) {
    const auto& run = forest_cached_find<true>(r.current,slot,si_cur);
    const auto col = run.first+slot-run.base;
    F128 lo[A];
    forest_fold_col<A>(src,group,col,rho,si_prev,lo);
    store_row<A>(bank.bank[r.side]+i*A,lo);
    slot += d_slot;
    group += d_group;
    if (slot >= work) { slot -= work; ++group; }
  }
}

template<unsigned A>
__device__ __forceinline__ bool forest_packed_pair_read(
    const ForestBank& bank, uint64_t group, uint64_t col, uint64_t span, unsigned k,
    const uint64_t* flat, bjc::BitzBitReader& reader, F128 (&lo)[A], F128 (&hi)[A]) {
  const uint64_t count = uint64_t(1) << k;
  const uint64_t first = (2 * col) * count;
  const unsigned width = unsigned(span * count);
  const unsigned chunk_bits = unsigned(span * A);
  const uint64_t span_mask = (uint64_t(1) << span) - 1;
  const uint64_t chunk_mask = chunk_bits == 64 ? ~uint64_t(0) : (uint64_t(1) << chunk_bits) - 1;
  unsigned mask_lo[A]{}, mask_hi[A]{};
  uint64_t any = 0;
  // Four adjacent stripes are the four children of a height-two group.
  // A pair covers two or four columns, so it never crosses a 16-column tile.
  if (A == 4 && span == 4 && bank.stripe_words) {
    const auto& tile = bank.tiles.find<false>(first/16);
    if (!tile.recipe) return false;
    const uint64_t row = tile.base+(tile.recipe == 1 ? first/16-tile.first : 0);
    const auto* stripes = bank.stripes+stripe_index(bank.tiles.work,row,4*group);
    const unsigned mask = (1u<<width)-1;
    #pragma unroll
    for (unsigned h = 0; h < A; ++h) {
      const unsigned bits = unsigned(stripes[h]>>(4*(first%16)));
      mask_lo[h] = bits&mask;
      mask_hi[h] = (bits>>width)&mask;
      any |= mask_lo[h]|mask_hi[h];
    }
  } else for (unsigned side = 0; side < 2; ++side) {
    unsigned (&m)[A] = side ? mask_hi : mask_lo;
    for (uint64_t j = 0; j < count; ++j) {
      const uint64_t bit_at = ((first + side * count + j) << bank.row_log) + group * chunk_bits;
      const uint64_t data = flat
          ? (chunk_bits == 64 ? flat[bit_at >> 6]
                              : (flat[bit_at >> 6] >> (bit_at & 63)) & chunk_mask)
          : bjc::bitz_bits(bank.bits, bit_at, chunk_bits, reader);
      any |= data;
      if (data) {
        #pragma unroll
        for (unsigned h = 0; h < A; ++h)
          m[h] |= unsigned((data >> (span * h)) & span_mask) << (j * span);
      }
    }
  }
  if (!any) return false;
  const auto* table = bank.patterns[k % 2];
  #pragma unroll
  for (unsigned h = 0; h < A; ++h) {
    const auto* t = table + ((group * A + h) << width);
    lo[h] = t[mask_lo[h]];
    hi[h] = t[mask_hi[h]];
  }
  return true;
}

template<unsigned A>
__device__ __forceinline__ void forest_materialize(const ForestBank& bank, const ForestBank::Round& r,
                                                   const BatchCursor& b, unsigned block, unsigned nblocks,
                                                   bjc::BitzBitReader& reader) {
  const auto work = r.current.work;
  if (!work || !r.groups) return;
  auto* dst = bank.bank[r.side];
  const uint64_t* flat = !bank.bits.compact && !bank.bits.bit_offset && bank.row_log >= 6
      ? reinterpret_cast<const uint64_t*>(bank.bits.p[0]) : nullptr;
  if (!r.k) {
    const uint64_t total = r.groups * work * A;
    const uint64_t rank = uint64_t(block)*blockDim.x+threadIdx.x;
    const uint64_t stride = uint64_t(nblocks)*blockDim.x;
    const unsigned width = 1u << (r.height < bank.table_log ? r.height : bank.table_log);
    for (uint64_t i = rank; i < total; i += stride) {
      const uint64_t slot = i/A%work;
      const auto& run = r.current.find<true>(slot);
      const uint64_t col = run.first+slot-run.base;
      const unsigned start = unsigned((i/A/work*A+i%A)*r.span);
      const auto word = bjc::bitz_bits(bank.bits,(col<<bank.row_log)+start,unsigned(r.span),reader);
      dst[i] = bank.node_product(word,start,width);
    }
    return;
  }
  const auto rho = b.leaf_point[r.prior];
  if (r.k > r.first) {
    forest_dense_fold<A>(bank,r,rho,uint64_t(block)*256+threadIdx.x,uint64_t(nblocks)*256);
    return;
  }
  const uint64_t total = r.groups * work;
  const uint64_t chunks = (total + 255) >> 8;
  if (block >= chunks) return;
  const uint64_t cpb = (chunks + nblocks - 1) / nblocks;
  const uint64_t first_chunk = uint64_t(block) * cpb;
  if (first_chunk >= chunks) return;
  const uint64_t last_chunk = first_chunk + cpb < chunks ? first_chunk + cpb : chunks;
  const uint64_t end_idx = (last_chunk << 8) < total ? (last_chunk << 8) : total;
  const uint64_t d_group = 256 / work, d_slot = 256 % work;
  uint64_t idx = (first_chunk << 8) + threadIdx.x;
  uint64_t group = idx / work, slot = idx % work;
  unsigned si_cur = 0, si_tile = 0;
  const bool striped = A == 4 && bank.stripe_words && r.k+r.height == 4;
  for (; idx < end_idx; idx += 256) {
    const auto& run = forest_cached_find<true>(r.current, slot, si_cur);
    const auto col = run.first + slot - run.base;
    F128 lo[A];
    if constexpr (A == 1) {
      F128 hi[1];
      const ForestBank::Reader<1> roots{bank,r.current,nullptr,r.span,0};
      roots.read(group,2*col,lo);
      roots.read(group,2*col+1,hi);
      lo[0] = fold(lo[0],hi[0],rho);
    } else if (striped) {
      const unsigned shift = r.height ? 2 : 0;
      const auto& tile = forest_cached_find<false>(bank.tiles,col>>shift,si_tile);
      const auto tile_row = tile.base+(tile.recipe == 1 ? (col>>shift)-tile.first : 0);
      const auto* words = bank.stripes;
      if (tile.recipe) words += stripe_index(bank.tiles.work,tile_row,group<<shift);
      const auto word = tile.recipe ? words[0] : 0;
      #pragma unroll
      for (unsigned h = 0; h < A; ++h) {
        const unsigned p = !tile.recipe ? 0 : !shift ? stripe_child(word,h)
            : unsigned(words[h]>>(16*(col&3)))&65535;
        const auto* d = bank.patterns[0]+(group*A+h)*32;
        const auto* t = bank.patterns[1]+(group*A+h)*256;
        const auto low = f128_add(d[p&15],d[(p>>8)&15]);
        const auto high = f128_add(d[16+((p>>4)&15)],d[16+(p>>12)]);
        lo[h] = f128_add(t[p&255],f128_add(low,high));
      }
    } else {
      F128 hi[A];
      if (!forest_packed_pair_read<A>(bank, group, col, r.span, r.k - 1, flat, reader, lo, hi)) {
        #pragma unroll
        for (unsigned h = 0; h < A; ++h) lo[h] = BatchOne;
      } else {
        #pragma unroll
        for (unsigned h = 0; h < A; ++h) lo[h] = fold(lo[h], hi[h], rho);
      }
    }
    store_row<A>(dst + idx * A, lo);
    slot += d_slot;
    group += d_group;
    if (slot >= work) { slot -= work; ++group; }
  }
}

BJC_BATCH void forest_weights(const ForestBank& bank, const ForestBank::Round& r,
                              uint64_t rank, uint64_t stride) {
  if (r.k || !bank.column_log) return;
  const unsigned n = bank.column_log-1+r.parents;
  for (unsigned vars = n; vars > 2 && vars >= r.parents; --vars) {
    const unsigned low = (vars+1)/2;
    const uint64_t inner = uint64_t(1)<<low, outer = uint64_t(1)<<(vars-low);
    if (rank >= inner+outer) break;
    const auto* point = bank.point+(n-vars);
    auto* table = bank.equality+forest_eq_offset(vars);
    for (uint64_t i = rank; i < inner+outer; i += stride)
      table[i] = i < inner ? batch_weight(point,low,i)
                           : batch_weight(point+low,vars-low,i-inner);
  }
}

__global__ void forest_fill(ForestWriter* w, const unsigned* fault,
                            const __grid_constant__ ForestGrid grid) {
  if (*fault) return;
  unsigned block, nblocks;
  const unsigned f = grid.locate_block(block,nblocks);
  const uint64_t rank = uint64_t(block)*blockDim.x+threadIdx.x;
  const uint64_t stride = uint64_t(nblocks)*blockDim.x;
  const auto& b = w->b;
  const auto& bank = w->banks[f];
  const auto r = bank.geometry(b);
  forest_weights(bank,r,rank,stride);
  const unsigned arity = batch_arity(b,f);
  const bool stripes = arity > 1 && !r.k && r.height == 2 && bank.stripe_words;
  if ((!stripes && !r.stored) || (!r.k && r.height >= 6)) return;
  __shared__ uint64_t runs[STAGED_RUNS*bjc::BITZ_RUN_WORDS];
  auto reader = forest_reader(bank,runs);
  if (stripes) forest_stripes(bank,rank,stride,reader);
  if (!r.stored) return;
  if (arity == 4) forest_materialize<4>(bank,r,b,block,nblocks,reader);
  else if (arity == 2) forest_materialize<2>(bank,r,b,block,nblocks,reader);
  else forest_materialize<1>(bank,r,b,block,nblocks,reader);
}

// One-pass cross-block GF(2^128) accumulation: thread 0 of each block XORs
// its block-reduced partial into `reply[0..A]` without a second reduction pass.
template<unsigned A>
__device__ __forceinline__ void forest_block_xor_reply(F128 (&sums)[A], F128* reply) {
  F128 reduced[A];
  bjc::block_reduce(sums, reduced);
  if (!threadIdx.x) {
    #pragma unroll
    for (unsigned h = 0; h < A; ++h) {
      auto* words = reinterpret_cast<unsigned long long*>(reply + h);
      atomicXor(words, static_cast<unsigned long long>(reduced[h].lo));
      atomicXor(words + 1, static_cast<unsigned long long>(reduced[h].hi));
    }
  }
}

template<unsigned A>
__device__ __forceinline__ void forest_dense_eval_cols(const ForestBank& bank,
                                                       const BatchCursor& b,
                                                       unsigned block, unsigned nblocks,
                                                       F128* reply) {
  const auto r = bank.geometry(b);
  const auto& cur = r.current;
  const auto& after = bank.maps[r.k];
  const uint64_t work = after.work;
  if (!work || !r.groups) return;
  const uint64_t jobs = work*r.groups;
  const uint64_t chunks = (jobs+255)>>8;
  if (block >= chunks) return;
  const uint64_t cpb = (chunks+nblocks-1)/nblocks;
  const uint64_t first_chunk = uint64_t(block)*cpb;
  if (first_chunk >= chunks) return;
  const uint64_t last_chunk = first_chunk+cpb < chunks ? first_chunk+cpb : chunks;
  const uint64_t end_idx = (last_chunk<<8) < jobs ? (last_chunk<<8) : jobs;

  const auto& prev = r.k == 1 ? bank.initial : bank.maps[r.k-2];
  const bjc_intervals::Bank<A,true> src{prev,bank.values(r,r.k-1)};
  F128* dst = bank.bank[r.side];
  const F128 rho = b.leaf_point[r.prior];
  const unsigned cols_log = bank.column_log-r.k-1;
  const unsigned vars = cols_log+r.parents;
  const auto eq = forest_equality(bank,r.k,vars);
  const bool at_one = batch_equal(b.point[b.next],{});
  const uint64_t d_group = 256/work, d_slot = 256%work;
  uint64_t idx = (first_chunk<<8)+threadIdx.x;
  uint64_t group = idx/work, slot = idx%work;
  unsigned si_after = 0, si_cur = 0, si_prev = 0;
  F128 sums[A]{};

  for (; idx < end_idx; idx += 256) {
    const auto& s_after = forest_cached_find<true>(after,slot,si_after);
    const uint64_t col = s_after.first+slot-s_after.base;
    const auto& run_lo = forest_cached_find<false>(cur,2*col,si_cur);
    const auto& run_hi = (2*col+1 == run_lo.end) ? *(&run_lo+1) : run_lo;

    F128 lo[A], hi[A];
    if (!run_lo.recipe) {
      #pragma unroll
      for (unsigned h = 0; h < A; ++h) lo[h] = BatchOne;
    } else {
      const uint64_t c_lo = run_lo.recipe == 1 ? 2*col : run_lo.first;
      forest_fold_col<A>(src,group,c_lo,rho,si_prev,lo);
      if (run_lo.recipe == 1 || 2*col == run_lo.first) {
        const uint64_t s_lo = run_lo.base+(run_lo.recipe == 1 ? 2*col-run_lo.first : 0);
        store_row<A>(dst+(group*cur.work+s_lo)*A,lo);
      }
    }

    if (!run_hi.recipe) {
      #pragma unroll
      for (unsigned h = 0; h < A; ++h) hi[h] = BatchOne;
    } else if (&run_hi == &run_lo && run_lo.recipe > 1) {
      #pragma unroll
      for (unsigned h = 0; h < A; ++h) hi[h] = lo[h];
    } else {
      const uint64_t c_hi = run_hi.recipe == 1 ? 2*col+1 : run_hi.first;
      forest_fold_col<A>(src,group,c_hi,rho,si_prev,hi);
      if (run_hi.recipe == 1 || 2*col+1 == run_hi.first) {
        const uint64_t s_hi = run_hi.base+(run_hi.recipe == 1 ? 2*col+1-run_hi.first : 0);
        store_row<A>(dst+(group*cur.work+s_hi)*A,hi);
      }
    }

    const uint64_t base = group<<cols_log;
    forest_eval_weight_add<A,true>(at_one,lo,hi,eq,base+col,
                                   base+(s_after.recipe == 1 ? col+1 : s_after.end),sums);

    slot += d_slot;
    group += d_group;
    if (slot >= work) { slot -= work; ++group; }
  }

  forest_block_xor_reply<A>(sums, reply);
}

template<unsigned A>
__device__ __forceinline__ void forest_dense_eval_rows(const ForestBank& bank,
                                                       const BatchCursor& b,
                                                       unsigned block, unsigned nblocks,
                                                       F128* reply) {
  const auto r = bank.geometry(b);
  const auto& previous = r.k == 1 ? bank.initial : bank.maps[r.k-2];
  const bjc_intervals::Bank<A,true> src{previous,bank.values(r,r.k-1)};
  F128* dst = bank.bank[r.side];
  const F128 rho = b.leaf_point[r.prior];
  if (b.next == r.stop) {
    if (!block && !threadIdx.x) {
      F128 v[A];
      if (r.current.work) {
        unsigned si = 0;
        forest_fold_col<A>(src,0,0,rho,si,v);
        store_row<A>(dst,v);
      } else {
        #pragma unroll
        for (unsigned h = 0; h < A; ++h) v[h] = BatchOne;
      }
      #pragma unroll
      for (unsigned h = 0; h < A; ++h) reply[h] = v[h];
    }
    return;
  }
  if (!r.current.work) return;
  const uint64_t jobs = r.groups/2;
  if (uint64_t(block)*256 >= jobs) return;
  const uint64_t rank = uint64_t(block)*256+threadIdx.x;
  const uint64_t stride = uint64_t(nblocks)*256;
  const bool at_one = batch_equal(b.point[b.next],{});
  unsigned si = 0;
  F128 sums[A]{};
  for (uint64_t i = rank; i < jobs; i += stride) {
    F128 lo[A], hi[A];
    forest_fold_col<A>(src,2*i,0,rho,si,lo);
    store_row<A>(dst+(2*i)*A,lo);
    forest_fold_col<A>(src,2*i+1,0,rho,si,hi);
    store_row<A>(dst+(2*i+1)*A,hi);
    const F128 weight = batch_weight(b.point+b.next+1,r.stop-b.next-1,i);
    forest_eval_add<A,false>(at_one,lo,hi,weight,sums);
  }
  forest_block_xor_reply<A>(sums, reply);
}

template<bool Columns>
__global__ void forest_dense_step(ForestWriter* w, const unsigned* fault,
                                  const __grid_constant__ ForestGrid grid) {
  static_assert(bjc::REDUCE_THREADS == 256);
  if (*fault) return;
  unsigned block, nblocks;
  const unsigned f = grid.locate_block(block,nblocks);
  const auto& b = w->b;
  const auto& bank = w->banks[f];
  auto* reply = w->node.output+4*f;
  const unsigned arity = batch_arity(b,f);
  if constexpr (Columns) {
    if (arity == 4) forest_dense_eval_cols<4>(bank,b,block,nblocks,reply);
    else if (arity == 2) forest_dense_eval_cols<2>(bank,b,block,nblocks,reply);
    else forest_dense_eval_cols<1>(bank,b,block,nblocks,reply);
  } else {
    if (arity == 4) forest_dense_eval_rows<4>(bank,b,block,nblocks,reply);
    else if (arity == 2) forest_dense_eval_rows<2>(bank,b,block,nblocks,reply);
    else forest_dense_eval_rows<1>(bank,b,block,nblocks,reply);
  }
}

template<unsigned A, bool Packed, bool ReadOnly = false>
__device__ __forceinline__ void forest_evaluate(const ForestBank& bank, const BatchCursor& b,
                                                unsigned block, unsigned nblocks, F128* reply,
                                                bjc::BitzBitReader& reader) {
  const auto r = bank.geometry(b);
  const bjc_intervals::Bank<A,ReadOnly> input{r.current,bank.values(r,r.k)};
  const ForestBank::Reader<A> packed{bank,r.current,nullptr,r.span,r.k};
  if (b.next == r.stop) {
    if (!block && !threadIdx.x) {
      F128 v[A];
      if constexpr (Packed) packed.read(0,0,v);
      else input.read(0,0,v);
      for (unsigned h = 0; h < A; ++h) reply[h] = v[h];
    }
    return;
  }
  const bool columns = r.k < bank.column_log;
  const bool at_one = batch_equal(b.point[b.next],{});
  F128 sums[A]{};
  if (columns) {
    const auto& after = bank.maps[r.k];
    const uint64_t work = after.work;
    if (!work || !r.groups) return;
    const unsigned cols_log = bank.column_log-r.k-1;
    const unsigned vars = cols_log+r.parents;
    const auto eq = forest_equality(bank,r.k,vars);
    const uint64_t jobs = work*r.groups;
    if constexpr (!Packed) {
      const uint64_t chunks = (jobs+255)>>8;
      if (block >= chunks) return;
      const uint64_t cpb = (chunks+nblocks-1)/nblocks;
      const uint64_t first_chunk = uint64_t(block)*cpb;
      if (first_chunk >= chunks) return;
      const uint64_t last_chunk = first_chunk+cpb < chunks ? first_chunk+cpb : chunks;
      const uint64_t end_idx = (last_chunk<<8) < jobs ? (last_chunk<<8) : jobs;
      const uint64_t d_group = 256/work, d_slot = 256%work;
      uint64_t idx = (first_chunk<<8)+threadIdx.x;
      uint64_t group = idx/work, slot = idx%work;
      unsigned si_after = 0, si_cur = 0;
      for (; idx < end_idx; idx += 256) {
        const auto& run = forest_cached_find<true>(after,slot,si_after);
        const uint64_t col = run.first+slot-run.base;
        F128 lo[A], hi[A];
        const auto& cur_run = forest_cached_find<false>(r.current,2*col,si_cur);
        input.read_pair_at(cur_run,group,2*col,lo,hi);
        const uint64_t base = group<<cols_log;
        forest_eval_weight_add<A,true>(at_one,lo,hi,eq,base+col,
                                       base+(run.recipe == 1 ? col+1 : run.end),sums);
        slot += d_slot;
        group += d_group;
        if (slot >= work) { slot -= work; ++group; }
      }
    } else {
      const uint64_t* flat = !bank.bits.compact && !bank.bits.bit_offset && bank.row_log >= 6
          ? reinterpret_cast<const uint64_t*>(bank.bits.p[0]) : nullptr;
      for (uint64_t idx = uint64_t(block)*256+threadIdx.x; idx < jobs; idx += uint64_t(nblocks)*256) {
        const uint64_t group = idx & (r.groups-1), slot = idx >> r.parents;
        const auto& run = after.find<true>(slot);
        const uint64_t col = run.first+slot-run.base;
        F128 lo[A], hi[A], eval[4];
        bool active = true;
        if constexpr (A > 1) {
          active = forest_packed_pair_read<A>(bank,group,col,r.span,r.k,flat,reader,lo,hi);
        } else {
          packed.read(group,2*col,lo);
          packed.read(group,2*col+1,hi);
        }
        if (active) {
          const uint64_t base = group<<cols_log;
          const F128 weight = eq.mass(base+col,base+(run.recipe == 1 ? col+1 : run.end));
          evals<A>(at_one,lo,hi,eval);
          #pragma unroll
          for (unsigned h = 0; h < A; ++h) {
            if constexpr (A > 1) eval[h].lo ^= 1;
            sums[h] = f128_add(sums[h],f128_mul(weight,eval[h]));
          }
        }
      }
    }
  } else {
    const uint64_t jobs = r.groups/2;
    if (uint64_t(block)*256 >= jobs) return;
    const uint64_t rank = uint64_t(block)*256+threadIdx.x;
    const uint64_t stride = uint64_t(nblocks)*256;
    for (uint64_t i = rank; i < jobs; i += stride) {
      F128 lo[A], hi[A];
      if constexpr (Packed) {
        packed.read(2*i,0,lo);
        packed.read(2*i+1,0,hi);
      } else {
        input.read(2*i,0,lo);
        input.read(2*i+1,0,hi);
      }
      const F128 weight = batch_weight(b.point+b.next+1,r.stop-b.next-1,i);
      forest_eval_add<A,false>(at_one,lo,hi,weight,sums);
    }
  }
  forest_block_xor_reply<A>(sums, reply);
}

__device__ __forceinline__ void forest_bucket_eval(const F128* table, uint64_t group,
                                                   unsigned pattern, bool at_one, F128 (&eval)[4]) {
  F128 lo[4], hi[4];
  #pragma unroll
  for (unsigned h = 0; h < 4; ++h) {
    const auto* t = table+((group*4+h)<<1);
    lo[h] = t[(pattern>>h)&1u];
    hi[h] = t[(pattern>>(4+h))&1u];
  }
  evals<4>(at_one,lo,hi,eval);
}

// Each byte of `bank.stripes` holds one leaf pair's 8-bit pattern across four
// children. Accumulate inner equality weights by byte per group, then evaluate
// the 256 patterns once per tile under a single outer weight.
__global__ void forest_round_buckets(ForestWriter* w, unsigned* fault,
                                     const __grid_constant__ ForestGrid grid) {
  static_assert(bjc::REDUCE_THREADS == 256);
  static_assert(sizeof(unsigned long long) == sizeof(uint64_t));
  if (*fault) return;
  unsigned block, nblocks;
  const unsigned f = grid.locate_block(block,nblocks);
  const auto& b = w->b;
  const auto& bank = w->banks[f];
  const auto r = bank.geometry(b);
  if (!bank.stripe_words || r.k || r.height || batch_arity(b,f) != 4 ||
      bank.column_log < 4 || r.parents < 2 || r.parents+2 != bank.row_log) {
    if (!block && !threadIdx.x) bjc_records::latch(fault,unsigned(BatchStatus::Geometry));
    return;
  }
  constexpr unsigned G = 4;
  const unsigned cols_log = bank.column_log-1;
  const unsigned vars = cols_log+r.parents;
  const unsigned inner_log = (vars+1)/2;
  const uint64_t inner = uint64_t(1)<<inner_log;
  const unsigned span_log = inner_log < cols_log ? inner_log : cols_log;
  const uint64_t span = uint64_t(1)<<span_log;
  const unsigned group_tile_log = r.parents-2;
  const uint64_t group_tiles = uint64_t(1)<<group_tile_log;
  const uint64_t units = group_tiles<<(cols_log-span_log);
  if (block >= units) return;

  const auto& after = bank.maps[0];
  const auto eq = forest_equality(bank,r.k,vars);
  const bool at_one = batch_equal(b.point[b.next],{});
  auto* reply = w->node.output+4*f;
  const unsigned g_lane = threadIdx.x&3u;
  const unsigned s_lane = threadIdx.x>>2;
  __shared__ unsigned long long buckets[G][2][256];
  F128 sums[4]{};

  for (uint64_t unit = block; unit < units; unit += nblocks) {
    const uint64_t g0 = (unit&(group_tiles-1))<<2;
    const uint64_t first_col = (unit>>group_tile_log)<<span_log;
    const uint64_t tile_end = first_col+span;
    const uint64_t first_span =
        static_cast<uint64_t>(&after.find<false>(first_col)-after.spans);
    bool has_explicit = false;
    for (uint64_t si = first_span; si < after.length; ++si) {
      const auto& s = after.spans[si];
      if (s.first >= tile_end) break;
      if (s.recipe == 1) {
        has_explicit = true;
      } else if (s.recipe > 1 && s.first >= first_col && threadIdx.x < G) {
        const uint64_t rep_group = g0+threadIdx.x;
        const uint64_t s_idx = s.first>>3;
        const auto& tile = bank.tiles.find<false>(s_idx);
        if (tile.recipe) {
          const uint64_t tile_row = tile.base+(tile.recipe == 1 ? s_idx-tile.first : 0);
          const uint64_t word = bank.stripes[stripe_index(bank.tiles.work,tile_row,rep_group)];
          const unsigned byte = unsigned((word>>(8*(s.first&7)))&0xffu);
          if (byte) {
            F128 eval[4];
            forest_bucket_eval(bank.patterns[0],rep_group,byte,at_one,eval);
            const uint64_t base = rep_group<<cols_log;
            const F128 weight = eq.mass(base+s.first,base+s.end);
            #pragma unroll
            for (unsigned h = 0; h < 4; ++h) {
              eval[h].lo ^= 1;
              sums[h] = f128_add(sums[h],f128_mul(weight,eval[h]));
            }
          }
        }
      }
    }
    if (!has_explicit) continue;

    for (unsigned i = threadIdx.x; i < G*2*256; i += blockDim.x)
      buckets[i>>9][(i>>8)&1u][i&255u] = 0;
    __syncthreads();

    const uint64_t group = g0+g_lane;
    const uint64_t g_first_idx = (group<<cols_log)+first_col;
    const F128* eq_inner = eq.halves+(g_first_idx&(inner-1));
    for (uint64_t si = first_span; si < after.length; ++si) {
      const auto& s = after.spans[si];
      if (s.first >= tile_end) break;
      if (s.recipe != 1) continue;
      const uint64_t lo_col = s.first > first_col ? s.first : first_col;
      const uint64_t hi_col = s.end < tile_end ? s.end : tile_end;
      const uint64_t lo_s = lo_col>>3;
      const uint64_t hi_s = (hi_col+7)>>3;
      const uint64_t first_tile =
          static_cast<uint64_t>(&bank.tiles.find<false>(lo_s)-bank.tiles.spans);
      for (uint64_t ti = first_tile; ti < bank.tiles.length; ++ti) {
        const auto& t = bank.tiles.spans[ti];
        if (t.first >= hi_s) break;
        if (!t.recipe) continue;
        const uint64_t t_lo = t.first > lo_s ? t.first : lo_s;
        const uint64_t t_hi = t.end < hi_s ? t.end : hi_s;
        for (uint64_t s_idx = t_lo+s_lane; s_idx < t_hi; s_idx += 64) {
          const uint64_t tile_row = t.base+(t.recipe == 1 ? s_idx-t.first : 0);
          uint64_t word = bank.stripes[stripe_index(bank.tiles.work,tile_row,group)];
          if (!word) continue;
          const uint64_t s_col = s_idx<<3;
          if (s_col < lo_col) word &= ~((uint64_t(1)<<(8*(lo_col-s_col)))-1);
          if (s_col+8 > hi_col) word &= (uint64_t(1)<<(8*(hi_col-s_col)))-1;
          while (word) {
            const unsigned p = unsigned(__ffsll(static_cast<long long>(word))-1)>>3;
            const unsigned byte = unsigned((word>>(8*p))&0xffu);
            word &= ~(uint64_t(0xff)<<(8*p));
            const F128 weight = eq_inner[(s_col+p)-first_col];
            atomicXor(&buckets[g_lane][0][byte],static_cast<unsigned long long>(weight.lo));
            atomicXor(&buckets[g_lane][1][byte],static_cast<unsigned long long>(weight.hi));
          }
        }
      }
    }
    __syncthreads();

    const unsigned pattern = threadIdx.x;
    for (unsigned g = 0; g < G; ++g) {
      const uint64_t drain_group = g0+g;
      F128 terms[4]{};
      if (pattern) {
        const F128 weight{uint64_t(buckets[g][0][pattern]),uint64_t(buckets[g][1][pattern])};
        if (weight.lo|weight.hi) {
          F128 eval[4];
          forest_bucket_eval(bank.patterns[0],drain_group,pattern,at_one,eval);
          #pragma unroll
          for (unsigned h = 0; h < 4; ++h) {
            eval[h].lo ^= 1;
            terms[h] = f128_mul(weight,eval[h]);
          }
        }
      }
      F128 reduced[4];
      bjc::block_reduce(terms,reduced);
      if (!threadIdx.x) {
        const uint64_t drain_idx = (drain_group<<cols_log)+first_col;
        const F128 outer = eq.halves[inner+(drain_idx>>inner_log)];
        #pragma unroll
        for (unsigned h = 0; h < 4; ++h)
          sums[h] = f128_add(sums[h],f128_mul(outer,reduced[h]));
      }
      __syncthreads();
    }
  }

  forest_block_xor_reply<4>(sums, reply);
}

#include "bins.cuh"
#include "tiles.cuh"

template<bool Wide>
inline int launch_forest_tiles(cudaStream_t stream, ForestWriter* w, unsigned* fault,
                               const ForestGrid& grid) {
  constexpr unsigned bytes = (Wide ? 96 : 64)*1024;
  const auto status = cudaFuncSetAttribute(forest_weighted_tiles<Wide>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
  if (status != cudaSuccess) return int(status);
  forest_weighted_tiles<Wide><<<grid.blocks,bjc::REDUCE_THREADS,bytes,stream>>>(w,fault,grid);
  return int(cudaGetLastError());
}

template<bool Packed>
__global__ void forest_round_grid(ForestWriter* w, const unsigned* fault,
                                  const __grid_constant__ ForestGrid grid) {
  static_assert(bjc::REDUCE_THREADS == 256);
  if (*fault) return;
  unsigned block, nblocks;
  const unsigned f = grid.locate_block(block,nblocks);
  const auto& b = w->b;
  const auto& bank = w->banks[f];
  auto* reply = w->node.output+4*f;
  bjc::BitzBitReader reader{nullptr,~uint64_t(0)};
  if constexpr (Packed) {
    __shared__ uint64_t runs[STAGED_RUNS*bjc::BITZ_RUN_WORDS];
    reader = forest_reader(bank,runs);
  }
  const unsigned arity = batch_arity(b,f);
  if (arity == 4) forest_evaluate<4,Packed,!Packed>(bank,b,block,nblocks,reply,reader);
  else if (arity == 2) forest_evaluate<2,Packed,!Packed>(bank,b,block,nblocks,reply,reader);
  else forest_evaluate<1,Packed,!Packed>(bank,b,block,nblocks,reply,reader);
}

BJC_BATCH bool forest_publish(ForestWriter& w, unsigned* fault, F128* tile = nullptr,
                              bool flush = true) {
  auto& b = w.b;
  if (threadIdx.x < 32) {
    const unsigned f = threadIdx.x;
    const bool active = f < b.forests && forest_active(b,f);
    if (active) {
      w.banks[f].produced = w.step();
      w.banks[f].destination = w.node.output+4*f;
    }
    const unsigned written = __ballot_sync(0xffffffffu,active);
    if (!f) {
      b.produced = w.step();
      b.produced_mask = written;
      b.produced_values = w.node.output;
      w.node.replies = {b.produced,w.node.output,written};
    }
  }
  __syncthreads();
  const auto reduced = w.reduce(tile);
  if (tile && flush && threadIdx.x < 4*b.forests) b.slots[threadIdx.x] = tile[threadIdx.x];
  __syncthreads();
  if (!threadIdx.x) {
    auto& tape = *reinterpret_cast<bjc_bitz::Tape*>(w.args.tape);
    const auto status = reduced == BatchStatus::Ok ? w.publish_round(tape) : unsigned(reduced);
    if (status) bjc_records::latch(fault,status);
  }
  __syncthreads();
  return !*fault;
}

__global__ void forest_round_publish(ForestWriter* w, unsigned* fault) {
  if (!*fault) forest_publish(*w,fault);
}

template<unsigned A>
BJC_BATCH bool forest_compact_bank(ForestWriter& w, unsigned f) {
  auto& bank = w.banks[f];
  auto& b = w.b;
  const auto r = bank.geometry(b);
  if (r.k <= r.first || r.k >= bank.column_log) return false;
  forest_dense_fold<A>(bank,r,b.leaf_point[r.prior],threadIdx.x,blockDim.x);
  __syncthreads();
  bjc::BitzBitReader reader{nullptr,~uint64_t(0)};
  forest_evaluate<A,false,false>(bank,b,0,1,w.node.output+4*f,reader);
  __syncthreads();
  return true;
}

__global__ void forest_compact(ForestWriter* w, unsigned* fault, uint64_t index, F128 rho,
                               const F128* rho_dev = nullptr) {
  if (rho_dev) rho = *rho_dev;
  if (!forest_admit(*w,fault,index,rho)) return;
  const auto& b = w->b;
  for (unsigned f = 0; f < b.forests; ++f) {
    if (!forest_active(b,f)) continue;
    const unsigned arity = batch_arity(b,f);
    const bool ok = arity == 4 ? forest_compact_bank<4>(*w,f) :
                    arity == 2 ? forest_compact_bank<2>(*w,f) : forest_compact_bank<1>(*w,f);
    if (!ok) {
      if (!threadIdx.x) bjc_records::latch(fault,unsigned(BatchStatus::Geometry));
      return;
    }
  }
  forest_publish(*w,fault);
}

#include "pair.cuh"

inline int launch_forest_round(cudaStream_t stream, ForestWriter* w, unsigned* fault,
                               const BatchPlan& plan, uint64_t index, unsigned max_blocks,
                               F128 rho, unsigned count, const F128* rho_dev = nullptr) {
  constexpr unsigned threads = bjc::REDUCE_THREADS;
  const bool shared = (index & ForestWriter::SHARED_TICK_BIT) != 0;
  const unsigned layer = unsigned((index & ~ForestWriter::SHARED_TICK_BIT)>>32);
  const unsigned round = unsigned(index);
  if (!max_blocks || max_blocks > 4096 || !plan.forests || plan.forests > 16 ||
      layer >= plan.layers || layer >= 6 || !count || count > 4 || (shared && count != 1))
    return int(cudaErrorInvalidValue);
  const unsigned axes = plan.axes[layer];
  if (axes > 37 || plan.slot_log > 4 || round > axes+plan.slot_log ||
      count-1 > axes+plan.slot_log-round) return int(cudaErrorInvalidValue);
  if (round > axes) {
    forest_slot_suffix<<<1,threads,0,stream>>>(w,fault,index,rho,count,rho_dev);
    return int(cudaGetLastError());
  }
  if (round > plan.columns) {
    const bool bind = (round-plan.columns)%2 == 0;
    if (count > 2 || (count == 2 && (bind || round == axes))) return int(cudaErrorInvalidValue);
    if (bind) forest_bind_publish<<<1,threads,0,stream>>>(w,fault,index,rho,rho_dev);
    else forest_row_pair<<<1,threads,0,stream>>>(w,fault,index,rho,count,rho_dev);
    return int(cudaGetLastError());
  }
  if (count != 1) return int(cudaErrorInvalidValue);

  bool compact = round < plan.columns, folded = true;
  ForestGrid all{}, step{}, patterns{}, buckets{}, bins{}, narrow{}, wide{}, packed{}, dense{};
  for (unsigned f = 0; f < plan.forests; ++f) {
    const auto& shape = plan.shapes[f];
    const auto& child = shape.children[layer];
    if (shape.columns > plan.columns || shape.rows > 12 || child.bits > shape.rows)
      return int(cudaErrorInvalidValue);
    if (round < shape.columns || round == plan.columns) {
      const unsigned parents = layer ? shape.children[layer-1].bits : 0;
      const unsigned k = round < shape.columns ? round : shape.columns;
      if (parents > 12 || shape.columns > 35) return int(cudaErrorInvalidValue);
      const uint64_t jobs = uint64_t(1)<<(shape.columns-k+parents);
      const uint64_t blocks = (jobs+threads-1)/threads;
      const unsigned n = blocks < max_blocks ? unsigned(blocks) : max_blocks;
      folded &= k > child.packed;
      compact &= jobs <= 4*threads;
      all.blocks += n;
      const uint64_t step_jobs = jobs > 1 ? jobs>>1 : 1;
      const uint64_t step_blocks = (step_jobs+threads-1)/threads;
      step.blocks += step_blocks < max_blocks ? unsigned(step_blocks) : max_blocks;
      const unsigned height = shape.rows-child.bits;
      const bool striped = shape.rows >= 6 && shape.columns >= 11 &&
          shape.rows+shape.columns >= 24 && child.arity == 4 &&
          height+child.packed == 4 && (height == 0 || height == 2);
      if (child.arity > 1 && height < 4 && (!k || k < child.packed || (striped && k == child.packed)))
        patterns.blocks += max_blocks < 256 ? max_blocks : 256;
      const bool bucketed = striped && !height && !k;
      if (bucketed) {
        const unsigned cols_log = shape.columns-1;
        const unsigned inner_log = (cols_log+parents+1)/2;
        const unsigned col_tile_log = cols_log > inner_log ? cols_log-inner_log : 0;
        const uint64_t units = uint64_t(1)<<((parents-2)+col_tile_log);
        buckets.blocks += units < max_blocks ? unsigned(units) : max_blocks;
      } else if (striped && k < child.packed) {
        auto& grid = height+k == 1 ? bins : height+k == 2 ? narrow : wide;
        grid.blocks += parents < 8 ? 256 : 1u<<parents;
      } else {
        (k < child.packed ? packed : dense).blocks += n;
      }
    }
    all.end[f] = all.blocks;
    step.end[f] = step.blocks;
    patterns.end[f] = patterns.blocks;
    buckets.end[f] = buckets.blocks;
    bins.end[f] = bins.blocks;
    narrow.end[f] = narrow.blocks;
    wide.end[f] = wide.blocks;
    packed.end[f] = packed.blocks;
    dense.end[f] = dense.blocks;
  }
  if (!all.blocks) return int(cudaErrorInvalidValue);
  if (folded && compact) {
    forest_compact<<<1,threads,0,stream>>>(w,fault,index,rho,rho_dev);
    return int(cudaGetLastError());
  }
  forest_round_prepare<<<1,threads,0,stream>>>(w,fault,index,rho,rho_dev);
  if (const auto err = cudaGetLastError()) return int(err);
  if (folded) {
    if (round < plan.columns) {
      forest_dense_step<true><<<step.blocks,threads,0,stream>>>(w,fault,step);
    } else {
      forest_dense_step<false><<<step.blocks,threads,0,stream>>>(w,fault,step);
    }
    if (const auto err = cudaGetLastError()) return int(err);
    forest_round_publish<<<1,threads,0,stream>>>(w,fault);
    return int(cudaGetLastError());
  }
  if (patterns.blocks) {
    forest_patterns<<<patterns.blocks,threads,0,stream>>>(w,fault,patterns);
    if (const auto err = cudaGetLastError()) return int(err);
  }
  const auto& fill = round ? dense : all;
  if (fill.blocks) {
    forest_fill<<<fill.blocks,threads,0,stream>>>(w,fault,fill);
    if (const auto err = cudaGetLastError()) return int(err);
  }
  if (buckets.blocks) {
    forest_round_buckets<<<buckets.blocks,threads,0,stream>>>(w,fault,buckets);
    if (const auto err = cudaGetLastError()) return int(err);
  }
  if (bins.blocks) {
    if (const auto err = launch_forest_bins(stream,w,fault,bins)) return err;
  }
  if (narrow.blocks) {
    if (const auto err = launch_forest_tiles<false>(stream,w,fault,narrow)) return err;
  }
  if (wide.blocks) {
    if (const auto err = launch_forest_tiles<true>(stream,w,fault,wide)) return err;
  }
  if (packed.blocks) {
    forest_round_grid<true><<<packed.blocks,threads,0,stream>>>(w,fault,packed);
    if (const auto err = cudaGetLastError()) return int(err);
  }
  if (dense.blocks) {
    forest_round_grid<false><<<dense.blocks,threads,0,stream>>>(w,fault,dense);
    if (const auto err = cudaGetLastError()) return int(err);
  }
  forest_round_publish<<<1,threads,0,stream>>>(w,fault);
  return int(cudaGetLastError());
}
