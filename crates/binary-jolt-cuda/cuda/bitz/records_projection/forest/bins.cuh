#pragma once

// At leaf step one a physical slot covers four columns. Row groups share
// the column mass and the stripe address, including for repeated runs.
__global__ void forest_bin_weights(ForestWriter* w, unsigned* fault,
                                   const __grid_constant__ ForestGrid grid) {
  if (*fault) return;
  uint64_t rank, stride;
  const unsigned f = grid.locate(rank,stride);
  const auto& bank = w->banks[f];
  const auto r = bank.geometry(w->b);
  if (!bank.stripe_words || r.height || r.k != 1 || r.first != 4 ||
      batch_arity(w->b,f) != 4 || bank.column_log < 12 || r.parents < 4 ||
      r.parents+2 != bank.row_log || bank.maps[1].work > bank.capacity[1]/2) {
    if (!rank) bjc_records::latch(fault,unsigned(BatchStatus::Geometry));
    return;
  }
  const auto& after = bank.maps[1];
  auto* weights = bank.bank[1];
  auto* offsets = reinterpret_cast<uint64_t*>(weights+after.work);
  const unsigned cols = bank.column_log-2;
  const auto eq = forest_equality(bank,1,cols+r.parents);
  const bjc_intervals::Equality columns{bank.point+1,nullptr,cols,0};
  const unsigned low = eq.inner_log;
  for (uint64_t i = rank; i < after.work; i += stride) {
    const auto& run = after.find<true>(i);
    const uint64_t col = run.first+i-run.base;
    const auto& tile = bank.tiles.find<false>(col/4);
    if (!tile.recipe) {
      bjc_records::latch(fault,unsigned(BatchStatus::Geometry));
      return;
    }
    const uint64_t stripe = tile.base+(tile.recipe == 1 ? col/4-tile.first : 0);
    offsets[i] = 4*stripe+col%4;
    if (run.recipe == 1) {
      const auto upper = batch_weight(columns.point+low,cols-low,col>>low);
      weights[i] = f128_mul(eq.halves[col&((uint64_t(1)<<low)-1)],upper);
    } else {
      weights[i] = columns.mass(col,run.end);
    }
  }
}

__device__ __forceinline__ unsigned forest_bin_key(unsigned bits) {
  bits &= 0x3333u;
  bits = (bits | (bits >> 2)) & 0x0f0fu;
  return (bits | (bits >> 4)) & 255u;
}

__device__ __forceinline__ void forest_bin_pair(const F128* src, unsigned key,
                                                F128 (&lo)[2], F128 (&hi)[2]) {
  #pragma unroll
  for (unsigned i = 0; i < 2; ++i) {
    const unsigned p = key>>i;
    lo[i] = src[4*i+((p&1)|((p>>1)&2))];
    hi[i] = src[4*i+(((p>>4)&1)|((p>>5)&2))];
  }
}

// For a fixed first pair sum the second quadratic's three coefficients
// before evaluating at the four nodes. Each warp contracts one bin row.
__device__ __forceinline__ void forest_bin_drain(const F128* src, const F128* bins,
                                                 bool at_one, F128 (&sums)[4]) {
  __shared__ F128 high[3][256], weighted[3][256];
  const unsigned i = threadIdx.x;
  F128 lo[2], hi[2], q[3];
  forest_bin_pair(src+8,i,lo,hi);
  const F128 left[2]{lo[0],f128_add(lo[0],hi[0])};
  const F128 right[2]{lo[1],f128_add(lo[1],hi[1])};
  bjc_recipe::quadratic(bjc_recipe::BinaryOps{},left,right,q);
  #pragma unroll
  for (unsigned j = 0; j < 3; ++j) high[j][i] = q[j];
  __syncthreads();
  for (unsigned a = i/32; a < 256; a += bjc::REDUCE_WARPS) {
    bjc::F128Accumulator coeff[3];
    #pragma unroll 1
    for (unsigned b = i%32; b < 256; b += 32) {
      const F128 weight = bins[256*a+b];
      if (!(weight.lo|weight.hi)) continue;
      #pragma unroll
      for (unsigned j = 0; j < 3; ++j) coeff[j].add(weight,high[j][b]);
    }
    #pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
      const auto value = bjc::warp_reduce_xor(coeff[j].reduce());
      if (!(i%32)) weighted[j][a] = value;
    }
  }
  __syncthreads();
  #pragma unroll
  for (unsigned j = 0; j < 3; ++j) q[j] = weighted[j][i];
  F128 eval[4], nodes[7];
  bjc_recipe::quadratic_at_nodes(bjc_recipe::BinaryOps{},q,nodes);
  forest_bin_pair(src,i,lo,hi);
  evals<2>(at_one,lo,hi,eval);
  const auto endpoint = at_one ? f128_add(q[0],f128_add(q[1],q[2])) : q[0];
  sums[0] = f128_mul(eval[0],endpoint);
  #pragma unroll
  for (unsigned j = 1; j < 4; ++j) sums[j] = f128_mul(eval[j],nodes[j-1]);
}

__global__ void forest_round_bins(ForestWriter* w, const unsigned* fault,
                                  const __grid_constant__ ForestGrid grid) {
  static_assert(bjc::REDUCE_THREADS == 256);
  if (*fault) return;
  unsigned block, blocks;
  const unsigned f = grid.locate_block(block,blocks);
  const auto& bank = w->banks[f];
  const auto& b = w->b;
  const auto r = bank.geometry(b);
  const auto work = bank.maps[1].work;
  const auto* weights = bank.bank[1];
  const auto* offsets = reinterpret_cast<const uint64_t*>(weights+work);
  const bool at_one = batch_equal(b.point[b.next],{});
  // Short domains cost less to evaluate directly than to clear and drain
  // all 65536 masks. Taller domains recycle the retired dense bank by CTA.
  constexpr unsigned entries = 1u<<16;
  const auto slots = bank.capacity[0]/entries;
  const bool grouped = work >= entries/4 && slots;
  if (grouped && slots < blocks) blocks = unsigned(slots);
  if (block >= blocks || block >= r.groups) return;
  F128 total[4]{};
  for (uint64_t group = block; group < r.groups; group += blocks) {
    const F128* src = bank.patterns[1]+16*group;
    F128* bins = grouped ? bank.bank[0]+uint64_t(block)*entries : nullptr;
    if (grouped) {
      for (unsigned j = threadIdx.x; j < entries; j += blockDim.x) bins[j] = {};
      __syncthreads();
    }
    F128 sums[4]{}, correction{};
    for (uint64_t j = threadIdx.x; j < work; j += blockDim.x) {
      const uint64_t addr = offsets[j];
      const auto word = bank.stripes[stripe_index(bank.tiles.work,addr/4,group)];
      const unsigned bits = unsigned(word>>(16*(addr%4)))&0xffffu;
      if (!bits) continue;
      const unsigned a = forest_bin_key(bits), z = forest_bin_key(bits>>2);
      const auto weight = weights[j];
      if (grouped) {
        auto* dst = reinterpret_cast<unsigned long long*>(bins+256*a+z);
        atomicXor_block(dst,static_cast<unsigned long long>(weight.lo));
        atomicXor_block(dst+1,static_cast<unsigned long long>(weight.hi));
        correction = f128_add(correction,weight);
      } else {
        F128 lo[4], hi[4];
        #pragma unroll
        for (unsigned h = 0; h < 4; ++h) {
          const auto p = stripe_child(bits,h);
          lo[h] = src[4*h+(p&3)];
          hi[h] = src[4*h+(p>>2)];
        }
        forest_eval_add<4,true>(at_one,lo,hi,weight,sums);
      }
    }
    if (grouped) {
      __syncthreads();
      forest_bin_drain(src,bins,at_one,sums);
      // The reply starts at one. Remove the mass of each included sample.
      for (auto& sum : sums) sum = f128_add(sum,correction);
    }
    F128 reduced[4];
    bjc::block_reduce(sums,reduced);
    if (!threadIdx.x) {
      const auto row = batch_weight(bank.point+bank.column_log-1,r.parents,group);
      #pragma unroll
      for (unsigned j = 0; j < 4; ++j)
        total[j] = f128_add(total[j],f128_mul(row,reduced[j]));
    }
    __syncthreads();
  }
  forest_block_xor_reply<4>(total,w->node.output+4*f);
}

inline int launch_forest_bins(cudaStream_t stream, ForestWriter* w, unsigned* fault,
                              const ForestGrid& grid) {
  forest_bin_weights<<<grid.blocks,bjc::REDUCE_THREADS,0,stream>>>(w,fault,grid);
  if (const auto err = cudaGetLastError()) return int(err);
  forest_round_bins<<<grid.blocks,bjc::REDUCE_THREADS,0,stream>>>(w,fault,grid);
  return int(cudaGetLastError());
}
