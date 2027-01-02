#pragma once

// The children of a split sum to their parent, even at a zero or unit draw.
template<unsigned Bits>
__device__ __forceinline__ void forest_split_weight(F128* dst, F128 value, const F128* point) {
  if constexpr (!Bits) {
    *dst = value;
  } else {
    const auto high = f128_mul(value,point[Bits-1]);
    forest_split_weight<Bits-1>(dst,f128_add(value,high),point);
    forest_split_weight<Bits-1>(dst+(256u<<(Bits-1)),high,point);
  }
}

template<bool Wide>
__device__ __forceinline__ void forest_cross_tables(F128* table, const F128* patterns,
                                                    const F128* point, F128 rho) {
  constexpr unsigned bits = Wide ? 2 : 3;
  constexpr unsigned plane = 256u<<bits;
  const unsigned index = threadIdx.x;
  #pragma unroll
  for (unsigned pair = 0; pair < 2; ++pair) {
    const auto* x = patterns+32*pair;
    const auto u = f128_mul(x[index&15],x[16+(index>>4)]);
    auto* dst = table+pair*(Wide ? 3 : 1)*plane+index;
    const auto* weights = point+pair*bits;
    if constexpr (Wide) {
      // A folded byte has two nibble coefficients 1+rho and rho.
      const auto d = f128_mul(u,rho), e = f128_mul(d,rho);
      forest_split_weight<bits>(dst,f128_add(u,e),weights);
      forest_split_weight<bits>(dst+plane,f128_add(d,e),weights);
      forest_split_weight<bits>(dst+2*plane,e,weights);
    } else {
      forest_split_weight<bits>(dst,u,weights);
    }
  }
}

template<bool Wide>
__device__ __forceinline__ F128 forest_cross(const F128* t, unsigned a, unsigned b) {
  const auto ll = t[(a&15)+16*(b&15)];
  if constexpr (!Wide) return ll;
  constexpr unsigned plane = 4*256;
  const auto lh = t[plane+(a&15)+(b&240)];
  const auto hl = t[plane+((a>>4)&15)+16*(b&15)];
  const auto hh = t[2*plane+((a>>4)&15)+(b&240)];
  return f128_add(f128_add(ll,hh),f128_add(lh,hl));
}

template<bool Wide>
__device__ __forceinline__ void forest_tile_pair(const F128* table, unsigned a, unsigned b,
                                                 bool at_one, F128 (&out)[4]) {
  constexpr unsigned width = Wide ? 8 : 4;
  const auto lo = forest_cross<Wide>(table,a,b);
  const auto hi = forest_cross<Wide>(table,a>>width,b>>width);
  const auto mixed = f128_add(forest_cross<Wide>(table,a,b>>width),
                              forest_cross<Wide>(table,a>>width,b));
  const F128 q[3]{lo,mixed,f128_add(mixed,f128_add(lo,hi))};
  F128 nodes[7];
  bjc_recipe::quadratic_at_nodes(bjc_recipe::BinaryOps{},q,nodes);
  out[0] = at_one ? hi : lo;
  #pragma unroll
  for (unsigned i = 1; i < 4; ++i) out[i] = nodes[i-1];
}

template<bool Wide, bool Leaves>
__device__ __forceinline__ void forest_tile_sum(const ForestBank& bank, uint64_t group,
                                                uint64_t tile, const F128* table, bool at_one,
                                                F128 (&out)[4]) {
  constexpr unsigned bits = Wide ? 2 : 3;
  constexpr unsigned samples = 1u<<(2*bits);
  constexpr unsigned per_word = (Leaves ? 2 : 8)>>(Wide ? 1 : 0);
  constexpr unsigned half = (Wide ? 3 : 1)*(256u<<bits);
  const uint64_t first = tile*(samples/per_word);
  bjc::F128Accumulator sums[4];
  unsigned si = 0;
  #pragma unroll 1
  for (unsigned word = 0; word < samples/per_word; ++word) {
    const auto& run = forest_cached_find<false>(bank.tiles,first+word,si);
    uint64_t child[4]{};
    if (run.recipe) {
      const auto rank = run.base+(run.recipe == 1 ? first+word-run.first : 0);
      const auto* src = bank.stripes+stripe_index(bank.tiles.work,rank,Leaves ? group : 4*group);
      #pragma unroll
      for (unsigned j = 0; j < 4; ++j)
        child[j] = Leaves ? stripe_child(*src,j) : src[j];
    }
    #pragma unroll 1
    for (unsigned p = 0; p < per_word; ++p) {
      const unsigned sample = word*per_word+p;
      const unsigned shift = p*(Wide ? 16 : 8);
      unsigned mask[4];
      #pragma unroll
      for (unsigned j = 0; j < 4; ++j) mask[j] = unsigned(child[j]>>shift);
      F128 x[4], y[4];
      forest_tile_pair<Wide>(table+256*(sample%(1u<<bits)),mask[0],mask[1],at_one,x);
      forest_tile_pair<Wide>(table+half+256*(sample>>bits),mask[2],mask[3],at_one,y);
      #pragma unroll
      for (unsigned j = 0; j < 4; ++j) sums[j].add(x[j],y[j]);
    }
  }
  // All samples participate, including identity stripes. Their inner equality
  // weights sum to one, so the seeded reply needs one correction per tile.
  #pragma unroll
  for (unsigned j = 0; j < 4; ++j) out[j] = f128_add(sums[j].reduce(),BatchOne);
}

template<bool Wide>
__global__ void forest_weighted_tiles(ForestWriter* w, unsigned* fault,
                                      const __grid_constant__ ForestGrid grid) {
  if (*fault) return;
  unsigned block, nblocks;
  const unsigned f = grid.locate_block(block,nblocks);
  const auto& b = w->b;
  const auto& bank = w->banks[f];
  const auto r = bank.geometry(b);
  constexpr unsigned tile_log = Wide ? 4 : 6;
  const unsigned k = r.k+tile_log;
  if (!bank.stripe_words || (r.height != 0 && r.height != 2) ||
      r.height+r.k != (Wide ? 3 : 2) || r.stored || k >= bank.column_log ||
      batch_arity(b,f) != 4 || nblocks%r.groups || bank.pattern_capacity[0] < 64*r.groups) {
    if (!block && !threadIdx.x) bjc_records::latch(fault,unsigned(BatchStatus::Geometry));
    return;
  }
  const unsigned cols = bank.column_log-k-1;
  const auto eq = forest_equality(bank,k,cols+r.parents);
  const auto& map = bank.maps[k];
  const auto group = block%r.groups;
  const uint64_t start = block/r.groups*blockDim.x+threadIdx.x;
  const uint64_t stride = nblocks/r.groups*blockDim.x;
  if (start-threadIdx.x >= map.work) return;
  extern __shared__ F128 cross_tables[];
  forest_cross_tables<Wide>(cross_tables,bank.patterns[0]+64*group,bank.point+r.k,
                            Wide ? b.leaf_point[r.prior] : F128{});
  __syncthreads();
  const bool at_one = batch_equal(b.point[b.next],{});
  F128 sums[4]{};
  for (uint64_t i = start; i < map.work; i += stride) {
    const auto& span = map.find<true>(i);
    const auto col = span.first+i-span.base;
    F128 values[4];
    if (r.height) forest_tile_sum<Wide,false>(bank,group,col,cross_tables,at_one,values);
    else forest_tile_sum<Wide,true>(bank,group,col,cross_tables,at_one,values);
    const auto base = group<<cols;
    const auto mass = eq.mass(base+col,base+(span.recipe == 1 ? col+1 : span.end));
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) sums[j] = f128_add(sums[j],f128_mul(mass,values[j]));
  }
  forest_block_xor_reply<4>(sums,w->node.output+4*f);
}
