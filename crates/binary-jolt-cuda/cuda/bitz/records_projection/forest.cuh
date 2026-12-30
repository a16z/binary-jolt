#pragma once

// Included inside bjc_tree. Each generation uses the occupancy computed by
// the dry run, including a single physical slot per repeated nonzero run.
struct ForestGeneration { uint64_t work, representatives, spans, reserved; };

BJC_BATCH bool forest_block() {
  return blockDim.x == bjc::REDUCE_THREADS && blockDim.y == 1 && blockDim.z == 1 &&
      gridDim.x <= 4096 && gridDim.y == 1 && gridDim.z == 1 &&
      cooperative_groups::this_grid().is_valid();
}

struct ForestBank {
  using U = uint64_t;
  using Map = bjc_intervals::Map;
  const bjc_bitz::Arithmetic* owner;
  U generation;
  unsigned forest, levels;
  const ForestGeneration* plan;
  Map initial;
  Map* maps;
  bjc_intervals::Span* spans;
  uint8_t* parity;
  U span_capacity, parity_capacity;
  F128 *bank[2], *bases, *roots;
  U capacity[2], base_capacity, root_capacity;
  BitzBitViewArgs bits;
  unsigned row_log, column_log, table_log;
  F128 *patterns[2], *partials, *point, *equality;
  U pattern_capacity[2], partial_capacity, point_capacity, equality_capacity;
  U *stripes, stripe_words;
  Map tiles;
  BatchStep produced;
  const F128* destination;

  BJC_BATCH bool valid(const Map& map, unsigned k) const {
    if (k >= levels || !plan || !map.spans || map.length > map.capacity || !map.length)
      return false;
    const auto& expected = plan[k];
    return map.work == expected.work && map.representatives == expected.representatives &&
        expected.spans == map.length && !expected.reserved &&
        map.spans[map.length-1].end == (U(1) << (column_log-k));
  }

#include "forest/patterns.cuh"

  // A group is explicit iff it crosses a recipe boundary or contains explicit data.
  // Grouping directly from the initial map gives every layer the same immutable spans.
  BJC_BATCH void build_maps() const {
    const unsigned k = forest_rank();
    if (k >= column_log) return;
    const auto& gen = plan[k+1];
    U offset = 0;
    for (unsigned i = 1; i <= k; ++i) {
      if (plan[i].spans > span_capacity-offset) { maps[k] = {}; return; }
      offset += plan[i].spans;
    }
    if (gen.spans > span_capacity-offset) { maps[k] = {}; return; }
    Map out{spans+offset,gen.spans,0,0,0};
    maps[k] = bjc_intervals::regroup(initial,U(2)<<k,out,gen.work,gen.representatives)
        ? out : Map{};
  }

  BJC_BATCH BatchStatus start(const BatchCursor& b, const bjc_bitz::Arithmetic& front,
                             unsigned index, F128* out) {
    if (!forest_block() || (U(bank[0]) | U(bank[1])) % 32) return BatchStatus::Geometry;
    if (!batch_matches(b,front) || index >= b.forests || !out || !b.point ||
        b.point_capacity < b.columns || front.check(bjc_bitz::Step::Forest) != bjc_bitz::Status::Ok)
      return BatchStatus::Stale;
    const auto& shape = b.shapes[index];
    const U rows = U(1) << shape.rows;
    if (b.table_log >= 32 || (1u << b.table_log) >= 32) return BatchStatus::Geometry;
    if (levels != shape.columns+1 || base_capacity < rows || root_capacity < initial.work ||
        !bases || !roots || !bank[0] || !bank[1] || bank[0] == bank[1] ||
        !maps || !spans || !parity || parity_capacity < rows) return BatchStatus::Geometry;
    const auto& source = front.occupancy[index/2];
    if (!source.spans || source.length != initial.length || !initial.spans ||
        source.length > source.capacity || initial.length > initial.capacity)
      return BatchStatus::Geometry;
    for (U i = 0; i < initial.length; ++i)
      if (source.spans[i].end != initial.spans[i].end ||
          source.spans[i].recipe != initial.spans[i].recipe) return BatchStatus::Stale;
    BitzBitViewArgs view = front.input.bits;
    if (index) {
      const auto& aux = front.aux[(index-1)/2];
      if (!batch_sealed(front,(index-1)/2,b.generation) ||
          aux.count*128 != rows << shape.columns) return BatchStatus::Stale;
      view = {{U(aux.data),0,0,0},0,0,0};
    }
    if (!forest_rank()) {
      owner = &front;
      generation = b.generation;
      forest = index;
      row_log = shape.rows;
      column_log = shape.columns;
      table_log = b.table_log;
      bits = view;
      produced = {};
      destination = nullptr;
    }
    forest_sync();
    if (!valid(initial,0)) return BatchStatus::Geometry;
    U work = 0, reps = 0, end = 0;
    for (U i = 0; i < initial.length; ++i) {
      const auto& span = initial.spans[i];
      if (span.first != end || span.end <= end || span.base != work) return BatchStatus::Geometry;
      work += span.jobs();
      reps += span.recipe > 1;
      end = span.end;
    }
    if (work != initial.work || reps != initial.representatives) return BatchStatus::Geometry;
    build_maps();
    for (U i = forest_rank(); i < rows; i += forest_size()) {
      const auto lift = batch_lift(front,index,unsigned(i));
      bases[i] = batch_base(lift);
      parity[i] = uint8_t(lift.lo & 1);
    }
    forest_sync();
    for (unsigned k = 0; k < column_log; ++k)
      if (!valid(maps[k],k+1)) return BatchStatus::Geometry;
    if (stripe_words) {
      if (column_log < 4 || row_log < 2 || maps[3].work*(U(1)<<(row_log-2)) > stripe_words)
        return BatchStatus::Geometry;
      if (!forest_rank()) tiles = maps[3];
    }
    const unsigned top = row_log%2 ? 1 : 2;
    const unsigned height = row_log-top;
    const unsigned width = 1u << (height < table_log ? height : table_log);
    bjc_intervals::Equality eq{};
    if (!subsets(height) || !weights(b,0,0,eq)) return BatchStatus::Geometry;
    F128 sum[1]{};
    // Height four reserves P/16 fields. Cache P/64 + P/256 + ... at
    // the end, keeping the prefix free until the next lower level.
    if (height >= 6) {
      if (initial.work > (capacity[0] >> (row_log-4)) || (capacity[0]&1) || width != 8)
        return BatchStatus::Geometry;
      const U prefix = upper(height)-bank[0];
      for (unsigned k = 0; k < column_log; ++k)
        if (maps[k].work > (prefix >> (row_log > 8 ? row_log-8 : 0)))
          return BatchStatus::Geometry;
    }
    if (auto* pairs = paired_bytes()) {
      // All odd folds above height four must leave the lookup table intact.
      const U prefix = pairs-bank[1];
      for (unsigned k = 0; k < column_log; k += 2)
        if (maps[k].work > (prefix >> (row_log-6))) return BatchStatus::Geometry;
      for (U i = forest_rank(); i < rows*4096; i += forest_size()) {
        const auto* t = patterns[0]+(i>>16)*512;
        pairs[i] = f128_mul(t[i&255],t[256+((i>>8)&255)]);
      }
      forest_sync();
    }
    start_roots_dev(eq,width,height,sum);
    if (!forest_rank()) sum[0] = f128_add(sum[0],BatchOne);
    if (!forest_sum(sum,partials,partial_capacity,initial.work,out)) return BatchStatus::Geometry;
    return BatchStatus::Ok;
  }

  BJC_BATCH F128* upper(unsigned height) const {
    U offset = capacity[0];
    for (unsigned h = 6; h <= height; h += 2)
      offset -= initial.work << (row_log-h);
    return bank[0]+offset;
  }

  // The last reader is the height-four fill, before its first odd fold.
  BJC_BATCH F128* paired_bytes() const {
    const U size = U(4096)<<row_log;
    return row_log >= 7 && initial.work >= (U(1)<<18) && capacity[1] >= size
        ? bank[1]+(capacity[1]-size) : nullptr;
  }

  BJC_BATCH F128 node_product(U word, unsigned row, unsigned width) const {
    const auto* pairs = paired_bytes();
    if (pairs) width = 16;
    const unsigned mask = (1u << width)-1;
    const auto* table = (pairs ? pairs : patterns[0])+((row/width)<<width);
    F128 product = BatchOne;
    bool empty = true;
    while (word) {
      const unsigned digit = unsigned(word)&mask;
      if (digit) {
        product = empty ? table[digit] : f128_mul(product,table[digit]);
        empty = false;
      }
      word >>= width;
      table += mask+1;
    }
    return product;
  }

  __device__ __noinline__ void start_roots_dev(const bjc_intervals::Equality& eq,
                                               unsigned width, unsigned height, F128 (&sum)[1]) const {
    __shared__ U staged_runs[STAGED_RUNS * bjc::BITZ_RUN_WORDS];
    const bool stage = bits.compact && bits.rectangles <= STAGED_RUNS;
    if (stage)
      for (unsigned i = threadIdx.x; i < bits.rectangles; i += blockDim.x)
        bjc::bitz_run(bits,i,staged_runs+i*bjc::BITZ_RUN_WORDS);
    __syncthreads();
    bjc::BitzBitReader reader{stage ? staged_runs : nullptr,~U(0)};
    const U work = initial.work;
    const unsigned top = 1u << (row_log-height);
    const F128* children = nullptr;
    for (unsigned h = 6; h <= height; h += 2) {
      auto* output = upper(h);
      const unsigned arity = h == height ? top : 4;
      const U count = work << (row_log-h);
      for (U i = forest_rank(); i < count; i += forest_size()) {
        const U slot = i/arity%work;
        const unsigned row = unsigned(i/arity/work)*arity + unsigned(i%arity);
        if (h == 6) {
          const auto& span = initial.find<true>(slot);
          const U col = span.first+slot-span.base;
          const U word = bjc::bitz_bits(bits,(col<<row_log)+64*row,64,reader);
          output[i] = node_product(word,64*row,8);
        } else {
          const auto* v = children+4*(row*work+slot);
          output[i] = f128_mul(f128_mul(v[0],v[1]),f128_mul(v[2],v[3]));
        }
      }
      forest_sync();
      children = output;
    }
    for (U i = forest_rank(); i < work; i += forest_size()) {
      const auto& span = initial.find<true>(i);
      const U col = span.first+i-span.base;
      F128 value;
      if (children) {
        const auto* v = children+i*top;
        value = f128_mul(v[0],v[1]);
        if (top == 4) value = f128_mul(value,f128_mul(v[2],v[3]));
      } else {
        const U word = bjc::bitz_bits(bits,col<<row_log,1u<<row_log,reader);
        value = node_product(word,0,width);
      }
      roots[i] = value;
      const auto mass = eq.mass(col,span.recipe == 1 ? col+1 : span.end);
      sum[0] = f128_add(sum[0],f128_mul(mass,f128_add(value,BatchOne)));
    }
  }

  template<unsigned A>
  struct Reader {
    const ForestBank& storage;
    const Map& map;
    const F128* values;
    U span;
    unsigned packed;

    BJC_BATCH void read(U group, U column, F128 (&out)[A]) const {
      if (values) {
        bjc_intervals::Bank<A>{map,values}.read(group,column,out);
        return;
      }
      if constexpr (A == 1) {
        const auto& run = storage.initial.find<false>(column);
        out[0] = !run.recipe ? BatchOne :
            storage.roots[run.base+(run.recipe == 1 ? column-run.first : 0)];
      } else {
        storage.packed_read<A>(group,column,span,packed,out);
      }
    }
  };

  struct Round {
    const Map& current;
    U groups, span;
    unsigned height, parents, stop, k, prior, first, side;
    bool stored;
  };

  BJC_BATCH const F128* values(const Round& r, unsigned k) const {
    if (!k && !r.first && r.height >= 6) return upper(r.height);
    return bank[(k-r.first)%2];
  }

  BJC_BATCH Round geometry(const BatchCursor& b) const {
    const auto& shape = b.shapes[forest];
    const unsigned height = row_log-shape.children[b.layer].bits;
    const unsigned parents = batch_parent_bits(b,forest);
    const unsigned stop = b.columns+parents;
    const unsigned k = b.next < column_log ? b.next : column_log+b.next-b.columns;
    const unsigned prior = b.next == b.columns && column_log ? column_log-1 : b.next-1;
    const unsigned first = shape.children[b.layer].packed;
    const auto& current = !k || !column_log ? initial : maps[(k < column_log ? k : column_log)-1];
    const U groups = U(1) << (parents-(k > column_log ? k-column_log : 0));
    const U span = U(1) << height;
    const unsigned side = (k-first)%2;
    const bool stored = k >= first;
    return {current,groups,span,height,parents,stop,k,prior,first,side,stored};
  }

  BJC_BATCH BatchStatus check_round(const BatchCursor& b, F128* reply, unsigned arity) const {
    const auto step = BatchStep{&b,b.generation,b.layer,b.next};
    if (b.front != owner || generation != b.generation || !batch_current(b,step) ||
        forest >= b.forests || b.stage != BatchStage::Rounds || !reply ||
        arity != batch_arity(b,forest)) return BatchStatus::Stale;
    const auto& shape = b.shapes[forest];
    if (row_log != shape.rows || column_log != shape.columns) return BatchStatus::Stale;
    const auto expected = !forest ? owner->input.bits :
        BitzBitViewArgs{{U(b.sources[(forest-1)/2]),0,0,0},0,0,0};
    if (bits.rectangles != expected.rectangles || bits.bit_offset != expected.bit_offset ||
        bits.compact != expected.compact) return BatchStatus::Stale;
    for (unsigned i = 0; i < 4; ++i)
      if (bits.p[i] != expected.p[i]) return BatchStatus::Stale;
    const unsigned stop = b.columns+batch_parent_bits(b,forest);
    if (b.next > stop || (b.next >= column_log && b.next < b.columns)) return BatchStatus::Order;
    const auto r = geometry(b);
    if ((r.k && (produced.owner != &b || produced.generation != generation ||
        produced.layer != b.layer || produced.index != r.prior)) ||
        (!r.k && produced.owner && produced.layer >= b.layer)) return BatchStatus::Order;
    if (arity == 1 ? r.first != 1 :
        r.first > column_log || (r.first && r.first+r.height > table_log+1))
      return BatchStatus::Geometry;
    if (!valid(r.current,r.k < column_log ? r.k : column_log) ||
        (r.stored && capacity[r.side] < r.groups*r.current.work*arity)) return BatchStatus::Geometry;
    return BatchStatus::Ok;
  }
};
