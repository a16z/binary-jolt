#pragma once

#include "forest/grid.cuh"
BJC_BATCH bjc::PrimeWord batch_power_of_two(unsigned position) {
  return position < 64 ? bjc::PrimeWord{uint64_t(1) << position,0}
                       : bjc::PrimeWord{0,uint64_t(1) << (position-64)};
}

// Later left tensors replace the previous row axes with seven bit-position
// factors. Right exponents are powers of two as integers, without reduction.
BJC_BATCH bjc::PrimeWord batch_lift(const bjc_bitz::Arithmetic& front,
                                   unsigned forest, unsigned row) {
  if (forest & 1) return batch_power_of_two(row);
  const auto& shape = front.input.shape;
  const auto& p = front.selected.prime;
  const unsigned level = forest/2;
  auto lift = level ? prime_encode(batch_power_of_two(row & 127),p) : p.r;
  const unsigned offset = shape.bits-shape.dimensions[level];
  for (unsigned j = level ? 7 : 0; j < shape.row_log[level]; ++j) {
    const auto x = front.query[offset+j];
    lift = prime_mul(lift, (row >> j) & 1 ? x : prime_sub(p.r,x,p),p);
  }
  return prime_decode(lift,p);
}

// Factor a suffix of identical dummy records into two groups of low records.
// Each group carries one equality mass regardless of the suffix length.
static __device__ __noinline__
bool batch_dummy_constant(const BitzBitViewArgs& view, const BatchTerm& t,
                          const F128* point, F128* partials) {
  using U = uint64_t;
  F128 local_constant{};
  const U row_mask = (U(1) << t.row_log) - 1;
  const unsigned lane = batch_lane(), threads = batch_width();
  for (U i = blockIdx.x; i < view.rectangles; i += gridDim.x) {
    U d[bjc::BITZ_RUN_WORDS];
    bjc::bitz_run(view, i, d);
    const unsigned size = unsigned(d[1] & 255), width = unsigned((d[1] >> 8) & 255);
    if (width > size || size > t.row_log + t.column_log ||
        (d[0] & ((U(1) << size) - 1)) || d[0] >= (U(1) << (t.row_log + t.column_log)) ||
        d[4] > (U(1) << (size - width)))
      return false;
    if (d[4] == (U(1) << (size - width)) || d[2] >= d[3]) continue;
    const unsigned fixed = size > t.row_log ? size - t.row_log : 0;
    const unsigned bits = width > t.row_log ? width - t.row_log : 0;
    const unsigned high = fixed - bits, low = size - width - high;
    const U stride = U(1) << width, records = U(1) << low;
    const U live_low = d[4] & (records - 1), live_high = d[4] >> low;
    const U limit = stride < d[3] - d[2] ? stride : d[3] - d[2];
    const U num_words = (limit + 63) >> 6;
    const U total = num_words * records;
    F128 weights[2]{};
    d[4] = 0;
    for (U task = lane; task < total; task += threads) {
      const U j = task / num_words;
      const U w_idx = task - j * num_words;
      const U base = w_idx << 6;
      U run = limit - base < 64 ? limit - base : 64;
      U word = bjc::bitz_run_bits(d, d[0] + base, run);
      if (!word) continue;
      const unsigned bucket = j < live_low ? 1 : 0;
      const U row_base = d[0] + base + j * stride;
      if (!bits) {
        F128 acc{};
        while (word) {
#ifdef __CUDA_ARCH__
          const unsigned tz = unsigned(__ffsll(static_cast<long long>(word)) - 1);
#else
          const unsigned tz = unsigned(__builtin_ctzll(word));
#endif
          word &= word - 1;
          acc = f128_add(acc, t.rows[(row_base + tz) & row_mask]);
        }
        weights[bucket] = f128_add(weights[bucket], acc);
      } else if (t.row_log >= 6) {
        const auto factor = batch_weight(point, bits, base >> t.row_log);
        F128 acc{};
        while (word) {
#ifdef __CUDA_ARCH__
          const unsigned tz = unsigned(__ffsll(static_cast<long long>(word)) - 1);
#else
          const unsigned tz = unsigned(__builtin_ctzll(word));
#endif
          word &= word - 1;
          acc = f128_add(acc, t.rows[(row_base + tz) & row_mask]);
        }
        weights[bucket] = f128_add(weights[bucket], f128_mul(factor, acc));
      } else {
        while (word) {
#ifdef __CUDA_ARCH__
          const unsigned tz = unsigned(__ffsll(static_cast<long long>(word)) - 1);
#else
          const unsigned tz = unsigned(__builtin_ctzll(word));
#endif
          word &= word - 1;
          const auto factor = batch_weight(point, bits, (base + tz) >> t.row_log);
          weights[bucket] =
              f128_add(weights[bucket], f128_mul(factor, t.rows[(row_base + tz) & row_mask]));
        }
      }
    }
    if ((weights[0].lo | weights[0].hi | weights[1].lo | weights[1].hi) != 0) {
      const auto scale =
          batch_weight(point + fixed, t.column_log - fixed, d[0] >> (fixed + t.row_log));
      for (unsigned j = 0; j < 2; ++j) {
        if (!(weights[j].lo | weights[j].hi)) continue;
        const auto mass =
            f128_add(BatchOne, bjc_intervals::prefix(point + bits, high, live_high + j));
        local_constant = f128_add(local_constant, f128_mul(scale, f128_mul(mass, weights[j])));
      }
    }
  }
  F128 sum[1] = {local_constant};
  bjc::block_reduce(sum,partials+blockIdx.x);
  return true;
}

BJC_BATCH bool batch_equations(const BatchCursor& b, F128 disclosed,
                               F128& aggregate) {
  if (!b.draws) return false;
  for (unsigned i = 0; i < b.equations; ++i) {
    if (!batch_equal(b.identities[2*i],{b.claims[i][0],0}) ||
        !batch_equal(b.identities[2*i+1],{b.claims[i][1],0}) ||
        !batch_equal(b.coefficients[i],b.draws[i])) return false;
  }
  for (unsigned j = 0; j < b.columns + 2*b.layers + b.slot_log; ++j)
    if (!batch_equal(b.point[j],b.leaf_point[j])) return false;
  aggregate = {};
  for (unsigned i = 0; i < b.forests; ++i) {
    if (!batch_equal(b.leaves[i],b.states[i].claim)) return false;
    const auto coefficient = b.coefficients[b.shapes[i].leaf];
    aggregate = f128_add(aggregate,f128_mul(coefficient,f128_add(b.leaves[i],BatchOne)));
  }
  aggregate = f128_add(aggregate,f128_mul(b.coefficients[b.shapes[b.forests-1].parity],disclosed));
  return true;
}

// The parity contribution goes to each odd left lift and to bit zero of
// the committed right table. The terminal parity is on the value side.
BJC_BATCH F128 batch_row_weight(const BatchCursor& b, const ForestLease& lease, unsigned f, unsigned row) {
  const auto leaf = b.coefficients[b.shapes[f].leaf];
  const auto parity = b.coefficients[b.shapes[f].parity];
  const auto eq = batch_weight(b.leaf_point+b.columns,b.shapes[f].rows,row);
  const auto row_base = f128_add(fields(lease.p[4])[row],BatchOne);
  const auto odd = reinterpret_cast<const uint8_t*>(lease.p[14])[row];
  const auto weighted = f128_mul(f128_mul(leaf,eq),row_base);
  return odd ? f128_add(weighted,parity) : weighted;
}

BJC_BATCH bool batch_pieces(const BatchCursor& b, const bjc_bitz::Compiled& claim) {
  if (claim.count != b.arithmetic_count || claim.count > b.arithmetic_capacity ||
      claim.count > claim.capacity ||
      !claim.pieces || !claim.checked || !claim.endpoints || !b.arithmetic || claim.count <= b.forests/2)
    return false;
  return b.front && b.front->catalogue_pieces(claim);
}

BJC_BATCH BatchStatus batch_prepare_equations(BatchCursor& b, bjc_bitz::Arithmetic& front,
                                             F128* rows, unsigned capacity, F128 disclosed,
                                             const ForestLease* leases, const BatchReceipt (&opened)[2],
                                             const bjc_bitz::Compiled& claim) {
  if (b.stage != BatchStage::Leaves) return BatchStatus::Order;
  if (b.front != &front || front.step != bjc_bitz::Step::Forest || !batch_live(b))
    return BatchStatus::Stale;
  if (!batch_pieces(b,claim) || !rows)
    return BatchStatus::Geometry;
  if (!batch_receipt(b,opened[0],0,BatchSite::Leaves,b.leaves,b.forests) ||
      !opened[1].data ||
      !batch_receipt(b,opened[1],1,BatchSite::Combination,opened[1].data,b.equations))
    return BatchStatus::Receipt;
  b.draws = static_cast<const F128*>(opened[1].data);
  for (unsigned i = 0; i < b.equations; ++i) b.coefficients[i] = b.draws[i];
  if (!batch_equations(b,disclosed,b.aggregate)) return BatchStatus::Leaf;
  b.row_storage = rows;
  for (unsigned f = 0; f < b.forests; ++f) {
    const auto& shape = b.shapes[f];
    const unsigned count = 1u << shape.rows;
    if (count > capacity) return BatchStatus::Geometry;
    b.terms[f] = {shape.table,shape.rows,shape.columns,rows,fields(leases[f].p[8])};
    rows += count;
    capacity -= count;
  }
  return BatchStatus::Ok;
}

BJC_BATCH bool batch_rows(const BatchCursor& b, const ForestLease* leases, F128* output) {
  bool valid = true;
  const auto& front = *b.front;
  const auto* point = reinterpret_cast<const bjc::PrimeWord*>(front.input.workspace.point);
  if (!point) return false;
  for (unsigned i = forest_rank(); i < front.input.shape.bits; i += forest_size())
    if (!bjc::prime_zero(bjc::prime_sub_raw(point[i],front.query[i]))) valid = false;
  auto rows = b.row_storage;
  for (unsigned f = 0; f < b.forests; ++f) {
    const auto& t = b.terms[f];
    if (t.table != b.shapes[f].table || t.row_log != b.shapes[f].rows ||
        t.column_log != b.shapes[f].columns || t.rows != rows || t.columns != fields(leases[f].p[8])) {
      valid = false;
      break;
    }
    // The sumcheck has retired the two root equality halves. Reuse that
    // space for the final point, including the check during normalization.
    const unsigned low = t.low_log();
    const uint64_t inner = uint64_t(1) << low;
    const uint64_t size = inner + (t.column_log == low ? 0 : uint64_t(1) << (t.column_log-low));
    if (size > leases[f].n[8]) return false;
    for (uint64_t i = forest_rank(); i < size; i += forest_size()) {
      const auto value = i < inner ? batch_weight(b.leaf_point,low,i)
          : batch_weight(b.leaf_point+low,t.column_log-low,i-inner);
      if (output) reinterpret_cast<F128*>(leases[f].p[8])[i] = value;
      else if (!batch_equal(t.columns[i],value)) valid = false;
    }
    const unsigned count = 1u << t.row_log;
    if (leases[f].n[4] < count || leases[f].n[14]*16 < count) return false;
    for (unsigned i = forest_rank(); i < count; i += forest_size()) {
      const auto weight = batch_row_weight(b,leases[f],f,i);
      if (output) output[i] = weight;
      else {
        // Check the retained lift against the query independently of the projection.
        const auto lift = batch_lift(front,f,i);
        const auto odd = reinterpret_cast<const uint8_t*>(leases[f].p[14])[i];
        if (!batch_equal(rows[i],weight) || !batch_equal(fields(leases[f].p[4])[i],batch_base(lift)) ||
            odd != (lift.lo & 1)) valid = false;
      }
    }
    rows += count;
    if (output) output += count;
  }
  return !__syncthreads_or(!valid);
}

// The last selector retires the multiplicative pattern tables. Reuse them
// for sums of the leaf weights selected by each packed input byte.
BJC_BATCH bool batch_subsets(const BatchCursor& b, const ForestLease* leases, bool write) {
  bool valid = true;
  for (unsigned f = 0; f < b.forests; ++f) {
    const auto& t = b.terms[f];
    const unsigned width = 1u << t.subset_log();
    const unsigned count = 1u << (t.row_log-t.subset_log()+width);
    if (count > leases[f].n[2]) return false;
    auto* table = reinterpret_cast<F128*>(leases[f].p[2]);
    for (unsigned i = forest_rank(); i < count; i += forest_size()) {
      F128 value{};
      const auto* group = t.rows + (i >> width)*width;
      for (unsigned bit = 0; bit < width; ++bit)
        if ((i >> bit) & 1) value = f128_add(value,group[bit]);
      if (write) table[i] = value;
      else if (!batch_equal(table[i],value)) valid = false;
    }
  }
  return !__syncthreads_or(!valid);
}

// One partial per CTA fits in the 4096-field split scratch. The projection
// runs between these two uses of the scratch, on the same stream.
BJC_BATCH BatchStatus batch_leaf_terms(BatchCursor& b, const ForestLease* leases, F128* rows,
                                        F128* scratch, unsigned* fault, F128& dummy) {
  forest_sync();
  if (b.producer_status != BatchStatus::Ok) return b.producer_status;
  if (!batch_rows(b,leases,rows) && !batch_lane()) bjc_records::latch(fault,unsigned(BatchStatus::Leaf));
  forest_sync();
  const bool valid = !*fault;
  forest_sync();
  if (!valid) return BatchStatus::Leaf;
  if (!batch_subsets(b,leases,rows != nullptr) && !batch_lane())
    bjc_records::latch(fault,unsigned(BatchStatus::Leaf));
  if (!batch_dummy_constant(b.front->input.bits,b.terms[0],b.leaf_point,scratch) && !batch_lane())
    bjc_records::latch(fault,unsigned(rows ? BatchStatus::Geometry : BatchStatus::Leaf));
  forest_sync();
  if (*fault) return BatchStatus(*fault);
  if (!blockIdx.x) {
    F128 sum[1]{};
    for (unsigned i = batch_lane(); i < gridDim.x; i += batch_width())
      sum[0] = f128_add(sum[0],scratch[i]);
    bjc::block_reduce(sum,&dummy);
  }
  return BatchStatus::Ok;
}

BJC_BATCH BatchStatus batch_start_splits(BatchCursor& b, bjc_bitz::Arithmetic& front, const ForestLease* leases,
                                        F128* rows, unsigned capacity,
                                        const BatchReceipt (&opened)[2], bjc_bitz::Compiled& claim,
                                        F128* scratch, unsigned* fault) {
  if (blockDim.y != 1 || blockDim.z != 1) return BatchStatus::Geometry;
  if (!blockIdx.x) {
    const auto disclosed = batch_terminal<true>(b,front);
    if (!batch_lane())
      b.producer_status = batch_prepare_equations(b,front,rows,capacity,disclosed,leases,opened,claim);
  }
  F128 dummy{};
  const auto status = batch_leaf_terms(b,leases,rows,scratch,fault,dummy);
  if (status != BatchStatus::Ok || forest_rank()) return status;
  if (!batch_live(b)) return BatchStatus::Stale;
  b.constant = dummy;
  claim.value = b.aggregate;
  claim.constant = b.constant;
  b.pieces = claim.pieces;
  b.endpoints = claim.endpoints;
  front.compiled = &claim;
  front.tensors = b.terms;
  front.projected = claim.checked;
  for (unsigned i = 0; i < claim.count; ++i)
    front.projected[i].piece = claim.pieces[i];
  front.splits = static_cast<F128*>(b.arithmetic);
  front.expected_jobs = b.arithmetic_count;
  front.split_capacity = b.arithmetic_capacity;
  front.step = bjc_bitz::Step::Splits;
  b.sequence += 2;
  return BatchStatus::Ok;
}

BJC_BATCH BatchStatus batch_check_binding(const BatchCursor& b, const bjc_bitz::Arithmetic& front,
                                         const bjc_bitz::Compiled& claim,
                                         const BatchReceipt (&bound)[2], F128 disclosed) {
  if (b.stage != BatchStage::Leaves) return BatchStatus::Order;
  if (b.front != &front || front.step != bjc_bitz::Step::Splits || !batch_live(b))
    return BatchStatus::Stale;
  if (front.completed != b.arithmetic_count || front.splits != b.arithmetic ||
      front.split_capacity != b.arithmetic_capacity ||
      front.compiled != &claim || front.tensors != b.terms || front.packet) return BatchStatus::Order;
  const unsigned wire = b.arithmetic_count > 1 ? b.arithmetic_count : 0;
  if (!batch_receipt(b,bound[0],0,BatchSite::Split,b.arithmetic,wire) ||
      !batch_receipt(b,bound[1],1,BatchSite::Normalize,&claim,claim.count))
    return BatchStatus::Receipt;
  F128 value{};
  if (claim.pieces != b.pieces || claim.endpoints != b.endpoints ||
      !batch_pieces(b,claim) || !batch_equations(b,disclosed,value) ||
      !batch_equal(claim.value,value) || !batch_equal(b.aggregate,value))
    return BatchStatus::Leaf;
  return BatchStatus::Ok;
}

BJC_BATCH BatchStatus batch_bind_arithmetic(BatchCursor& b, bjc_bitz::Arithmetic& front, const ForestLease* leases,
                                           const bjc_bitz::Compiled& claim,
                                           const BatchReceipt (&bound)[2],
                                           F128* scratch, unsigned* fault) {
  if (blockDim.y != 1 || blockDim.z != 1) return BatchStatus::Geometry;
  if (!blockIdx.x) {
    const auto disclosed = batch_terminal<true>(b,front);
    if (!batch_lane()) b.producer_status = batch_check_binding(b,front,claim,bound,disclosed);
  }
  F128 constant{};
  const auto status = batch_leaf_terms(b,leases,nullptr,scratch,fault,constant);
  if (status != BatchStatus::Ok || forest_rank()) return status;
  if (!batch_equal(constant,b.constant) || !batch_equal(constant,claim.constant))
    return BatchStatus::Leaf;
  if (!batch_live(b)) return BatchStatus::Stale;
  if (const auto reason = front.normalize(claim); reason != bjc_bitz::Status::Ok)
    return BatchStatus(unsigned(reason));
  b.sequence += 2;
  b.stage = BatchStage::Complete;
  front.step = bjc_bitz::Step::Complete;
  return BatchStatus::Ok;
}
