#pragma once

#define BJC_RAM_PREFIX_INLINE __host__ __device__ __forceinline__

// Single owner of compact RAM prefix packet evaluation shared by RAM and Xbigint kernels.
// Each lane has a contiguous list of aligned windows. Its low table already
// includes the tensor and gather coefficients and the word-bit contraction.
template <typename Field, typename MulFn, typename AddFn, typename RejectFn>
BJC_RAM_PREFIX_INLINE Field port_weight_core(const MulFn& mul, const AddFn& add_fn,
                                             const RejectFn& reject, const Field* prefix,
                                             unsigned slot, unsigned port, unsigned lane,
                                             unsigned record, bool output, uint64_t fields,
                                             unsigned record_bits) {
  Field sum{0, 0};
  if (!prefix || slot >= fields) {
    reject();
    return sum;
  }
  const Field family = prefix[slot];
  const unsigned lanes = static_cast<unsigned>(family.hi & 0xffffu);
  const unsigned ports = static_cast<unsigned>((family.hi >> 16) & 0xffffu);
  if (record_bits > 32 || port >= ports || ports > 3 || lane >= lanes || !lanes ||
      (lanes & (lanes - 1)) || (family.hi >> 32) != record_bits || family.lo >= fields ||
      uint64_t(ports) * lanes > fields - family.lo) {
    reject();
    return sum;
  }
  const Field range = prefix[family.lo + uint64_t(port) * lanes + lane];
  if (range.lo > range.hi || range.hi > fields) {
    reject();
    return sum;
  }
  if (range.lo == range.hi) return sum;
  // Each header stores its payload offset and the maximum inclusive end
  // of this and all preceding windows. The first payload follows the last header.
  const uint64_t data = prefix[range.lo].hi >> 17;
  if (data <= range.lo || data >= range.hi) {
    reject();
    return sum;
  }
  uint64_t lo = range.lo, hi = data;
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo) / 2;
    if (uint32_t(prefix[mid].lo) <= record) lo = mid + 1;
    else hi = mid;
  }
  while (lo > range.lo) {
    const Field term = prefix[--lo];
    if ((term.lo >> 32) < record) break;
    const unsigned start = uint32_t(term.lo);
    const unsigned low = static_cast<unsigned>(term.hi & 255u);
    const unsigned high = static_cast<unsigned>((term.hi >> 8) & 255u);
    const unsigned span = low + high;
    const uint64_t at = term.hi >> 17;
    if (span > record_bits || span > 31 || start >= (uint64_t(1) << record_bits) ||
        (start & ((uint64_t(1) << span) - 1)) != 0 || at < data || at >= range.hi ||
        (uint64_t(1) << low) + high > range.hi - at) {
      reject();
      return sum;
    }
    const uint64_t rows = uint64_t(1) << low;
    const uint64_t local = uint64_t(record) - start;
    if ((local >> span) == 0 && (!output || (term.hi & (1u << 16)))) {
      Field weight = prefix[at + (local & (rows - 1))];
      for (unsigned bit = 0; bit < high; ++bit) {
        const uint64_t digit = (local >> (low + bit)) & 1ull;
        weight = mul(weight, add_fn(prefix[at + rows + bit], Field{1ull ^ digit, 0}));
      }
      sum = add_fn(sum, weight);
    }
  }
  return sum;
}

#ifdef BJG_HAS_HISTORY_STREAMS
struct PrefixAdd {
  __device__ __forceinline__ F128 operator()(F128 a, F128 b) const { return add(a, b); }
};
struct PrefixReject {
  const HistoryStreams& streams;
  __device__ __forceinline__ void operator()() const { streams.reject(); }
};
__device__ __forceinline__ F128 port_weight(const F128Mul& mul, const F128* prefix,
                                            unsigned slot, unsigned port, unsigned lane,
                                            unsigned record, bool output, uint64_t fields,
                                            unsigned record_bits, const HistoryStreams& streams) {
  return port_weight_core(mul, PrefixAdd{}, PrefixReject{streams}, prefix, slot, port, lane, record,
                          output, fields, record_bits);
}
#endif

#undef BJC_RAM_PREFIX_INLINE
