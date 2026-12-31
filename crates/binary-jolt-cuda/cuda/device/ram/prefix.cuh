#pragma once

#define BJC_RAM_PREFIX_INLINE __host__ __device__ __forceinline__

struct AllPortWindows {
  template <typename Field>
  BJC_RAM_PREFIX_INLINE Field operator()(Field range) const { return range; }
};

struct NoPrefixWindows {
  static constexpr bool builds_windows = false;
  template <typename Field>
  BJC_RAM_PREFIX_INLINE bool prepare(const Field*, uint64_t, uint64_t, unsigned) const {
    return false;
  }
  template <typename Field>
  BJC_RAM_PREFIX_INLINE unsigned apply(Field&, uint64_t, uint64_t, unsigned, uint64_t) const {
    return 0;
  }
};

// Single owner of compact RAM prefix packet evaluation shared by RAM and Xbigint kernels.
// Each lane has a contiguous list of aligned windows. Its low table already
// includes the tensor and gather coefficients and the word-bit contraction.
template <typename Field, typename MulFn, typename AddFn, typename RejectFn,
          typename Windows = NoPrefixWindows, typename Select = AllPortWindows>
BJC_RAM_PREFIX_INLINE Field port_weight_core(const MulFn& mul, const AddFn& add_fn,
                                             const RejectFn& reject, const Field* prefix,
                                             unsigned slot, unsigned port, unsigned lane,
                                             unsigned record, bool output, uint64_t fields,
                                             unsigned record_bits, Windows windows = {},
                                             Select select = {}) {
  Field sum{0, 0};
  if (!prefix || slot >= fields) {
    reject();
    return sum;
  }
  const Field family = prefix[slot];
  const unsigned lanes = static_cast<unsigned>(family.hi & 0xffffu);
  const unsigned ports = static_cast<unsigned>((family.hi >> 16) & 0xffffu);
  if (port >= ports || ports > 3 || lane >= lanes || !lanes || (lanes & (lanes - 1)) ||
      (family.hi >> 32) != record_bits || family.lo >= fields ||
      uint64_t(ports) * lanes > fields - family.lo) {
    reject();
    return sum;
  }
  const unsigned index = port * lanes + lane;
  const Field bucket = prefix[family.lo + index];
  const Field range = select(bucket);
  if (range.lo < bucket.lo || range.lo > range.hi || range.hi > bucket.hi || bucket.hi > fields) {
    reject();
    return sum;
  }
#if defined(__CUDA_ARCH__)
  if constexpr (Windows::builds_windows) {
    // One block owns this range. Reject an alias before it writes any window slots.
    bool overlap = false;
    for (unsigned i = threadIdx.x; i < index; i += blockDim.x) {
      const Field prior = prefix[family.lo + i];
      overlap |= prior.lo < prior.hi && range.lo < range.hi && prior.lo < range.hi &&
                 range.lo < prior.hi;
    }
    if (__syncthreads_or(overlap)) {
      reject();
      return sum;
    }
  }
#endif
  for (uint64_t at = range.lo; at < range.hi;) {
    const Field term = prefix[at++];
    const unsigned low = static_cast<unsigned>(term.hi & 255u);
    const unsigned high = static_cast<unsigned>((term.hi >> 8) & 255u);
    const unsigned span = low + high;
    if (span > record_bits || span > 31 || (term.hi >> 16) > 1 ||
        term.lo >= (uint64_t(1) << record_bits) ||
        (span != 0 && (term.lo & ((uint64_t(1) << span) - 1)) != 0) ||
        (uint64_t(1) << low) + high > range.hi - at) {
      reject();
      return sum;
    }
    const uint64_t rows = uint64_t(1) << low;
    const uint64_t local = uint64_t(record) - term.lo;
    if (windows.prepare(prefix, family.lo, at + rows, high)) {
      at += rows + high;
      continue;
    }
    if ((local >> span) == 0 && (!output || (term.hi >> 16) != 0)) {
      Field weight = prefix[at + (local & (rows - 1))];
      unsigned bit = windows.apply(weight, family.lo, at + rows, high, local >> low);
      for (; bit < high; ++bit) {
        const uint64_t digit = (local >> (low + bit)) & 1ull;
        weight = mul(weight, add_fn(prefix[at + rows + bit], Field{1ull ^ digit, 0}));
      }
      sum = add_fn(sum, weight);
    }
    at += rows + high;
  }
  return sum;
}

#undef BJC_RAM_PREFIX_INLINE
