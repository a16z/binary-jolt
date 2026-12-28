#pragma once
#include "certificate.cuh"

#define BJC_CHECK_INLINE __device__ __forceinline__

namespace bjc_certificate {
constexpr unsigned FACTORS = 2 * (COEFFICIENTS - 3) + 4;
constexpr unsigned MAX_CACHED_READS = 9;
enum class ScheduledOp : uint32_t { Round, Outputs };

struct ScheduledCertificate {
  CertificateArgs projection, expression;
  const F128* source;
  F128* target;
  F128* cache_aux;
  const F128* challenge;
  const F128* coefficient;
  F128* out;
  void* scratch;
  uint64_t scratch_partials;
  uint32_t blocks, degree, first, count;
};
static_assert(sizeof(ScheduledCertificate) == 256, "ScheduledCertificate layout");

BJC_CHECK_INLINE F128 fold_f128(F128 lo, F128 hi, F128 ch, uint64_t zero) {
  return f128_add(lo, f128_mul(f128_add(lo, hi), ch, zero));
}

BJC_CHECK_INLINE uint64_t weight_plan_offset(const CertificateArgs& proj) {
  const uint64_t* plan = words(proj.p[1]);
  uint64_t offset = 6;
  for (uint64_t j = 0; j < plan[1]; ++j) offset = plan[offset + 4];
  return offset;
}

BJC_CHECK_INLINE F128 eval_weight_masked(const uint64_t* plan, const F128* values,
                                         uint64_t weight_off, unsigned reads, uint64_t record) {
  if (record >= plan[0]) return {};
  return f128_add(values[reads],
                  bjc_record_weights::weight_sum(plan + weight_off, values, record, plan[2]));
}

BJC_CHECK_INLINE void projected_pair(const ScheduledCertificate& a, uint64_t pair,
    F128 (&lo)[FACTORS], F128 (&hi)[FACTORS]) {
  project_to(a.projection, 2 * pair, 1, lo, true);
  project_to(a.projection, 2 * pair + 1, 1, hi, true);
}

// Round 0: projects pair `(2*pair, 2*pair+1)` once, accumulates its round-0
// contribution, and caches the `reads` projected indicator columns into `target`
// (`bank0`) and `cache_aux` (`bank1`) when `reads <= MAX_CACHED_READS` so round 1
// skips re-running `project_reads`.
BJC_CHECK_INLINE void scheduled_round0_pair(const ScheduledCertificate& a, uint64_t pair,
                                            F128 (&sum)[COEFFICIENTS]) {
  F128 lo[FACTORS], hi[FACTORS];
  projected_pair(a, pair, lo, hi);
  accumulate_pair(a.expression, [&](uint64_t column, F128 (&line)[2]) {
    line[0] = lo[column];
    line[1] = f128_add(lo[column], hi[column]);
  }, sum);
  if (a.target != nullptr && a.cache_aux != nullptr) {
    const uint64_t half = a.expression.n[0] / 2;
    const unsigned reads = a.expression.columns - 3;
    for (unsigned r = 0; r < reads; ++r) {
      a.target[uint64_t(r) * half + pair] = lo[r + 1];
    }
    for (unsigned r = 0; r < reads; ++r) {
      if (r < 3) {
        a.target[uint64_t(reads + r) * half + pair] = hi[r + 1];
      } else {
        a.cache_aux[uint64_t(r - 3) * half + pair] = hi[r + 1];
      }
    }
  }
}

// Round 1 with cached reads: reads this thread's own disjoint pair indices
// `(2*pair1, 2*pair1+1)` from `target`/`cache_aux`, folds all columns in-place
// into `target` (`bank0`), then evaluates round 1 directly from L1.
BJC_CHECK_INLINE void scheduled_round1_cached_pair(const ScheduledCertificate& a, uint64_t pair1,
                                                   uint64_t weight_off, F128 ch, uint64_t zero,
                                                   F128 (&sum)[COEFFICIENTS]) {
  const uint64_t half = a.expression.n[0];
  const unsigned reads = a.expression.columns - 3;
  const uint64_t p0 = 2 * pair1;
  const uint64_t p1 = p0 + 1;
  F128 f0[MAX_CACHED_READS], f1[MAX_CACHED_READS];
  for (unsigned r = 0; r < reads; ++r) {
    const F128 e0 = a.target[uint64_t(r) * half + p0];
    const F128 e1 = a.target[uint64_t(r) * half + p1];
    const F128 o0 = r < 3 ? a.target[uint64_t(reads + r) * half + p0]
                          : a.cache_aux[uint64_t(r - 3) * half + p0];
    const F128 o1 = r < 3 ? a.target[uint64_t(reads + r) * half + p1]
                          : a.cache_aux[uint64_t(r - 3) * half + p1];
    f0[r] = fold_f128(e0, o0, ch, zero);
    f1[r] = fold_f128(e1, o1, ch, zero);
  }
  const uint64_t* plan = words(a.projection.p[1]);
  const F128* values = fields(a.projection.p[2]);
  const uint64_t r0 = 2 * p0, r1 = 2 * p1;
  a.target[p0] = fold_f128(equality(values, plan + 3, r0),
                           equality(values, plan + 3, r0 + 1), ch, zero);
  a.target[p1] = fold_f128(equality(values, plan + 3, r1),
                           equality(values, plan + 3, r1 + 1), ch, zero);
  for (unsigned r = 0; r < reads; ++r) {
    a.target[uint64_t(r + 1) * half + p0] = f0[r];
    a.target[uint64_t(r + 1) * half + p1] = f1[r];
  }
  a.target[uint64_t(reads + 1) * half + p0] =
      fold_f128({uint64_t(r0 < plan[0]), 0}, {uint64_t(r0 + 1 < plan[0]), 0}, ch, zero);
  a.target[uint64_t(reads + 1) * half + p1] =
      fold_f128({uint64_t(r1 < plan[0]), 0}, {uint64_t(r1 + 1 < plan[0]), 0}, ch, zero);
  a.target[uint64_t(reads + 2) * half + p0] =
      fold_f128(eval_weight_masked(plan, values, weight_off, reads, r0),
                eval_weight_masked(plan, values, weight_off, reads, r0 + 1), ch, zero);
  a.target[uint64_t(reads + 2) * half + p1] =
      fold_f128(eval_weight_masked(plan, values, weight_off, reads, r1),
                eval_weight_masked(plan, values, weight_off, reads, r1 + 1), ch, zero);
  accumulate(a.expression, pair1, sum);
}

// Rounds >= 2 (and uncached round 1 when rounds == 2 or reads > MAX_CACHED_READS):
// folds two pairs `(4*pair..4*pair+3)` into `target` and accumulates the round sum.
BJC_CHECK_INLINE void scheduled_round_bank_pair(const ScheduledCertificate& a, uint64_t pair,
                                                F128 ch, uint64_t zero, F128 (&sum)[COEFFICIENTS]) {
  const uint64_t dst_rows = a.expression.n[0];
  const uint64_t src_rows = dst_rows * 2;
  if (a.source == nullptr) {
    F128 lo[FACTORS], hi[FACTORS];
    projected_pair(a, 2 * pair, lo, hi);
    for (unsigned col = 0; col < a.expression.columns; ++col) {
      a.target[uint64_t(col) * dst_rows + 2 * pair] = fold_f128(lo[col], hi[col], ch, zero);
    }
    projected_pair(a, 2 * pair + 1, lo, hi);
    for (unsigned col = 0; col < a.expression.columns; ++col) {
      a.target[uint64_t(col) * dst_rows + 2 * pair + 1] = fold_f128(lo[col], hi[col], ch, zero);
    }
  } else {
    for (unsigned col = 0; col < a.expression.columns; ++col) {
      const F128* s = a.source + uint64_t(col) * src_rows + 4 * pair;
      F128* d = a.target + uint64_t(col) * dst_rows + 2 * pair;
      d[0] = fold_f128(s[0], s[1], ch, zero);
      d[1] = fold_f128(s[2], s[3], ch, zero);
    }
  }
  accumulate(a.expression, pair, sum);
}

BJC_CHECK_INLINE void scheduled_outputs(const ScheduledCertificate& a, uint64_t zero) {
  const uint64_t rows = a.expression.n[0];
  F128 lo[FACTORS], hi[FACTORS];
  if (a.source == nullptr) {
    if (rows == 1)
      project_to(a.projection, 0, 1, lo, true);
    else
      projected_pair(a, 0, lo, hi);
  }
  const F128 ch = rows == 1 ? F128{} : *a.challenge;
  for (unsigned i = 0; i < a.count; ++i) {
    const unsigned column = a.first + i + 1;
    if (rows == 1)
      a.out[i] = lo[column];
    else {
      const F128 left = a.source == nullptr ? lo[column] : a.source[2 * column];
      const F128 right = a.source == nullptr ? hi[column] : a.source[2 * column + 1];
      a.out[i] = fold_f128(left, right, ch, zero);
    }
  }
}

BJC_CHECK_INLINE void scheduled_reply(const ScheduledCertificate& a, unsigned k, F128 sum,
                                      uint64_t zero) {
  // The interpreter takes c0, c2 through cd, then the omitted linear term.
  const unsigned slot = k == 0 ? 0 : (k == 1 ? a.degree : k - 1);
  a.out[slot] = f128_mul(*a.coefficient, sum, zero);
}
}
#undef BJC_CHECK_INLINE
