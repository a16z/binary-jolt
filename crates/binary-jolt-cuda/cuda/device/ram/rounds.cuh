struct PortProject {
  PortHistory history;
  const uint32_t *rules, *occurrences, *writers;
  const F128 *reads, *deltas, *q;
  F128* address;
};

struct PortRound {
  PortHistory history;
  const uint32_t* rules;
  F128* shares;
  const F128 *challenge, *coefficient, *point, *scratch, *params, *values;
  F128* out;
  const F128* suffix;
  F128* dense;
  uint64_t dense_cap;
  uint64_t low_offset, high_offset;
  uint32_t low_bits, high_bits;
  uint32_t round, log_t, families, value;
};

static_assert(sizeof(PortProject) == 88);
static_assert(sizeof(PortRound) == 168);

constexpr uint32_t kPortDenseStart = 6;
constexpr uint64_t kPortDenseHdr = 32;

__device__ __host__ inline bool port_use_dense(const PortRound& a) {
  if (a.value || !a.dense || a.log_t <= kPortDenseStart || !a.history.count) return false;
  const uint64_t m = 1ull << (a.log_t - kPortDenseStart);
  return a.dense_cap >= kPortDenseHdr + 3ull * m;
}

// One group per occupied cycle. All reads observe the pre-cycle value.
__device__ void project_groups(const PortProject& a, const RamPointArgs& point, const F128Mul& mul) {
  if (a.history.failed()) {
    for (uint64_t i=global_thread();i<=5*a.history.count;i+=grid_stride()) a.history.groups[i]={};
    return;
  }
  for (uint64_t i = global_thread(); i < a.history.count; i += grid_stride()) {
    const auto* d = a.history.directory + 4 * i;
    F128 read{}, write{};
    for (unsigned j = d[1]; j < d[5]; ++j) {
      const unsigned address = a.occurrences[2ull * j + 1];
      read = add(read, mul(a.reads[j], point_weight(mul, point.table, point.lo_bits, point.bits, address)));
    }
    for (unsigned j = d[2]; j < d[6]; ++j) {
      const unsigned address = a.occurrences[2ull * a.writers[j] + 1];
      write = add(write, mul(a.deltas[j], point_weight(mul, point.table, point.lo_bits, point.bits, address)));
    }
    a.history.read_arr()[i] = read;
    a.history.write_arr()[i] = write;
    if (!i) {
      F128 protect{};
      if (a.q) {
        protect = *point.pw;
        for (unsigned k = 0; k < point.bits; ++k)
          protect = mul(protect, add(F128{1, 0}, add(*point.draws[k], a.q[k])));
      }
      a.history.protect_slot() = protect;
    }
  }
}

__global__ void port_project(PortProject a, RamPointArgs point, F128Mul mul) {
  project_groups(a, point, mul);
}

// A single nonzero row contributes v (1+X) or v X. The other factor
// has endpoints low and high. No dense port column is needed after binding.
__device__ void port_product(const F128Mul& mul, F128 (&sums)[3], bool upper,
                             F128 v, F128 low, F128 high) {
  const F128 lo = mul(v, low), hi = mul(v, high);
  if (!upper) sums[0] = add(sums[0], lo);
  sums[1] = add(sums[1], upper ? lo : hi);
  sums[2] = add(sums[2], add(lo, hi));
}

__device__ void port_terms(const PortRound& a, const F128Mul& mul, F128 (&sums)[3]) {
  __shared__ F128 local_shares[32];
  const bool terminal = a.round == a.log_t;
  const bool smem_shares = terminal && a.families <= 16u;
  if (smem_shares) {
    if (threadIdx.x < 2u * a.families) local_shares[threadIdx.x] = F128{0, 0};
    __syncthreads();
  }
  const F128 prev_ch = a.round ? *a.challenge : F128{0, 0};
  const F128 prev_ch_lo = add(prev_ch, F128{1, 0});
  const auto* state = a.scratch + kState;
  const F128 tau = terminal ? F128{0, 0} : a.point[a.round];
  const F128 one_tau = add(F128{1, 0}, tau);
  const F128 alpha = (a.value && !terminal) ? state[kAlpha] : F128{0, 0};
  const F128 alpha_tau = (a.value && !terminal) ? mul(alpha, tau) : F128{0, 0};
  const F128 alpha_one_tau =
      (a.value && !terminal) ? add(tau, mul(alpha, one_tau)) : F128{0, 0};
  const F128 param0 = (a.value && !terminal) ? a.params[0] : F128{0, 0};
  const F128 param1 = (a.value && !terminal) ? a.params[1] : F128{0, 0};
  const F128 protect_scalar =
      (!a.value && !terminal) ? mul(a.history.protect_slot(), state[kScalar]) : F128{0, 0};
  const bool has_protect = (protect_scalar.lo | protect_scalar.hi) != 0;
  const uint64_t low_mask = (1ull << a.low_bits) - 1;
  const uint64_t high_lt_off = 1ull << a.high_bits;
  const uint64_t low_lt_off = 1ull << a.low_bits;
  const F128* read_arr = a.history.read_arr();
  const F128* write_arr = a.history.write_arr();
  F128* prefix_arr = a.history.prefix_arr();
  const F128* val0_arr = a.history.val0_arr();
  const F128* val1_arr = a.history.val1_arr();
  F128* share_dst = smem_shares ? local_shares : a.shares;
  for (uint64_t i = global_thread(); i < a.history.count; i += grid_stride()) {
    const auto* d = a.history.directory + 4 * i;
    if (a.value && d[2] == d[6]) continue;
    const uint64_t cycle = d[0];
    F128 prefix{1, 0};
    if (a.round) {
      const auto previous = (cycle >> (a.round - 1)) & 1;
      prefix = mul(prefix_arr[i], previous ? prev_ch : prev_ch_lo);
    }
    prefix_arr[i] = prefix;
    if (terminal) {
      const unsigned slot = a.rules[8ull * d[3] + 1];
      if (slot >= a.families) __trap();
      if (!a.value) {
        const F128 g0 = read_arr[i];
        if (g0.lo | g0.hi) port_add(share_dst + slot, mul(g0, prefix));
      }
      const F128 g1 = write_arr[i];
      if (g1.lo | g1.hi) port_add(share_dst + a.families + slot, mul(g1, prefix));
      continue;
    }
    const bool upper = (cycle >> a.round) & 1;
    if (a.value) {
      const F128 g1 = write_arr[i];
      if (!(g1.lo | g1.hi)) continue;
      const F128 w = mul(g1, prefix);
      const uint64_t key = cycle >> (a.round + 1);
      const uint64_t lo = a.low_offset + (key & low_mask);
      const uint64_t hi = a.high_offset + (key >> a.low_bits);
      const F128 e_hi = a.suffix[hi];
      const F128 eq = mul(e_hi, a.suffix[lo]);
      const F128 lt = add(a.suffix[hi + high_lt_off], mul(e_hi, a.suffix[lo + low_lt_off]));
      const F128 scale = mul(param0, eq);
      const F128 constant = add(param1, mul(param0, lt));
      const F128 low = add(constant, mul(scale, alpha_one_tau));
      const F128 high = add(constant, mul(scale, alpha_tau));
      port_product(mul, sums, upper, w, low, high);
    } else {
      const F128 g0 = read_arr[i];
      if (g0.lo | g0.hi) {
        F128 z0, z1;
        if (a.round) {
          const auto* z = a.values + 2 * (cycle >> (a.round + 1));
          z0 = z[0];
          z1 = z[1];
        } else {
          z0 = val0_arr[i];
          z1 = val1_arr[i];
        }
        port_product(mul, sums, upper, mul(g0, prefix), z0, z1);
      }
      if (has_protect) {
        const F128 g1 = write_arr[i];
        if (g1.lo | g1.hi) {
          const F128 w = mul(g1, prefix);
          const uint64_t key = cycle >> (a.round + 1);
          const uint64_t lo = a.low_offset + (key & low_mask);
          const uint64_t hi = a.high_offset + (key >> a.low_bits);
          const F128 eq = mul(a.suffix[hi], a.suffix[lo]);
          const F128 scale = mul(mul(w, protect_scalar), eq);
          port_product(mul, sums, upper, scale, one_tau, tau);
        }
      }
    }
  }
  if (smem_shares) {
    __syncthreads();
    if (threadIdx.x < 2u * a.families) {
      const F128 v = local_shares[threadIdx.x];
      if (v.lo | v.hi) port_add(a.shares + threadIdx.x, v);
    }
  }
}

__global__ void port_round(PortRound a, F128Mul mul) {
  if (a.history.failed()) return;
  F128 sums[3] = {};
  port_terms(a, mul, sums);
  if (a.round == a.log_t) return;
  block_reduce<3>(sums);
  if (threadIdx.x == 0) {
    const F128 c = *a.coefficient;
    port_add(a.out, mul(c, sums[0]));
    port_add(a.out + 1, mul(c, sums[2]));
    port_add(a.out + (a.value ? 4 : 3), mul(c, sums[1]));
  }
}

__global__ void port_dense_scatter(PortRound a, F128Mul mul) {
  if (a.history.failed()) return;
  const uint64_t m = 1ull << (a.log_t - kPortDenseStart);
  F128* R0 = a.dense + kPortDenseHdr;
  F128* W0 = R0 + m;
  const F128 prev_ch = *a.challenge;
  const F128 prev_ch_lo = add(prev_ch, F128{1, 0});
  const F128 protect = a.history.protect_slot();
  const bool has_protect = (protect.lo | protect.hi) != 0;
  const F128* read_arr = a.history.read_arr();
  const F128* write_arr = a.history.write_arr();
  F128* prefix_arr = a.history.prefix_arr();
  for (uint64_t i = global_thread(); i < a.history.count; i += grid_stride()) {
    const uint64_t cycle = a.history.directory[4 * i];
    const uint64_t prev_bit = (cycle >> (kPortDenseStart - 1)) & 1ull;
    const F128 prefix = mul(prefix_arr[i], prev_bit ? prev_ch : prev_ch_lo);
    prefix_arr[i] = prefix;
    const uint64_t u = cycle >> kPortDenseStart;
    const F128 g0 = read_arr[i];
    if (g0.lo | g0.hi) port_add(R0 + u, mul(g0, prefix));
    if (has_protect) {
      const F128 g1 = write_arr[i];
      if (g1.lo | g1.hi) port_add(W0 + u, mul(g1, prefix));
    }
  }
}

__global__ void port_dense_round(PortRound a, F128Mul mul) {
  if (a.history.failed()) return;
  const uint32_t step = a.round - kPortDenseStart;
  const uint64_t m = 1ull << (a.log_t - kPortDenseStart);
  const uint64_t pairs = 1ull << (a.log_t - a.round - 1);
  if (step > 0 && blockIdx.x == 0 && threadIdx.x == 0) a.dense[step - 1] = *a.challenge;
  F128* R0 = a.dense + kPortDenseHdr;
  F128* W0 = R0 + m;
  F128* R1 = W0 + m;
  F128* W1 = R1 + (m >> 1);
  const F128* R_src = (step & 1u) ? R0 : R1;
  const F128* W_src = (step & 1u) ? W0 : W1;
  F128* R_dst = (step & 1u) ? R1 : R0;
  F128* W_dst = (step & 1u) ? W1 : W0;
  const F128 r_prev = step ? *a.challenge : F128{0, 0};
  const F128 tau = a.point[a.round];
  const F128 one_tau = add(F128{1, 0}, tau);
  const F128 protect_scalar = mul(a.history.protect_slot(), a.scratch[kState + kScalar]);
  const bool has_protect = (protect_scalar.lo | protect_scalar.hi) != 0;
  const uint64_t low_mask = (1ull << a.low_bits) - 1;
  F128 sums[3] = {};
  auto accum_pair = [&](uint64_t key, F128 r_lo, F128 r_hi, F128 w_lo, F128 w_hi) {
    if (r_lo.lo | r_lo.hi | r_hi.lo | r_hi.hi) {
      const F128 z0 = a.values[2 * key], z1 = a.values[2 * key + 1];
      if (r_lo.lo | r_lo.hi) {
        const F128 lo = mul(r_lo, z0), hi = mul(r_lo, z1);
        sums[0] = add(sums[0], lo);
        sums[1] = add(sums[1], hi);
        sums[2] = add(sums[2], add(lo, hi));
      }
      if (r_hi.lo | r_hi.hi) {
        const F128 lo = mul(r_hi, z0), hi = mul(r_hi, z1);
        sums[1] = add(sums[1], lo);
        sums[2] = add(sums[2], add(lo, hi));
      }
    }
    if (has_protect && (w_lo.lo | w_lo.hi | w_hi.lo | w_hi.hi)) {
      const uint64_t lo_i = a.low_offset + (key & low_mask);
      const uint64_t hi_i = a.high_offset + (key >> a.low_bits);
      const F128 pe = mul(protect_scalar, mul(a.suffix[hi_i], a.suffix[lo_i]));
      if (w_lo.lo | w_lo.hi) {
        const F128 s_lo = mul(w_lo, pe);
        const F128 lo = mul(s_lo, one_tau);
        sums[0] = add(sums[0], lo);
        sums[1] = add(sums[1], add(s_lo, lo));
        sums[2] = add(sums[2], s_lo);
      }
      if (w_hi.lo | w_hi.hi) {
        const F128 s_hi = mul(w_hi, pe);
        const F128 lo = mul(s_hi, one_tau);
        sums[1] = add(sums[1], lo);
        sums[2] = add(sums[2], s_hi);
      }
    }
  };
  if (step == 0) {
    for (uint64_t key = global_thread(); key < pairs; key += grid_stride()) {
      accum_pair(key, R0[2 * key], R0[2 * key + 1],
                 has_protect ? W0[2 * key] : F128{0, 0},
                 has_protect ? W0[2 * key + 1] : F128{0, 0});
    }
  } else if (pairs >= 32 && (pairs & 31) == 0) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warp_id = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t total_warps = (uint64_t(gridDim.x) * blockDim.x) >> 5;
    const uint64_t pair_offset = ((lane & 1) ? 16u : 0u) + (lane >> 1);
    for (uint64_t pair_base = warp_id * 32; pair_base < pairs; pair_base += total_warps * 32) {
      const uint64_t elem_base = 4 * pair_base;
      const uint64_t out_base = 2 * pair_base;
      const F128 rb0 = bind_half_32(mul, R_src, elem_base, r_prev, lane);
      const F128 rb1 = bind_half_32(mul, R_src, elem_base + 64, r_prev, lane);
      R_dst[out_base + lane] = rb0;
      R_dst[out_base + 32 + lane] = rb1;
      F128 r_lo, r_hi;
      pair_32(rb0, rb1, lane, r_lo, r_hi);
      F128 w_lo{}, w_hi{};
      if (has_protect) {
        const F128 wb0 = bind_half_32(mul, W_src, elem_base, r_prev, lane);
        const F128 wb1 = bind_half_32(mul, W_src, elem_base + 64, r_prev, lane);
        W_dst[out_base + lane] = wb0;
        W_dst[out_base + 32 + lane] = wb1;
        pair_32(wb0, wb1, lane, w_lo, w_hi);
      }
      accum_pair(pair_base + pair_offset, r_lo, r_hi, w_lo, w_hi);
    }
  } else {
    for (uint64_t key = global_thread(); key < pairs; key += grid_stride()) {
      const F128 r_lo = bind(mul, R_src[4 * key], R_src[4 * key + 1], r_prev);
      const F128 r_hi = bind(mul, R_src[4 * key + 2], R_src[4 * key + 3], r_prev);
      R_dst[2 * key] = r_lo;
      R_dst[2 * key + 1] = r_hi;
      F128 w_lo{}, w_hi{};
      if (has_protect) {
        w_lo = bind(mul, W_src[4 * key], W_src[4 * key + 1], r_prev);
        w_hi = bind(mul, W_src[4 * key + 2], W_src[4 * key + 3], r_prev);
        W_dst[2 * key] = w_lo;
        W_dst[2 * key + 1] = w_hi;
      }
      accum_pair(key, r_lo, r_hi, w_lo, w_hi);
    }
  }
  block_reduce<3>(sums);
  if (threadIdx.x == 0) {
    const F128 c = *a.coefficient;
    port_add(a.out, mul(c, sums[0]));
    port_add(a.out + 1, mul(c, sums[2]));
    port_add(a.out + 3, mul(c, sums[1]));
  }
}

__global__ void port_dense_terminal_eq(PortRound a, F128Mul mul) {
  if (a.history.failed()) return;
  const uint32_t rem = a.log_t - kPortDenseStart;
  const uint32_t lo_bits = rem / 2;
  const uint32_t hi_bits = rem - lo_bits;
  const bool is_hi = blockIdx.x != 0;
  const uint32_t start = is_hi ? lo_bits : 0u;
  const uint32_t bits = is_hi ? hi_bits : lo_bits;
  F128* eq = a.dense + kPortDenseHdr + (is_hi ? (1ull << lo_bits) : 0ull);
  if (!threadIdx.x) eq[0] = F128{1, 0};
  __syncthreads();
  for (uint32_t bit = 0; bit < bits; ++bit) {
    const uint32_t width = 1u << bit;
    const F128 r = (start + bit + 1u == rem) ? *a.challenge : a.dense[start + bit];
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
      const F128 parent = eq[i], hi = mul(parent, r);
      eq[i] = add(parent, hi);
      eq[width + i] = hi;
    }
    __syncthreads();
  }
}

__global__ void port_dense_terminal(PortRound a, F128Mul mul) {
  if (a.history.failed()) return;
  __shared__ F128 local_shares[32];
  const bool smem_shares = a.families <= 16u;
  if (smem_shares) {
    if (threadIdx.x < 2u * a.families) local_shares[threadIdx.x] = F128{0, 0};
    __syncthreads();
  }
  const uint32_t rem = a.log_t - kPortDenseStart;
  const uint32_t lo_bits = rem / 2;
  const uint64_t lo_mask = (1ull << lo_bits) - 1;
  const F128* eq_lo = a.dense + kPortDenseHdr;
  const F128* eq_hi = eq_lo + (1ull << lo_bits);
  const F128* read_arr = a.history.read_arr();
  const F128* write_arr = a.history.write_arr();
  const F128* prefix_arr = a.history.prefix_arr();
  F128* share_dst = smem_shares ? local_shares : a.shares;
  for (uint64_t i = global_thread(); i < a.history.count; i += grid_stride()) {
    const auto* d = a.history.directory + 4 * i;
    const unsigned slot = a.rules[8ull * d[3] + 1];
    if (slot >= a.families) __trap();
    const uint64_t hi_idx = uint64_t(d[0]) >> kPortDenseStart;
    const F128 suf = mul(eq_lo[hi_idx & lo_mask], eq_hi[hi_idx >> lo_bits]);
    const F128 prefix = mul(prefix_arr[i], suf);
    const F128 g0 = read_arr[i];
    if (g0.lo | g0.hi) port_add(share_dst + slot, mul(g0, prefix));
    const F128 g1 = write_arr[i];
    if (g1.lo | g1.hi) port_add(share_dst + a.families + slot, mul(g1, prefix));
  }
  if (smem_shares) {
    __syncthreads();
    if (threadIdx.x < 2u * a.families) {
      const F128 v = local_shares[threadIdx.x];
      if (v.lo | v.hi) port_add(a.shares + threadIdx.x, v);
    }
  }
}

extern "C" int bjg_ram_ports_project(const PortProject* a, const RamPointArgs* point, void* stream) {
  port_project<<<grid_for(a->history.count), kBlockThreads, 0, cudaStream_t(stream)>>>(*a, *point, multiplier());
  return cudaGetLastError();
}

extern "C" int bjg_ram_ports_round(const PortRound* a, void* stream) {
  const auto s = cudaStream_t(stream);
  if (a->round == a->log_t) {
    const auto err = cudaMemsetAsync(a->shares, 0, 2 * a->families * sizeof(F128), s);
    if (err != cudaSuccess) return err;
  }
  if (port_use_dense(*a) && a->round >= kPortDenseStart) {
    const F128Mul mul = multiplier();
    if (a->round == a->log_t) {
      port_dense_terminal_eq<<<2, kBlockThreads, 0, s>>>(*a, mul);
      const auto err = cudaGetLastError();
      if (err != cudaSuccess) return err;
      port_dense_terminal<<<grid_for(a->history.count), kBlockThreads, 0, s>>>(*a, mul);
      return cudaGetLastError();
    }
    if (a->round == kPortDenseStart) {
      const uint64_t m = 1ull << (a->log_t - kPortDenseStart);
      const auto err = cudaMemsetAsync(a->dense + kPortDenseHdr, 0, 2 * m * sizeof(F128), s);
      if (err != cudaSuccess) return err;
      port_dense_scatter<<<grid_for(a->history.count), kBlockThreads, 0, s>>>(*a, mul);
      const auto err2 = cudaGetLastError();
      if (err2 != cudaSuccess) return err2;
    }
    const uint64_t pairs = 1ull << (a->log_t - a->round - 1);
    port_dense_round<<<grid_for(pairs), kBlockThreads, 0, s>>>(*a, mul);
    return cudaGetLastError();
  }
  port_round<<<grid_for(a->history.count), kBlockThreads, 0, s>>>(*a, multiplier());
  return cudaGetLastError();
}

struct ValueHalf {
  uint32_t offset, start, bits;
};

struct ValueSetupArgs {
  const F128 *cycle, *address;
  F128 *suffix, *register_lt, *weights;
  ValueHalf halves[kMaxPointBits + 1][2];
  uint32_t rounds, address_bits;
};
static_assert(sizeof(ValueSetupArgs) == 840);

struct ReadTerminal {
  const uint64_t* stamp;
  uint64_t invocation, cursor;
  __device__ bool ready() const {
    return stamp && stamp[0]==invocation && stamp[1]==cursor;
  }
};

// One block owns both children of every entry in its half. The barrier
// publishes each level before its entries become the next level's parents.
__device__ void expand_eq(const F128Mul& mul, const F128* point, unsigned bits, F128* eq, F128* lt) {
  if (!threadIdx.x) {
    eq[0] = {1, 0};
    if (lt) lt[0] = {};
  }
  __syncthreads();
  for (unsigned bit = 0; bit < bits; ++bit) {
    const unsigned width = 1u << bit;
    const F128 r = point[bit];
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
      const F128 parent = eq[i], hi = mul(parent, r);
      eq[i] = add(parent, hi);
      eq[width + i] = hi;
      if (lt) {
        const F128 less = lt[i], upper = mul(less, r);
        lt[i] = add(r, add(less, upper));
        lt[width + i] = upper;
      }
    }
    __syncthreads();
  }
}

__global__ void ram_value_setup(const __grid_constant__ ValueSetupArgs a, F128Mul mul,
                                const unsigned* fault, ReadTerminal read) {
  if (fault && (*fault || !read.ready())) return;
  const unsigned round = blockIdx.x >> 1;
  const bool cycle = round < a.rounds;
  const ValueHalf half = a.halves[round][blockIdx.x & 1];
  const F128* point = (cycle ? a.cycle : a.address) + half.start;
  F128* eq = (cycle ? a.suffix : a.weights) + half.offset;
  const unsigned entries = 1u << half.bits;
  F128* lt = cycle ? eq + entries : nullptr;
  expand_eq(mul, point, half.bits, eq, lt);
  if (cycle) {
    for (unsigned i = threadIdx.x; i < entries; i += blockDim.x) {
      a.register_lt[half.offset + 2 * i] = lt[i];
      a.register_lt[half.offset + 2 * i + 1] = eq[i];
    }
  }
}

static int launch_value_setup(const ValueSetupArgs* a, void* stream, const unsigned* fault, ReadTerminal read) {
  if (!a || !a->cycle || !a->address || !a->suffix || !a->register_lt || !a->weights ||
      !a->rounds || a->rounds > kMaxPointBits || !a->address_bits || a->address_bits > kMaxPointBits)
    return cudaErrorInvalidValue;
  ram_value_setup<<<2 * (a->rounds + 1), kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier(), fault, read);
  return cudaGetLastError();
}

extern "C" int bjg_ram_value_setup(const ValueSetupArgs* a, void* stream) {
  return launch_value_setup(a,stream,nullptr,{});
}
