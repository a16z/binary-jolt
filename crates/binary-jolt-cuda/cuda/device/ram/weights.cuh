struct CrossingWindows {
  uint64_t ends[kLoadPairs * 32 / 8], count;
};

struct ReadWindows {
  const CrossingWindows* index;
  unsigned record;

  __device__ __forceinline__ F128 operator()(F128 range) const {
    if (!index) return range;
    if (index->count > kLoadPairs * 32 / 8) __trap();
    unsigned lo = 0, hi = unsigned(index->count);
    while (lo < hi) {
      const unsigned mid = (lo + hi) / 2;
      if ((index->ends[mid] >> 32) < record) lo = mid + 1;
      else hi = mid;
    }
    if (lo == index->count) return {range.hi, range.hi};
    const unsigned first = lo ? unsigned(index->ends[lo - 1]) : 0;
    return {range.lo + first, range.lo + unsigned(index->ends[lo])};
  }
};

struct PortWeight {
  const uint32_t* cycles;
  const uint64_t* records;
  const uint32_t* rules;
  const F128* prefix;
  F128* reads;
  uint64_t scale[2];
  uint64_t count, prefix_len;
  CrossingWindows crossings[2][2];
};
static_assert(sizeof(PortWeight) == 3432);

// A warp maps 32 variable-width groups to consecutive tiles of 32 words.
// Each group has at least one word, so its start occupies a distinct bit.
__global__ void port_weights(const __grid_constant__ PortWeight a, F128Mul mul) {
  constexpr unsigned full = 0xffffffffu;
  const unsigned lane = threadIdx.x & 31;
  const unsigned through = full >> (31 - lane);
  const F128 scale{a.scale[0], a.scale[1]};
  for (uint64_t first = global_thread() - lane; first < a.count; first += grid_stride()) {
    const uint64_t i = first + lane;
    const bool live = i < a.count;
    const auto* d = a.cycles + 4 * (live ? i : a.count);
    const unsigned begin = d[1], end = live ? d[5] : begin;
    const unsigned rule_id = live ? d[3] : 0;
    const unsigned record = live ? uint32_t(a.records[i]) : 0;
    const unsigned stop = __shfl_sync(full, end, 31);
    for (unsigned tile = __shfl_sync(full, begin, 0); tile < stop; tile += 32) {
      const unsigned offset = begin - tile;
      const unsigned starts = __reduce_or_sync(full, live && offset < 32 ? 1u << offset : 0u);
      const unsigned prior = __popc(__ballot_sync(full, live && begin < tile));
      const unsigned owner = prior + __popc(starts & through) - 1;
      const unsigned word = tile + lane;
      const unsigned local = word - __shfl_sync(full, begin, owner);
      const unsigned index = __shfl_sync(full, rule_id, owner);
      const unsigned row = __shfl_sync(full, record, owner);
      if (word >= stop) continue;
      const auto* rule = a.rules + 8ull * index;
      const unsigned second = rule[4] & 255u, third = second + (rule[5] & 255u);
      const unsigned port = local < second ? 0 : local < third ? 1 : 2;
      const unsigned k = local - (port == 0 ? 0 : port == 1 ? second : third);
      const unsigned kind = rule[2];
      if (kind > 2 || (kind && (port || k >= 2))) __trap();
      const ReadWindows select{kind ? &a.crossings[kind - 1][k] : nullptr, row};
      const F128 weight = port_weight_core(
          mul, [](F128 x, F128 y) { return add(x, y); }, [] { __trap(); }, a.prefix,
          rule[1], port, k, row, false, a.prefix_len, rule[3], NoPrefixWindows{}, select);
      a.reads[word] = mul(scale, weight);
    }
  }
}

extern "C" int bjg_ram_ports_weight(const PortWeight* a, void* stream) {
  port_weights<<<grid_for(a->count), kBlockThreads, 0, cudaStream_t(stream)>>>(*a, multiplier());
  return cudaGetLastError();
}
