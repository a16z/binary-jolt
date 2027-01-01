// Decode the same static lanes that bytecode_terminal folds.
#pragma once

namespace bjg {

struct BytecodeDecode {
  uint64_t base, odd_start, access, halt[3];
  uint32_t upper[2], pc_high, stride, registers[3], imm, pc_imm, exit, pair, reserved;
};

struct BytecodePublicArgs {
  const uint64_t* packed_rows;
  const F128* lut;
  F128* output;
  F128* eq;
  F128* weights;
  uint64_t rows;
  uint32_t lo_bits, log_t;
  BytecodeDecode decode;
};
static_assert(sizeof(BytecodePublicArgs) == 152, "BytecodePublicArgs layout");

__device__ __forceinline__ F128 bytecode_public_lift(const F128* table, uint64_t word) {
  F128 result{0, 0};
#pragma unroll
  for (unsigned i = 0; i < 16; ++i)
    result = f128_add(result, table[i * 16 + ((word >> (4 * i)) & 15)]);
  return result;
}

__device__ __forceinline__ unsigned bytecode_window(const uint64_t* words, unsigned start) {
  const unsigned offset = start % 64;
  const uint64_t* p = words + start / 64;
  const uint64_t high = offset > 32 ? (p[1] << (64 - offset)) : 0;
  return unsigned((p[0] >> offset) | high);
}

__device__ __forceinline__ unsigned bytecode_register(const uint64_t* words, unsigned start) {
  // Zero has no lane. The first set bit of each other selector is its register number.
  return __ffs(bytecode_window(words, start) & 0x7fffffffu);
}

__global__ void bytecode_public(BytecodePublicArgs a, F128Mul mul) {
  constexpr unsigned word_entries = 256, variants = 64, regs = 32;
  __shared__ F128 lift[4 * word_entries];
  for (unsigned i = threadIdx.x; i < 4 * word_entries; i += blockDim.x) {
    F128 value{0, 0};
#pragma unroll
    for (unsigned bit = 0; bit < 4; ++bit)
      if ((i >> bit) & 1) value = f128_add(value, a.lut[(i >> 4) * 4 + bit]);
    lift[i] = value;
  }
  __syncthreads();
  const F128* kind = a.lut + 4 * 64;
  const F128* reg = kind + 2 * variants;
  const F128* scalar = reg + 4 * regs;
  const F128* points = scalar + 3;
  const uint64_t low = uint64_t(1) << a.lo_bits;
  const uint64_t high = uint64_t(1) << (a.log_t - a.lo_bits);
  for (uint64_t i = global_thread(); i < low + high; i += grid_stride()) {
    const bool upper = i >= low;
    const unsigned start = upper ? a.lo_bits : 0;
    const unsigned end = upper ? a.log_t : a.lo_bits;
    const uint64_t index = upper ? i - low : i;
#pragma unroll
    for (unsigned column = 0; column < 3; ++column) {
      F128 weight{1, 0};
      for (unsigned bit = start; bit < end; ++bit) {
        F128 factor = points[column * a.log_t + bit];
        factor.lo ^= 1 ^ ((index >> (bit - start)) & 1);
        weight = mul(weight, factor);
      }
      a.eq[(upper ? 3 * low : 0) + column * (upper ? high : low) + index] = weight;
    }
  }
  const auto& d = a.decode;
  for (uint64_t row = global_thread(); row < a.rows; row += grid_stride()) {
    const uint64_t* words = a.packed_rows + 4 * row;
    const uint64_t selector = words[0] & ((uint64_t(1) << d.registers[0]) - 1);
    const uint64_t pc = d.base + (row << d.stride) + (row >= d.odd_start);
    const F128 hpc = bytecode_public_lift(lift, pc);
    F128 router = f128_add(mul(scalar[0], hpc),
                           bytecode_public_lift(lift + 2 * word_entries, pc + 4));
    F128 read{0, 0}, val{0, 0};
    uint64_t valid = 0;
    if (selector != 0) {
      const unsigned variant = __ffsll(selector) - 1;
      const unsigned rs1 = bytecode_register(words, d.registers[0]);
      const unsigned rs2 = bytecode_register(words, d.registers[1]);
      const unsigned rd = bytecode_register(words, d.registers[2]);
      const unsigned flags = bytecode_window(words, d.imm + 32);
      const unsigned upper = (selector & d.access) ? d.upper[(flags >> 1) & 1] : 0u - (flags & 1);
      const uint64_t imm = bytecode_window(words, d.imm) | (uint64_t(upper) << 32);
      const unsigned window = __ffs(bytecode_window(words, d.pc_imm + 32) & 7);
      const uint64_t pc_imm = bytecode_window(words, d.pc_imm) |
                              (uint64_t(d.pc_high + window) << 32);
      router = f128_add(router, bytecode_public_lift(lift + word_entries, imm));
      router = f128_add(router, bytecode_public_lift(lift + 3 * word_entries, pc_imm));
      router = f128_add(router, kind[variant]);
      if (bytecode_window(words, d.exit) & 1) router = f128_add(router, scalar[1]);
      read = f128_add(f128_add(reg[rs1], reg[regs + rs2]), reg[2 * regs + rd]);
      if (bytecode_window(words, d.pair) & 1) read = f128_add(read, scalar[2]);
      val = f128_add(reg[3 * regs + rd], kind[variants + variant]);
      valid = 1;
      if (d.halt[0] != 0) {
        valid = uint64_t((selector & d.halt[0]) != 0) | (uint64_t(uint32_t(imm)) << d.halt[1]) |
                (uint64_t(rs1 ^ rs2) << d.halt[2]);
      }
    }
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) a.weights[row + i * a.rows] = F128{0, 0};
    a.output[row] = router;
    a.output[a.rows + row] = read;
    a.output[2 * a.rows + row] = val;
    a.output[3 * a.rows + row] = hpc;
    a.output[4 * a.rows + row] = F128{valid, 0};
  }
}

}  // namespace bjg

extern "C" int bjg_bytecode_public(const bjg::BytecodePublicArgs* args, void* stream) {
  if (args == nullptr || args->rows == 0) return int(cudaErrorInvalidValue);
  const uint64_t eq = (uint64_t(1) << args->lo_bits) + (uint64_t(1) << (args->log_t - args->lo_bits));
  const unsigned blocks = bjg::grid_for(args->rows > eq ? args->rows : eq);
  bjg::bytecode_public<<<blocks, bjg::kBlockThreads, 0, cudaStream_t(stream)>>>(
      *args, bjg::multiplier());
  return cudaGetLastError();
}
