/* FIPS 202 Keccak-f[1600], with lanes in x + 5*y order. */
static const uint64_t segment_keccak_rc[24] = {
    UINT64_C(0x0000000000000001), UINT64_C(0x0000000000008082),
    UINT64_C(0x800000000000808a), UINT64_C(0x8000000080008000),
    UINT64_C(0x000000000000808b), UINT64_C(0x0000000080000001),
    UINT64_C(0x8000000080008081), UINT64_C(0x8000000000008009),
    UINT64_C(0x000000000000008a), UINT64_C(0x0000000000000088),
    UINT64_C(0x0000000080008009), UINT64_C(0x000000008000000a),
    UINT64_C(0x000000008000808b), UINT64_C(0x800000000000008b),
    UINT64_C(0x8000000000008089), UINT64_C(0x8000000000008003),
    UINT64_C(0x8000000000008002), UINT64_C(0x8000000000000080),
    UINT64_C(0x000000000000800a), UINT64_C(0x800000008000000a),
    UINT64_C(0x8000000080008081), UINT64_C(0x8000000000008080),
    UINT64_C(0x0000000080000001), UINT64_C(0x8000000080008008),
};

#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA3)
#include <arm_neon.h>
static void jolt_segment_keccak_f(uint64_t *__restrict words) {
    uint64x2_t state[25];
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 25; ++i) state[i] = vdupq_n_u64(words[i]);
    for (unsigned round = 0; round < 24; ++round) {
        uint64x2_t parity[5], theta[5], rotated[25];
        #pragma clang loop unroll(full)
        for (unsigned x = 0; x < 5; ++x) {
            parity[x] = veor3q_u64(veor3q_u64(state[x], state[x + 5], state[x + 10]),
                                   state[x + 15], state[x + 20]);
        }
        #pragma clang loop unroll(full)
        for (unsigned x = 0; x < 5; ++x) {
            theta[x] = vrax1q_u64(parity[(x + 4) % 5], parity[(x + 1) % 5]);
        }
        #define RHO_PI(x, y, n) rotated[(y) + 5 * ((2 * (x) + 3 * (y)) % 5)] = \
            vxarq_u64(state[(x) + 5 * (y)], theta[x], ((64 - (n)) & 63))
        RHO_PI(0, 0, 0);  RHO_PI(1, 0, 1);  RHO_PI(2, 0, 62); RHO_PI(3, 0, 28); RHO_PI(4, 0, 27);
        RHO_PI(0, 1, 36); RHO_PI(1, 1, 44); RHO_PI(2, 1, 6);  RHO_PI(3, 1, 55); RHO_PI(4, 1, 20);
        RHO_PI(0, 2, 3);  RHO_PI(1, 2, 10); RHO_PI(2, 2, 43); RHO_PI(3, 2, 25); RHO_PI(4, 2, 39);
        RHO_PI(0, 3, 41); RHO_PI(1, 3, 45); RHO_PI(2, 3, 15); RHO_PI(3, 3, 21); RHO_PI(4, 3, 8);
        RHO_PI(0, 4, 18); RHO_PI(1, 4, 2);  RHO_PI(2, 4, 61); RHO_PI(3, 4, 56); RHO_PI(4, 4, 14);
        #undef RHO_PI
        #pragma clang loop unroll(full)
        for (unsigned y = 0; y < 25; y += 5) {
            #pragma clang loop unroll(full)
            for (unsigned x = 0; x < 5; ++x) {
                state[y + x] = vbcaxq_u64(rotated[y + x], rotated[y + (x + 2) % 5], rotated[y + (x + 1) % 5]);
            }
        }
        state[0] = veorq_u64(state[0], vdupq_n_u64(segment_keccak_rc[round]));
    }
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 25; ++i) words[i] = vgetq_lane_u64(state[i], 0);
}
#else
static inline uint64_t segment_keccak_rotl(uint64_t lane, unsigned bits) {
    return (lane << bits) | (lane >> (64 - bits));
}

#define SEGMENT_KECCAK_ROW(IN, OUT, i0, dA, r0, i1, dB, r1, i2, dC, r2, i3, dD, r3, i4, dE, r4, Y, RC, OP) do { \
    const uint64_t b0 = (r0) ? segment_keccak_rotl((IN)[i0] ^ (dA), (r0)) : ((IN)[i0] ^ (dA)); \
    const uint64_t b1 = segment_keccak_rotl((IN)[i1] ^ (dB), (r1)); \
    const uint64_t b2 = segment_keccak_rotl((IN)[i2] ^ (dC), (r2)); \
    const uint64_t b3 = segment_keccak_rotl((IN)[i3] ^ (dD), (r3)); \
    const uint64_t b4 = segment_keccak_rotl((IN)[i4] ^ (dE), (r4)); \
    const uint64_t e0 = b0 ^ (~b1 & b2) ^ (RC); (OUT)[(Y) + 0] = e0; c0 OP e0; \
    const uint64_t e1 = b1 ^ (~b2 & b3);        (OUT)[(Y) + 1] = e1; c1 OP e1; \
    const uint64_t e2 = b2 ^ (~b3 & b4);        (OUT)[(Y) + 2] = e2; c2 OP e2; \
    const uint64_t e3 = b3 ^ (~b4 & b0);        (OUT)[(Y) + 3] = e3; c3 OP e3; \
    const uint64_t e4 = b4 ^ (~b0 & b1);        (OUT)[(Y) + 4] = e4; c4 OP e4; \
} while (0)

#define SEGMENT_KECCAK_ROUND(IN, OUT, RC) do { \
    const uint64_t d0 = c4 ^ segment_keccak_rotl(c1, 1); \
    const uint64_t d1 = c0 ^ segment_keccak_rotl(c2, 1); \
    const uint64_t d2 = c1 ^ segment_keccak_rotl(c3, 1); \
    const uint64_t d3 = c2 ^ segment_keccak_rotl(c4, 1); \
    const uint64_t d4 = c3 ^ segment_keccak_rotl(c0, 1); \
    SEGMENT_KECCAK_ROW(IN, OUT,  0, d0,  0,  6, d1, 44, 12, d2, 43, 18, d3, 21, 24, d4, 14,  0, (RC), =); \
    SEGMENT_KECCAK_ROW(IN, OUT,  3, d3, 28,  9, d4, 20, 10, d0,  3, 16, d1, 45, 22, d2, 61,  5,    0, ^=); \
    SEGMENT_KECCAK_ROW(IN, OUT,  1, d1,  1,  7, d2,  6, 13, d3, 25, 19, d4,  8, 20, d0, 18, 10,    0, ^=); \
    SEGMENT_KECCAK_ROW(IN, OUT,  4, d4, 27,  5, d0, 36, 11, d1, 10, 17, d2, 15, 23, d3, 56, 15,    0, ^=); \
    SEGMENT_KECCAK_ROW(IN, OUT,  2, d2, 62,  8, d3, 55, 14, d4, 39, 15, d0, 41, 21, d1,  2, 20,    0, ^=); \
} while (0)

static void jolt_segment_keccak_f(uint64_t *__restrict words) {
    uint64_t scratch[25];
    uint64_t c0 = words[0] ^ words[5] ^ words[10] ^ words[15] ^ words[20];
    uint64_t c1 = words[1] ^ words[6] ^ words[11] ^ words[16] ^ words[21];
    uint64_t c2 = words[2] ^ words[7] ^ words[12] ^ words[17] ^ words[22];
    uint64_t c3 = words[3] ^ words[8] ^ words[13] ^ words[18] ^ words[23];
    uint64_t c4 = words[4] ^ words[9] ^ words[14] ^ words[19] ^ words[24];
    for (unsigned round = 0; round < 24; round += 2) {
        SEGMENT_KECCAK_ROUND(words, scratch, segment_keccak_rc[round]);
        SEGMENT_KECCAK_ROUND(scratch, words, segment_keccak_rc[round + 1]);
    }
}
#undef SEGMENT_KECCAK_ROUND
#undef SEGMENT_KECCAK_ROW
#endif

static void jolt_segment_keccak(uint64_t *__restrict out, const uint64_t *first,
                                const uint64_t *second, unsigned state_words,
                                unsigned message_words, uint64_t delimiter,
                                uint64_t final_lane) {
    if (state_words) {
        __builtin_memcpy(out, first, state_words * sizeof(*out));
        for (unsigned i = 0; i < message_words; ++i) out[i] ^= second[i];
        jolt_segment_keccak_f(out);
    } else {
        uint64_t state[25] = {0};
        const unsigned half = message_words / 2;
        __builtin_memcpy(state, first, half * sizeof(*state));
        __builtin_memcpy(state + half, second, half * sizeof(*state));
        state[8] = delimiter;
        state[16] = final_lane;
        jolt_segment_keccak_f(state);
        __builtin_memcpy(out, state, half * sizeof(*state));
    }
}
