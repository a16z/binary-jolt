/* FIPS 202 Keccak-f[1600], with lanes in x + 5*y order. */
static const uint64_t segment_keccak_constants[24] = {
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
typedef uint64x2_t SegmentKeccakLane;
#define SEGMENT_LANE(word) vdupq_n_u64(word)
#define SEGMENT_WORD(lane) vgetq_lane_u64((lane), 0)
#define SEGMENT_XOR(a, b) veorq_u64((a), (b))
#define SEGMENT_XOR3(a, b, c) veor3q_u64((a), (b), (c))
#define SEGMENT_THETA(a, b) vrax1q_u64((a), (b))
#define SEGMENT_RHO(a, b, n) vxarq_u64((a), (b), ((64 - (n)) & 63))
#define SEGMENT_CHI(a, b, c) vbcaxq_u64((a), (c), (b))

static void jolt_segment_keccak_f(uint64_t words[25]) {
    SegmentKeccakLane state[25];
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 25; ++i) state[i] = SEGMENT_LANE(words[i]);
    for (unsigned round = 0; round < 24; ++round) {
        SegmentKeccakLane parity[5], theta[5], rotated[25];
        #pragma clang loop unroll(full)
        for (unsigned x = 0; x < 5; ++x) {
            const SegmentKeccakLane first = SEGMENT_XOR3(state[x], state[x + 5], state[x + 10]);
            parity[x] = SEGMENT_XOR3(first, state[x + 15], state[x + 20]);
        }
        #pragma clang loop unroll(full)
        for (unsigned x = 0; x < 5; ++x) {
            theta[x] = SEGMENT_THETA(parity[(x + 4) % 5], parity[(x + 1) % 5]);
        }
        // Keep the rotation immediate for XAR, and place its result at the pi destination.
        #define RHO_PI(x, y, n) rotated[(y) + 5 * ((2 * (x) + 3 * (y)) % 5)] = \
            SEGMENT_RHO(state[(x) + 5 * (y)], theta[x], (n))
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
                state[y + x] = SEGMENT_CHI(
                    rotated[y + x], rotated[y + (x + 1) % 5], rotated[y + (x + 2) % 5]);
            }
        }
        state[0] = SEGMENT_XOR(state[0], SEGMENT_LANE(segment_keccak_constants[round]));
    }
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 25; ++i) words[i] = SEGMENT_WORD(state[i]);
}

#undef SEGMENT_LANE
#undef SEGMENT_WORD
#undef SEGMENT_XOR
#undef SEGMENT_XOR3
#undef SEGMENT_THETA
#undef SEGMENT_RHO
#undef SEGMENT_CHI
#else
#define SEGMENT_ROL64(x, n) (((x) << (n)) | ((x) >> (64 - (n))))
#define SEGMENT_KECCAK_ROUND(A, E, RC) do { \
    const uint64_t d0 = c4 ^ SEGMENT_ROL64(c1, 1); \
    const uint64_t d1 = c0 ^ SEGMENT_ROL64(c2, 1); \
    const uint64_t d2 = c1 ^ SEGMENT_ROL64(c3, 1); \
    const uint64_t d3 = c2 ^ SEGMENT_ROL64(c4, 1); \
    const uint64_t d4 = c3 ^ SEGMENT_ROL64(c0, 1); \
    uint64_t b0, b1, b2, b3, b4; \
    b0 = (A)[0] ^ d0; \
    b1 = SEGMENT_ROL64((A)[6] ^ d1, 44); \
    b2 = SEGMENT_ROL64((A)[12] ^ d2, 43); \
    b3 = SEGMENT_ROL64((A)[18] ^ d3, 21); \
    b4 = SEGMENT_ROL64((A)[24] ^ d4, 14); \
    (E)[0] = b0 ^ ((~b1) & b2) ^ (RC); c0 = (E)[0]; \
    (E)[1] = b1 ^ ((~b2) & b3);        c1 = (E)[1]; \
    (E)[2] = b2 ^ ((~b3) & b4);        c2 = (E)[2]; \
    (E)[3] = b3 ^ ((~b4) & b0);        c3 = (E)[3]; \
    (E)[4] = b4 ^ ((~b0) & b1);        c4 = (E)[4]; \
    b0 = SEGMENT_ROL64((A)[3] ^ d3, 28); \
    b1 = SEGMENT_ROL64((A)[9] ^ d4, 20); \
    b2 = SEGMENT_ROL64((A)[10] ^ d0, 3); \
    b3 = SEGMENT_ROL64((A)[16] ^ d1, 45); \
    b4 = SEGMENT_ROL64((A)[22] ^ d2, 61); \
    (E)[5] = b0 ^ ((~b1) & b2); c0 ^= (E)[5]; \
    (E)[6] = b1 ^ ((~b2) & b3); c1 ^= (E)[6]; \
    (E)[7] = b2 ^ ((~b3) & b4); c2 ^= (E)[7]; \
    (E)[8] = b3 ^ ((~b4) & b0); c3 ^= (E)[8]; \
    (E)[9] = b4 ^ ((~b0) & b1); c4 ^= (E)[9]; \
    b0 = SEGMENT_ROL64((A)[1] ^ d1, 1); \
    b1 = SEGMENT_ROL64((A)[7] ^ d2, 6); \
    b2 = SEGMENT_ROL64((A)[13] ^ d3, 25); \
    b3 = SEGMENT_ROL64((A)[19] ^ d4, 8); \
    b4 = SEGMENT_ROL64((A)[20] ^ d0, 18); \
    (E)[10] = b0 ^ ((~b1) & b2); c0 ^= (E)[10]; \
    (E)[11] = b1 ^ ((~b2) & b3); c1 ^= (E)[11]; \
    (E)[12] = b2 ^ ((~b3) & b4); c2 ^= (E)[12]; \
    (E)[13] = b3 ^ ((~b4) & b0); c3 ^= (E)[13]; \
    (E)[14] = b4 ^ ((~b0) & b1); c4 ^= (E)[14]; \
    b0 = SEGMENT_ROL64((A)[4] ^ d4, 27); \
    b1 = SEGMENT_ROL64((A)[5] ^ d0, 36); \
    b2 = SEGMENT_ROL64((A)[11] ^ d1, 10); \
    b3 = SEGMENT_ROL64((A)[17] ^ d2, 15); \
    b4 = SEGMENT_ROL64((A)[23] ^ d3, 56); \
    (E)[15] = b0 ^ ((~b1) & b2); c0 ^= (E)[15]; \
    (E)[16] = b1 ^ ((~b2) & b3); c1 ^= (E)[16]; \
    (E)[17] = b2 ^ ((~b3) & b4); c2 ^= (E)[17]; \
    (E)[18] = b3 ^ ((~b4) & b0); c3 ^= (E)[18]; \
    (E)[19] = b4 ^ ((~b0) & b1); c4 ^= (E)[19]; \
    b0 = SEGMENT_ROL64((A)[2] ^ d2, 62); \
    b1 = SEGMENT_ROL64((A)[8] ^ d3, 55); \
    b2 = SEGMENT_ROL64((A)[14] ^ d4, 39); \
    b3 = SEGMENT_ROL64((A)[15] ^ d0, 41); \
    b4 = SEGMENT_ROL64((A)[21] ^ d1, 2); \
    (E)[20] = b0 ^ ((~b1) & b2); c0 ^= (E)[20]; \
    (E)[21] = b1 ^ ((~b2) & b3); c1 ^= (E)[21]; \
    (E)[22] = b2 ^ ((~b3) & b4); c2 ^= (E)[22]; \
    (E)[23] = b3 ^ ((~b4) & b0); c3 ^= (E)[23]; \
    (E)[24] = b4 ^ ((~b0) & b1); c4 ^= (E)[24]; \
} while (0)

#define SEGMENT_KECCAK_LAST_ROUND(A, E, RC) do { \
    const uint64_t d0 = c4 ^ SEGMENT_ROL64(c1, 1); \
    const uint64_t d1 = c0 ^ SEGMENT_ROL64(c2, 1); \
    const uint64_t d2 = c1 ^ SEGMENT_ROL64(c3, 1); \
    const uint64_t d3 = c2 ^ SEGMENT_ROL64(c4, 1); \
    const uint64_t d4 = c3 ^ SEGMENT_ROL64(c0, 1); \
    uint64_t b0, b1, b2, b3, b4; \
    b0 = (A)[0] ^ d0; \
    b1 = SEGMENT_ROL64((A)[6] ^ d1, 44); \
    b2 = SEGMENT_ROL64((A)[12] ^ d2, 43); \
    b3 = SEGMENT_ROL64((A)[18] ^ d3, 21); \
    b4 = SEGMENT_ROL64((A)[24] ^ d4, 14); \
    (E)[0] = b0 ^ ((~b1) & b2) ^ (RC); \
    (E)[1] = b1 ^ ((~b2) & b3); \
    (E)[2] = b2 ^ ((~b3) & b4); \
    (E)[3] = b3 ^ ((~b4) & b0); \
    (E)[4] = b4 ^ ((~b0) & b1); \
    b0 = SEGMENT_ROL64((A)[3] ^ d3, 28); \
    b1 = SEGMENT_ROL64((A)[9] ^ d4, 20); \
    b2 = SEGMENT_ROL64((A)[10] ^ d0, 3); \
    b3 = SEGMENT_ROL64((A)[16] ^ d1, 45); \
    b4 = SEGMENT_ROL64((A)[22] ^ d2, 61); \
    (E)[5] = b0 ^ ((~b1) & b2); \
    (E)[6] = b1 ^ ((~b2) & b3); \
    (E)[7] = b2 ^ ((~b3) & b4); \
    (E)[8] = b3 ^ ((~b4) & b0); \
    (E)[9] = b4 ^ ((~b0) & b1); \
    b0 = SEGMENT_ROL64((A)[1] ^ d1, 1); \
    b1 = SEGMENT_ROL64((A)[7] ^ d2, 6); \
    b2 = SEGMENT_ROL64((A)[13] ^ d3, 25); \
    b3 = SEGMENT_ROL64((A)[19] ^ d4, 8); \
    b4 = SEGMENT_ROL64((A)[20] ^ d0, 18); \
    (E)[10] = b0 ^ ((~b1) & b2); \
    (E)[11] = b1 ^ ((~b2) & b3); \
    (E)[12] = b2 ^ ((~b3) & b4); \
    (E)[13] = b3 ^ ((~b4) & b0); \
    (E)[14] = b4 ^ ((~b0) & b1); \
    b0 = SEGMENT_ROL64((A)[4] ^ d4, 27); \
    b1 = SEGMENT_ROL64((A)[5] ^ d0, 36); \
    b2 = SEGMENT_ROL64((A)[11] ^ d1, 10); \
    b3 = SEGMENT_ROL64((A)[17] ^ d2, 15); \
    b4 = SEGMENT_ROL64((A)[23] ^ d3, 56); \
    (E)[15] = b0 ^ ((~b1) & b2); \
    (E)[16] = b1 ^ ((~b2) & b3); \
    (E)[17] = b2 ^ ((~b3) & b4); \
    (E)[18] = b3 ^ ((~b4) & b0); \
    (E)[19] = b4 ^ ((~b0) & b1); \
    b0 = SEGMENT_ROL64((A)[2] ^ d2, 62); \
    b1 = SEGMENT_ROL64((A)[8] ^ d3, 55); \
    b2 = SEGMENT_ROL64((A)[14] ^ d4, 39); \
    b3 = SEGMENT_ROL64((A)[15] ^ d0, 41); \
    b4 = SEGMENT_ROL64((A)[21] ^ d1, 2); \
    (E)[20] = b0 ^ ((~b1) & b2); \
    (E)[21] = b1 ^ ((~b2) & b3); \
    (E)[22] = b2 ^ ((~b3) & b4); \
    (E)[23] = b3 ^ ((~b4) & b0); \
    (E)[24] = b4 ^ ((~b0) & b1); \
} while (0)

static void jolt_segment_keccak_f_into(uint64_t *__restrict out, uint64_t a[25]) {
    uint64_t e[25];
    uint64_t c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
    uint64_t c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
    uint64_t c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
    uint64_t c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
    uint64_t c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
    #pragma clang loop unroll(disable)
    for (unsigned round = 0; round < 22; round += 2) {
        SEGMENT_KECCAK_ROUND(a, e, segment_keccak_constants[round]);
        SEGMENT_KECCAK_ROUND(e, a, segment_keccak_constants[round + 1]);
    }
    SEGMENT_KECCAK_ROUND(a, e, segment_keccak_constants[22]);
    SEGMENT_KECCAK_LAST_ROUND(e, out, segment_keccak_constants[23]);
}

#undef SEGMENT_KECCAK_LAST_ROUND
#undef SEGMENT_KECCAK_ROUND
#undef SEGMENT_ROL64
#endif

static void jolt_segment_keccak(uint64_t *__restrict out, const uint64_t *__restrict first,
                               const uint64_t *__restrict second,
                               unsigned state_words, unsigned message_words,
                               uint64_t delimiter, uint64_t final_lane) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA3)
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
#else
    if (state_words) {
        uint64_t a[25];
        __builtin_memcpy(a, first, state_words * sizeof(*a));
        for (unsigned i = 0; i < message_words; ++i) a[i] ^= second[i];
        jolt_segment_keccak_f_into(out, a);
    } else {
        uint64_t a[25] = {0}, res[25];
        const unsigned half = message_words / 2;
        __builtin_memcpy(a, first, half * sizeof(*a));
        __builtin_memcpy(a + half, second, half * sizeof(*a));
        a[8] = delimiter;
        a[16] = final_lane;
        jolt_segment_keccak_f_into(res, a);
        __builtin_memcpy(out, res, half * sizeof(*out));
    }
#endif
}
