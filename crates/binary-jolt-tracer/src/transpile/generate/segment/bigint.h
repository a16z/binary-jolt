typedef unsigned __int128 SegmentWide;
typedef __int128 SegmentI128;

static inline uint64_t segment_bigint_sub(uint64_t *out, const uint64_t *left,
                                          const uint64_t *right, unsigned words) {
    uint64_t borrow = 0;
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < words; ++i) {
        const SegmentWide subtrahend = (SegmentWide)right[i] + borrow;
        const SegmentWide minuend = left[i];
        out[i] = (uint64_t)(minuend - subtrahend);
        borrow = minuend < subtrahend;
    }
    return borrow;
}

static inline int segment_u256_ge(const uint64_t a[4], const uint64_t b[4]) {
    if (a[3] != b[3]) return a[3] > b[3];
    if (a[2] != b[2]) return a[2] > b[2];
    if (a[1] != b[1]) return a[1] > b[1];
    return a[0] >= b[0];
}

static inline void segment_mul_4x4(uint64_t r[8], const uint64_t a[4], const uint64_t b[4]) {
#if defined(__x86_64__) && defined(__BMI2__) && defined(__ADX__)
#define MUL4_ROW(OFF, A0, A1, A2, A3) \
        "xorl   %%ecx, %%ecx\n\t" \
        "movq   " #OFF "(%[a]), %%rdx\n\t" \
        "mulxq  0(%[b]), %%rax, %%rcx\n\t" \
        "adcxq  %%rax, %%" #A0 "\n\t" \
        "movq   %%" #A0 ", " #OFF "(%[r])\n\t" \
        "adoxq  %%rcx, %%" #A1 "\n\t" \
        "mulxq  8(%[b]), %%rax, %%rcx\n\t" \
        "adcxq  %%rax, %%" #A1 "\n\t" \
        "adoxq  %%rcx, %%" #A2 "\n\t" \
        "mulxq  16(%[b]), %%rax, %%rcx\n\t" \
        "adcxq  %%rax, %%" #A2 "\n\t" \
        "adoxq  %%rcx, %%" #A3 "\n\t" \
        "mulxq  24(%[b]), %%rax, %%" #A0 "\n\t" \
        "adcxq  %%rax, %%" #A3 "\n\t" \
        "movl   $0, %%eax\n\t" \
        "adoxq  %%rax, %%" #A0 "\n\t" \
        "adcxq  %%rax, %%" #A0 "\n\t"
    __asm__ __volatile__(
        "movq   0(%[a]), %%rdx\n\t"
        "mulxq  0(%[b]), %%rax, %%r8\n\t"
        "movq   %%rax, 0(%[r])\n\t"
        "mulxq  8(%[b]), %%rax, %%r9\n\t"
        "addq   %%rax, %%r8\n\t"
        "mulxq  16(%[b]), %%rax, %%r10\n\t"
        "adcq   %%rax, %%r9\n\t"
        "mulxq  24(%[b]), %%rax, %%r11\n\t"
        "adcq   %%rax, %%r10\n\t"
        "adcq   $0, %%r11\n\t"
        MUL4_ROW(8,  r8,  r9,  r10, r11)
        MUL4_ROW(16, r9,  r10, r11, r8)
        MUL4_ROW(24, r10, r11, r8,  r9)
        "movq   %%r11, 32(%[r])\n\t"
        "movq   %%r8,  40(%[r])\n\t"
        "movq   %%r9,  48(%[r])\n\t"
        "movq   %%r10, 56(%[r])\n\t"
        :
        : [r] "r"(r), [a] "r"(a), [b] "r"(b)
        : "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "cc", "memory"
    );
#undef MUL4_ROW
#else
    r[0] = r[1] = r[2] = r[3] = r[4] = r[5] = r[6] = r[7] = 0;
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 4; ++i) {
        SegmentWide carry = 0;
        #pragma clang loop unroll(full)
        for (unsigned j = 0; j < 4; ++j) {
            carry += (SegmentWide)a[i] * b[j] + r[i + j];
            r[i + j] = (uint64_t)carry;
            carry >>= 64;
        }
        r[i + 4] = (uint64_t)carry;
    }
#endif
}

static inline void segment_bigint_near_radix(uint64_t out[4], const uint64_t product[8],
                                             uint64_t modulus_low) {
    // For p = 2^256 - c, replace each carry across bit 256 with c.
    const uint64_t c = -modulus_low;
    SegmentWide carry = 0;
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < 4; ++i) {
        carry += (SegmentWide)product[i + 4] * c + product[i];
        out[i] = (uint64_t)carry;
        carry >>= 64;
    }
    while (carry) {
        carry *= c;
        #pragma clang loop unroll(full)
        for (unsigned i = 0; i < 4; ++i) {
            carry += out[i];
            out[i] = (uint64_t)carry;
            carry >>= 64;
        }
    }
    if (out[0] >= modulus_low && (out[1] & out[2] & out[3]) == UINT64_MAX) {
        out[0] -= modulus_low;
        out[1] = out[2] = out[3] = 0;
    }
}

static inline void jolt_segment_mulmod(uint64_t out[4], const uint64_t a[4], const uint64_t b[4],
                                       unsigned prime_slot) {
    const uint64_t *const modulus = segment_moduli[prime_slot].value;
    if ((modulus[1] & modulus[2] & modulus[3]) == UINT64_MAX && modulus[0]) {
        uint64_t product[8];
        segment_mul_4x4(product, a, b);
        segment_bigint_near_radix(out, product, modulus[0]);
        return;
    }
    uint64_t aa[4], bb[4];
    const uint64_t *pa = a, *pb = b;
    if (__builtin_expect(segment_u256_ge(a, modulus), 0)) {
        __builtin_memcpy(aa, a, sizeof(aa));
        do { (void)segment_bigint_sub(aa, aa, modulus, 4); } while (segment_u256_ge(aa, modulus));
        pa = aa;
    }
    if (__builtin_expect(segment_u256_ge(b, modulus), 0)) {
        __builtin_memcpy(bb, b, sizeof(bb));
        do { (void)segment_bigint_sub(bb, bb, modulus, 4); } while (segment_u256_ge(bb, modulus));
        pb = bb;
    }
    // Normalized 4-limb Barrett reduction: with k = clz(p[3]) and mu = floor(2^(512-k)/p)
    // = 2^256 + barrett_mu, q = P_hi + high4(P_hi * barrett_mu) satisfies q_true - 3 <= q <= q_true < p.
    uint64_t product[8];
    segment_mul_4x4(product, pa, pb);
    const unsigned shift = segment_moduli[prime_slot].barrett_shift;
    uint64_t p_hi_buf[4];
    const uint64_t *p_hi;
    if (shift == 0) {
        p_hi = product + 4;
    } else {
        const unsigned rshift = 64 - shift;
        p_hi_buf[0] = (product[4] << shift) | (product[3] >> rshift);
        p_hi_buf[1] = (product[5] << shift) | (product[4] >> rshift);
        p_hi_buf[2] = (product[6] << shift) | (product[5] >> rshift);
        p_hi_buf[3] = (product[7] << shift) | (product[6] >> rshift);
        p_hi = p_hi_buf;
    }
    uint64_t scaled[8];
    segment_mul_4x4(scaled, p_hi, segment_moduli[prime_slot].barrett_mu);
    uint64_t q[4];
    {
        SegmentWide carry = 0;
        #pragma clang loop unroll(full)
        for (unsigned i = 0; i < 4; ++i) {
            carry += (SegmentWide)scaled[i + 4] + p_hi[i];
            q[i] = (uint64_t)carry;
            carry >>= 64;
        }
    }
    uint64_t qp[8];
    segment_mul_4x4(qp, q, modulus);
    uint64_t rem[5];
    (void)segment_bigint_sub(rem, product, qp, 5);
    const uint64_t ext[5] = {modulus[0], modulus[1], modulus[2], modulus[3], 0};
    while (rem[4] || segment_u256_ge(rem, modulus)) {
        (void)segment_bigint_sub(rem, rem, ext, 5);
    }
    out[0] = rem[0]; out[1] = rem[1]; out[2] = rem[2]; out[3] = rem[3];
}

typedef struct { int64_t v[5]; } SegmentSigned62;
typedef struct { int64_t u, v, q, r; } SegmentTrans2x2;

// Variable-time 62-bit Bernstein-Yang divsteps. Maintains |u|+|v| <= 2^62 and
// |q|+|r| <= 2^62 with u*f0+v*g0 == q*f0+r*g0 == 0 (mod 2^62).
static inline int64_t segment_divsteps_62_var(int64_t eta, uint64_t f0, uint64_t g0,
                                              SegmentTrans2x2 *t) {
    // inv256[i] = -(2*i + 1)^(-1) mod 256.
    static const uint8_t inv256[128] = {
        0xFF, 0x55, 0x33, 0x49, 0xC7, 0x5D, 0x3B, 0x11, 0x0F, 0xE5, 0xC3, 0x59, 0xD7, 0xED, 0xCB, 0x21,
        0x1F, 0x75, 0x53, 0x69, 0xE7, 0x7D, 0x5B, 0x31, 0x2F, 0x05, 0xE3, 0x79, 0xF7, 0x0D, 0xEB, 0x41,
        0x3F, 0x95, 0x73, 0x89, 0x07, 0x9D, 0x7B, 0x51, 0x4F, 0x25, 0x03, 0x99, 0x17, 0x2D, 0x0B, 0x61,
        0x5F, 0xB5, 0x93, 0xA9, 0x27, 0xBD, 0x9B, 0x71, 0x6F, 0x45, 0x23, 0xB9, 0x37, 0x4D, 0x2B, 0x81,
        0x7F, 0xD5, 0xB3, 0xC9, 0x47, 0xDD, 0xBB, 0x91, 0x8F, 0x65, 0x43, 0xD9, 0x57, 0x6D, 0x4B, 0xA1,
        0x9F, 0xF5, 0xD3, 0xE9, 0x67, 0xFD, 0xDB, 0xB1, 0xAF, 0x85, 0x63, 0xF9, 0x77, 0x8D, 0x6B, 0xC1,
        0xBF, 0x15, 0xF3, 0x09, 0x87, 0x1D, 0xFB, 0xD1, 0xCF, 0xA5, 0x83, 0x19, 0x97, 0xAD, 0x8B, 0xE1,
        0xDF, 0x35, 0x13, 0x29, 0xA7, 0x3D, 0x1B, 0xF1, 0xEF, 0xC5, 0xA3, 0x39, 0xB7, 0xCD, 0xAB, 0x01,
    };
    uint64_t u = 1, v = 0, q = 0, r = 1;
    uint64_t f = f0, g = g0;
    uint8_t finv = inv256[(f >> 1) & 127];
    int i = 62;
    for (;;) {
        const int zeros = __builtin_ctzll(g | (UINT64_C(1) << i));
        g >>= zeros;
        u <<= zeros;
        v <<= zeros;
        eta -= zeros;
        i -= zeros;
        if (i == 0) break;
        if (eta < 0) {
            uint64_t tmp;
            eta = -eta;
            tmp = f; f = g; g = -tmp;
            tmp = u; u = q; q = -tmp;
            tmp = v; v = r; r = -tmp;
            finv = inv256[(f >> 1) & 127];
        }
        int limit = eta < 1 ? 2 : (int)eta + 1;
        if (limit > 6) limit = 6;
        if (limit > i) limit = i;
        const unsigned shift = 64 - (unsigned)limit;
        const uint64_t w = (uint64_t)((int64_t)((g * finv) << shift) >> shift);
        g += w * f;
        q += w * u;
        r += w * v;
    }
    t->u = (int64_t)u;
    t->v = (int64_t)v;
    t->q = (int64_t)q;
    t->r = (int64_t)r;
    return eta;
}

static inline __attribute__((always_inline))
void segment_update_fg_62_const(SegmentSigned62 *__restrict f,
                                SegmentSigned62 *__restrict g,
                                const SegmentTrans2x2 *__restrict t, int len) {
    const uint64_t M62 = UINT64_MAX >> 2;
    const int64_t u = t->u, v = t->v, q = t->q, r = t->r;
    int64_t next_f[5];
    {
        SegmentI128 cf = ((SegmentI128)u * f->v[0] + (SegmentI128)v * g->v[0]) >> 62;
        for (int i = 1; i < len; ++i) {
            cf += (SegmentI128)u * f->v[i] + (SegmentI128)v * g->v[i];
            next_f[i - 1] = (int64_t)((uint64_t)cf & M62);
            cf >>= 62;
        }
        next_f[len - 1] = (int64_t)cf;
    }
    {
        SegmentI128 cg = ((SegmentI128)q * f->v[0] + (SegmentI128)r * g->v[0]) >> 62;
        for (int i = 1; i < len; ++i) {
            cg += (SegmentI128)q * f->v[i] + (SegmentI128)r * g->v[i];
            g->v[i - 1] = (int64_t)((uint64_t)cg & M62);
            cg >>= 62;
        }
        g->v[len - 1] = (int64_t)cg;
    }
    for (int i = 0; i < len; ++i) {
        f->v[i] = next_f[i];
    }
}

static inline __attribute__((always_inline))
void segment_init_de_62(SegmentSigned62 *__restrict out, int64_t coeff,
                        const int64_t *__restrict mod62, uint64_t modinv62,
                        int near_radix, uint64_t near_c) {
    const uint64_t M62 = UINT64_MAX >> 2;
    const int64_t m = -(int64_t)((modinv62 * (uint64_t)coeff) & M62);
    SegmentI128 acc;
    if (near_radix) {
        acc = ((SegmentI128)coeff - (SegmentI128)m * (SegmentI128)near_c) >> 62;
        out->v[0] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        out->v[1] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        out->v[2] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        acc += (SegmentI128)m << 8;
        out->v[3] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
    } else {
        acc = ((SegmentI128)coeff + (SegmentI128)m * mod62[0]) >> 62;
        acc += (SegmentI128)m * mod62[1]; out->v[0] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        acc += (SegmentI128)m * mod62[2]; out->v[1] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        acc += (SegmentI128)m * mod62[3]; out->v[2] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        acc += (SegmentI128)m * mod62[4]; out->v[3] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
    }
    out->v[4] = (int64_t)acc;
}

// Maintains d, e in (-2*M, M) while applying (a*d + b*e) / 2^62 modulo M.
static inline __attribute__((always_inline))
void segment_lincomb_62(SegmentSigned62 *__restrict out,
                        const SegmentSigned62 *__restrict d,
                        const SegmentSigned62 *__restrict e,
                        int64_t a, int64_t b, uint64_t sd, uint64_t se,
                        const int64_t *__restrict mod62, uint64_t modinv62,
                        int near_radix, uint64_t near_c) {
    const uint64_t M62 = UINT64_MAX >> 2;
    const uint64_t m_init = ((uint64_t)a & sd) + ((uint64_t)b & se);
    const uint64_t k = (modinv62 * ((uint64_t)a * (uint64_t)d->v[0] + (uint64_t)b * (uint64_t)e->v[0]) + m_init) & M62;
    const int64_t m = (int64_t)(m_init - k);
    SegmentI128 acc;
    if (near_radix) {
        acc = ((SegmentI128)a * d->v[0] + (SegmentI128)b * e->v[0] - (SegmentI128)m * (SegmentI128)near_c) >> 62;
        acc += (SegmentI128)a * d->v[1] + (SegmentI128)b * e->v[1];
        out->v[0] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        acc += (SegmentI128)a * d->v[2] + (SegmentI128)b * e->v[2];
        out->v[1] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        acc += (SegmentI128)a * d->v[3] + (SegmentI128)b * e->v[3];
        out->v[2] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        acc += (SegmentI128)a * d->v[4] + (SegmentI128)b * e->v[4] + ((SegmentI128)m << 8);
        out->v[3] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
    } else {
        acc = ((SegmentI128)a * d->v[0] + (SegmentI128)b * e->v[0] + (SegmentI128)m * mod62[0]) >> 62;
        acc += (SegmentI128)a * d->v[1] + (SegmentI128)b * e->v[1] + (SegmentI128)m * mod62[1];
        out->v[0] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        acc += (SegmentI128)a * d->v[2] + (SegmentI128)b * e->v[2] + (SegmentI128)m * mod62[2];
        out->v[1] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        acc += (SegmentI128)a * d->v[3] + (SegmentI128)b * e->v[3] + (SegmentI128)m * mod62[3];
        out->v[2] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
        acc += (SegmentI128)a * d->v[4] + (SegmentI128)b * e->v[4] + (SegmentI128)m * mod62[4];
        out->v[3] = (int64_t)((uint64_t)acc & M62); acc >>= 62;
    }
    out->v[4] = (int64_t)acc;
}

static inline void segment_signed62_add_mod(SegmentSigned62 *x, const int64_t mod62[5]) {
    const uint64_t M62 = UINT64_MAX >> 2;
    uint64_t c = (uint64_t)x->v[0] + (uint64_t)mod62[0];
    x->v[0] = (int64_t)(c & M62); c >>= 62;
    c += (uint64_t)x->v[1] + (uint64_t)mod62[1];
    x->v[1] = (int64_t)(c & M62); c >>= 62;
    c += (uint64_t)x->v[2] + (uint64_t)mod62[2];
    x->v[2] = (int64_t)(c & M62); c >>= 62;
    c += (uint64_t)x->v[3] + (uint64_t)mod62[3];
    x->v[3] = (int64_t)(c & M62); c >>= 62;
    x->v[4] += mod62[4] + (int64_t)c;
}

static int jolt_segment_invmod(uint64_t out[4], const uint64_t input[4], unsigned prime_slot) {
    const uint64_t M62 = UINT64_MAX >> 2;
    const uint64_t *const p = segment_moduli[prime_slot].value;
    const int64_t *const mod62 = segment_moduli[prime_slot].mod62;
    const uint64_t modinv62 = segment_moduli[prime_slot].modinv62;
    const int near_radix = ((p[1] & p[2] & p[3]) == UINT64_MAX && p[0] >= (UINT64_C(1) << 62));
    const uint64_t near_c = -p[0];
    uint64_t a[4] = {input[0], input[1], input[2], input[3]};
    if (__builtin_expect(segment_u256_ge(a, p), 0)) {
        do {
            (void)segment_bigint_sub(a, a, p, 4);
        } while (segment_u256_ge(a, p));
    }
    if ((a[0] | a[1] | a[2] | a[3]) == 0) return 0;

    SegmentSigned62 f = {{mod62[0], mod62[1], mod62[2], mod62[3], mod62[4]}};
    SegmentSigned62 g = {{
        (int64_t)(a[0] & M62),
        (int64_t)(((a[0] >> 62) | (a[1] << 2)) & M62),
        (int64_t)(((a[1] >> 60) | (a[2] << 4)) & M62),
        (int64_t)(((a[2] >> 58) | (a[3] << 6)) & M62),
        (int64_t)(a[3] >> 56),
    }};
    SegmentSigned62 d, e;
    SegmentTrans2x2 t;
    int64_t eta = segment_divsteps_62_var(-1, (uint64_t)f.v[0], (uint64_t)g.v[0], &t);
    int len = 5;
    segment_update_fg_62_const(&f, &g, &t, 5);
    int g_done = (g.v[0] | g.v[1] | g.v[2] | g.v[3] | g.v[4]) == 0;
    segment_init_de_62(&d, t.v, mod62, modinv62, near_radix, near_c);
    if (!g_done) segment_init_de_62(&e, t.r, mod62, modinv62, near_radix, near_c);

    while (!g_done) {
        while (len > 1) {
            const int64_t half = (int64_t)(UINT64_C(1) << 61);
            const int64_t fh = f.v[len - 1], fl = f.v[len - 2];
            const int64_t gh = g.v[len - 1], gl = g.v[len - 2];
            const int f_ok = (fh == 0 && fl < half) || (fh == -1 && fl > half);
            const int g_ok = (gh == 0 && gl < half) || (gh == -1 && gl > half);
            if (!f_ok || !g_ok) break;
            if (fh == -1) f.v[len - 2] = fl - (int64_t)(UINT64_C(1) << 62);
            if (gh == -1) g.v[len - 2] = gl - (int64_t)(UINT64_C(1) << 62);
            --len;
        }
        eta = segment_divsteps_62_var(eta, (uint64_t)f.v[0], (uint64_t)g.v[0], &t);
        switch (len) {
        case 5: segment_update_fg_62_const(&f, &g, &t, 5); break;
        case 4: segment_update_fg_62_const(&f, &g, &t, 4); break;
        case 3: segment_update_fg_62_const(&f, &g, &t, 3); break;
        case 2: segment_update_fg_62_const(&f, &g, &t, 2); break;
        default: segment_update_fg_62_const(&f, &g, &t, 1); break;
        }
        int64_t g_or = 0;
        for (int i = 0; i < len; ++i) g_or |= g.v[i];
        g_done = (g_or == 0);
        const uint64_t sd = d.v[4] < 0 ? ~UINT64_C(0) : UINT64_C(0);
        const uint64_t se = e.v[4] < 0 ? ~UINT64_C(0) : UINT64_C(0);
        SegmentSigned62 next_d, next_e;
        segment_lincomb_62(&next_d, &d, &e, t.u, t.v, sd, se, mod62, modinv62, near_radix, near_c);
        if (!g_done) {
            segment_lincomb_62(&next_e, &d, &e, t.q, t.r, sd, se, mod62, modinv62, near_radix, near_c);
            e = next_e;
        }
        d = next_d;
    }

    int f_pos_one = (f.v[0] == 1);
    for (int i = 1; i < len; ++i) f_pos_one &= (f.v[i] == 0);
    int f_neg_one = (f.v[len - 1] == -1);
    for (int i = 0; i < len - 1; ++i) f_neg_one &= (f.v[i] == (int64_t)M62);
    if (!f_pos_one && !f_neg_one) return 0;

    if (d.v[4] < 0) segment_signed62_add_mod(&d, mod62);
    if (d.v[4] < 0) segment_signed62_add_mod(&d, mod62);
    const uint64_t r0 = (uint64_t)d.v[0] | ((uint64_t)d.v[1] << 62);
    const uint64_t r1 = ((uint64_t)d.v[1] >> 2) | ((uint64_t)d.v[2] << 60);
    const uint64_t r2 = ((uint64_t)d.v[2] >> 4) | ((uint64_t)d.v[3] << 58);
    const uint64_t r3 = ((uint64_t)d.v[3] >> 6) | ((uint64_t)d.v[4] << 56);
    out[0] = r0;
    out[1] = r1;
    out[2] = r2;
    out[3] = r3;
    if (f_neg_one && (r0 | r1 | r2 | r3)) {
        (void)segment_bigint_sub(out, p, out, 4);
    }
    return 1;
}
