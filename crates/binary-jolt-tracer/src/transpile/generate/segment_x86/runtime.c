typedef struct {
    uint64_t site;
    uint64_t meta;
    uint64_t pc;
    int32_t imm;
    uint32_t row_off;
} X86AccessDesc;

_Static_assert(sizeof(X86AccessDesc) == 32 &&
               offsetof(X86AccessDesc, site) == 0 &&
               offsetof(X86AccessDesc, meta) == 8 &&
               offsetof(X86AccessDesc, pc) == 16 &&
               offsetof(X86AccessDesc, imm) == 24 &&
               offsetof(X86AccessDesc, row_off) == 28,
               "x86 access descriptor ABI");

__attribute__((visibility("hidden"), noinline))
int jolt_x86_access_c(BaseMemory *mem, const X86AccessDesc *desc,
                      uint64_t a, uint64_t b, uint64_t rem, uint64_t *loaded) {
    return jolt_base_access_inline(
        mem,
        desc->site,
        a,
        b,
        (uint64_t)(int64_t)desc->imm,
        (mem->log->source_row - rem) + (uint64_t)desc->row_off,
        desc->meta,
        loaded);
}

static inline int step_is_halt(uint64_t ip) {
    for (size_t i = 0; i < STEP_HALT_COUNT; ++i) {
        if (__builtin_expect(step_halt_pcs[i] == ip, 0)) return 1;
    }
    return 0;
}

static inline int step_finish(State *s, uint64_t *rem_ptr, uint64_t ip, uint64_t rem) {
    s->pc = ip;
    *rem_ptr = rem;
    if (rem == 0 && !(ip & 3) && !step_is_halt(ip)) {
        return 1;
    }
    return 5;
}

static int step_try_nop(State *s, uint64_t *rem_ptr, uint64_t ip, uint64_t rem) {
    if (STEP_NOP_COUNT > 0 && !(ip & 3)) {
        size_t lo = 0, hi = STEP_NOP_COUNT;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (ip < step_nops[mid].start) {
                hi = mid;
            } else if (ip >= step_nops[mid].end) {
                lo = mid + 1;
            } else {
                uint64_t rows = (step_nops[mid].end - ip) >> 2;
                if (rows > rem) rows = rem;
                rem -= rows;
                ip += rows << 2;
                return step_finish(s, rem_ptr, ip, rem);
            }
        }
    }
    s->pc = ip;
    *rem_ptr = rem;
    return 2;
}

__attribute__((visibility("hidden"), noinline))
int jolt_x86_step_c(State *s, uint64_t *rem_ptr, BaseMemory *mem) {
    uint64_t rem = *rem_ptr;
    uint64_t ip = s->pc;
    BaseLog *const base = mem->log;
    SegmentLog *const seg = base->segment;

    size_t pos = STEP_INST_COUNT;
#if STEP_DENSE
    if (__builtin_expect(!(ip & 3) && ip >= STEP_TEXT_BASE, 1)) {
        const uint64_t slot = (ip - STEP_TEXT_BASE) >> 2;
        if (__builtin_expect(slot < STEP_INST_COUNT && step_table[slot].meta != STEP_INVALID_META, 1)) {
            pos = (size_t)slot;
        }
    }
#else
    if (STEP_INST_COUNT > 0 && ip >= STEP_TEXT_BASE) {
        const uint64_t off64 = ip - STEP_TEXT_BASE;
#if STEP_PC_IS_U32
        if (off64 <= UINT32_MAX) {
            const uint32_t key = (uint32_t)off64;
#else
        {
            const uint64_t key = off64;
#endif
            size_t lo = 0, hi = STEP_INST_COUNT;
            while (lo < hi) {
                size_t mid = lo + ((hi - lo) >> 1);
                if (step_table[mid].pc_off < key) {
                    lo = mid + 1;
                } else if (step_table[mid].pc_off > key) {
                    hi = mid;
                } else {
                    pos = mid;
                    break;
                }
            }
        }
    }
#endif
    if (__builtin_expect(pos == STEP_INST_COUNT, 0)) {
        return step_try_nop(s, rem_ptr, ip, rem);
    }

    for (;;) {
        if (rem == 0) {
            return step_finish(s, rem_ptr, ip, 0);
        }
        const StepInst inst = step_table[pos];
        const unsigned op = inst.meta & 127U;
        const unsigned rd = (inst.meta >> 7) & 31U;
        const unsigned rs1 = (inst.meta >> 12) & 31U;
        const unsigned rs2 = (inst.meta >> 17) & 31U;
        const unsigned domain = (inst.meta >> 22) & 511U;
        const unsigned repeats = inst.meta >> 31;
        const uint32_t site_idx = inst.site_and_end & UINT32_C(0x7FFFFFFF);
        const int is_last = (int)(inst.site_and_end >> 31);
        const uint64_t imm = (uint64_t)(int64_t)inst.imm;
        const uint64_t a = rs1 ? s->x[rs1] : UINT64_C(0);
        const uint64_t b = rs2 ? s->x[rs2] : UINT64_C(0);
        const uint64_t fallthrough = ip + 4;

        if (op >= 44 && op <= 54) {
            const int is_store = op >= 51;
            static const uint8_t wlog_tbl[11] = {0, 0, 1, 1, 2, 2, 3, 0, 1, 2, 3};
            static const uint8_t sign_tbl[11] = {1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0};
            const unsigned idx = op - 44;
            const uint64_t site = (uint64_t)site_idx
                | ((uint64_t)wlog_tbl[idx] << 32)
                | ((uint64_t)sign_tbl[idx] << 34)
                | ((uint64_t)is_store << 35);
            const unsigned ak = step_access_kind[idx][(!is_store && rd != 0) ? 1 : 0];
            const uint64_t meta = ((uint64_t)ak << 32) | (uint64_t)domain;
            uint64_t loaded = 0;
            if (__builtin_expect(
                    jolt_base_access_inline(
                        mem, site, a, is_store ? b : UINT64_C(0), imm,
                        base->source_row - rem, meta, &loaded) != 0,
                    0)) {
                s->pc = ip;
                *rem_ptr = rem;
                return BASE_ACCESS_ERROR;
            }
            if (!is_store && rd != 0) {
                s->x[rd] = loaded;
            }
            --rem;
            ip = fallthrough;
            if (is_last) {
                return step_finish(s, rem_ptr, ip, rem);
            }
            ++pos;
            continue;
        }

        if (op >= 55 && op <= 60) {
            int taken = 0;
            switch (op) {
            case 55: taken = (a == b); break;
            case 56: taken = (a != b); break;
            case 57: taken = ((int64_t)a < (int64_t)b); break;
            case 58: taken = ((int64_t)a >= (int64_t)b); break;
            case 59: taken = (a < b); break;
            case 60: taken = (a >= b); break;
            }
            const uint64_t target = ip + imm;
            if (taken && repeats && target == ip) {
                s->pc = ip;
                *rem_ptr = rem;
                return 6;
            }
            segment_count(seg, domain);
            --rem;
            return step_finish(s, rem_ptr, taken ? target : fallthrough, rem);
        }

        if (op == 61) {
            const uint64_t target = ip + imm;
            if (repeats && target == ip) {
                s->pc = ip;
                *rem_ptr = rem;
                return 6;
            }
            if (rd != 0) s->x[rd] = fallthrough;
            segment_count(seg, domain);
            --rem;
            return step_finish(s, rem_ptr, target, rem);
        }

        if (op == 62) {
            const uint64_t next = (a + imm) & ~UINT64_C(1);
            if (repeats && next == ip) {
                s->pc = ip;
                *rem_ptr = rem;
                return 6;
            }
            if (rd != 0) s->x[rd] = fallthrough;
            segment_count(seg, domain);
            --rem;
            return step_finish(s, rem_ptr, next, rem);
        }

#ifdef JOLT_HAS_GF
        if (op >= 63 && op <= 68) {
            if (op <= 65) {
                if (rd != 0) {
                    const unsigned shift = (op == 63) ? 0U : (op == 64) ? 64U : 63U;
                    s->x[rd] = (uint64_t)(segment_clmul(a, b) >> shift);
                }
            } else {
                const uint64_t a0 = (op == 68) ? (rd ? s->x[rd] : UINT64_C(0)) : a;
                const uint64_t a1 = (op == 68) ? s->x[rd + 1] : s->x[rs1 + 1];
                const uint64_t b0 = (op == 68) ? a : b;
                const uint64_t b1 = (op == 68) ? s->x[rs1 + 1] : s->x[rs2 + 1];
                u128 product = segment_gf(a0, a1, b0, b1);
                if (op == 67) {
                    product ^= (u128)(rd ? s->x[rd] : UINT64_C(0))
                             | ((u128)s->x[rd + 1] << 64);
                } else if (op == 68) {
                    product ^= (u128)b | ((u128)s->x[rs2 + 1] << 64);
                }
                if (rd != 0) s->x[rd] = (uint64_t)product;
                if (rd + 1 < 32) s->x[rd + 1] = (uint64_t)(product >> 64);
            }
            segment_count(seg, domain);
            --rem;
            ip = fallthrough;
            if (is_last) {
                return step_finish(s, rem_ptr, ip, rem);
            }
            ++pos;
            continue;
        }
#endif

        if (rd != 0 && op != 0) {
            uint64_t res = 0;
            switch (op) {
            case 1:  res = a + b; break;
            case 2:  res = a + imm; break;
            case 3:  res = a - b; break;
            case 4:  res = (uint64_t)(int64_t)(int32_t)(uint32_t)(a + b); break;
            case 5:  res = (uint64_t)(int64_t)(int32_t)(uint32_t)(a + imm); break;
            case 6:  res = (uint64_t)(int64_t)(int32_t)(uint32_t)(a - b); break;
            case 7:  res = a & b; break;
            case 8:  res = a & imm; break;
            case 9:  res = a | b; break;
            case 10: res = a | imm; break;
            case 11: res = a ^ b; break;
            case 12: res = a ^ imm; break;
            case 13: res = (uint64_t)((int64_t)a < (int64_t)b); break;
            case 14: res = (uint64_t)((int64_t)a < (int64_t)imm); break;
            case 15: res = jolt_sltu(a, b); break;
            case 16: res = (uint64_t)(a < imm); break;
            case 17: res = imm; break;
            case 18: res = ip + imm; break;
            case 19: res = a << (b & 63); break;
            case 20: res = a << (imm & 63); break;
            case 21: res = a >> (b & 63); break;
            case 22: res = a >> (imm & 63); break;
            case 23: res = (uint64_t)((int64_t)a >> (b & 63)); break;
            case 24: res = (uint64_t)((int64_t)a >> (imm & 63)); break;
            case 25: res = (uint64_t)(int64_t)(int32_t)((uint32_t)a << (b & 31)); break;
            case 26: res = (uint64_t)(int64_t)(int32_t)((uint32_t)a << (imm & 31)); break;
            case 27: res = (uint64_t)(int64_t)(int32_t)((uint32_t)a >> (b & 31)); break;
            case 28: res = (uint64_t)(int64_t)(int32_t)((uint32_t)a >> (imm & 31)); break;
            case 29: res = (uint64_t)(int64_t)((int32_t)a >> (b & 31)); break;
            case 30: res = (uint64_t)(int64_t)((int32_t)a >> (imm & 31)); break;
            case 31: res = a * b; break;
            case 32: res = (uint64_t)(((__int128)(int64_t)a * (__int128)(int64_t)b) >> 64); break;
            case 33: res = (uint64_t)(((__int128)(int64_t)a * (__int128)b) >> 64); break;
            case 34: res = (uint64_t)(((unsigned __int128)a * b) >> 64); break;
            case 35: res = (uint64_t)(int64_t)(int32_t)(uint32_t)(a * b); break;
            case 36: res = !b ? UINT64_MAX : (b == UINT64_MAX ? UINT64_C(0) - a : (uint64_t)((int64_t)a / (int64_t)b)); break;
            case 37: res = b ? a / b : UINT64_MAX; break;
            case 38: res = !b ? a : (b == UINT64_MAX ? UINT64_C(0) : (uint64_t)((int64_t)a % (int64_t)b)); break;
            case 39: res = b ? a % b : a; break;
            case 40: res = (uint64_t)(int64_t)(int32_t)((uint32_t)b ? (int64_t)(int32_t)a / (int64_t)(int32_t)b : -1); break;
            case 41: res = (uint64_t)(int64_t)(int32_t)((uint32_t)b ? (uint32_t)a / (uint32_t)b : UINT32_MAX); break;
            case 42: res = (uint64_t)(int64_t)(int32_t)((uint32_t)b ? (int64_t)(int32_t)a % (int64_t)(int32_t)b : (int64_t)(int32_t)a); break;
            case 43: res = (uint64_t)(int64_t)(int32_t)((uint32_t)b ? (uint32_t)a % (uint32_t)b : (uint32_t)a); break;
            default: break;
            }
            s->x[rd] = res;
        }
        segment_count(seg, domain);
        --rem;
        ip = fallthrough;
        if (is_last) {
            s->pc = ip;
            *rem_ptr = rem;
            return 5;
        }
        ++pos;
    }
}
