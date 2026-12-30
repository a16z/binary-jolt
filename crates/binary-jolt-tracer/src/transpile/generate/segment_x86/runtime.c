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

static inline void segment_batch_commit(const State *s, BaseLog *base, SegmentLog *seg,
                                        BatchLog *batch, uint64_t ip, uint64_t rows,
                                        int write_regs, int advance_next) {
    const uint64_t idx = batch->produced;
    Segment *const cur = &batch->segments[idx];
    Checkpoint *const cp = &batch->checkpoints[idx];
    batch->cur_row += rows;
    cur->entry = batch->entry_cp_idx + idx;
    cur->exit = cur->entry + 1;
    cur->port_start = batch->cur_port_idx;
    const uint64_t port_end = batch->ports_origin_idx + (uint64_t)(seg->ports - batch->ports_start);
    cur->port_end = port_end;
    batch->cur_port_idx = port_end;
    cur->census.rows = rows;
    cur->census.tape_words = (uint64_t)(seg->tape - batch->seg_start_tape);
    batch->seg_start_tape = seg->tape;
    cur->census.record_start = batch->record_start_base + idx * batch->domain_count;
    const uint64_t max_addr = base->common.max_address;
    if (max_addr != 0 && max_addr >= base->lowest) {
        const uint64_t hi = (max_addr - base->lowest) >> 3;
        if (hi > cur->census.highest_word) cur->census.highest_word = hi;
    }
    if (max_addr > batch->max_address) batch->max_address = max_addr;
    base->common.max_address = 0;
    if (write_regs) {
        __builtin_memcpy(cp->registers, &s->x[1], 31 * sizeof(uint64_t));
    }
    cp->registers[31] = batch->reg32;
    cp->pc = ip;
    cp->row = batch->cur_row;
    cp->tape_cursor = batch->entry_tape_cursor + (uint64_t)(seg->tape - batch->tape_start);
    cp->word_zero = batch->word_zero;
    const uint64_t next_idx = idx + 1;
    batch->produced = next_idx;
    if (advance_next) {
        seg->census = &batch->segments[next_idx].census;
        seg->counts = batch->counts_base + next_idx * batch->domain_count;
        base->source_row = batch->cur_row + batch->seg_budget;
    }
}

__attribute__((visibility("hidden"), noinline))
void jolt_x86_batch_next_c(BaseLog *base, BatchLog *batch, uint64_t ip) {
    segment_batch_commit(NULL, base, base->segment, batch, ip, batch->seg_budget, 0, 1);
}

__attribute__((visibility("hidden"), noinline))
void jolt_x86_batch_finish_c(State *s, BaseLog *base, BatchLog *batch, uint64_t rem) {
    const uint64_t rows = batch->seg_budget - rem;
    if (rows > 0) {
        segment_batch_commit(s, base, base->segment, batch, s->pc, rows, 1, 0);
    } else if (base->common.max_address > batch->max_address) {
        batch->max_address = base->common.max_address;
    }
    base->common.max_address = batch->max_address;
    s->count = batch->cur_row - batch->entry_row;
    base->source_row = batch->cur_row;
}

static inline int step_is_halt(uint64_t ip) {
    for (size_t i = 0; i < STEP_HALT_COUNT; ++i) {
        if (__builtin_expect(step_halt_pcs[i] == ip, 0)) return 1;
    }
    return 0;
}

static inline int step_finish(State *s, uint64_t *rem_ptr, BaseLog *base, SegmentLog *seg,
                              uint64_t ip, uint64_t rem) {
    if (rem == 0 && !(ip & 3) && !step_is_halt(ip)) {
        BatchLog *const batch = seg->batch;
        if (batch && !batch->stop_after_seg && batch->produced + 1 < batch->max_segments) {
            segment_batch_commit(s, base, seg, batch, ip, batch->seg_budget, 1, 1);
            s->pc = ip;
            *rem_ptr = batch->seg_budget;
            return 5;
        }
        s->pc = ip;
        *rem_ptr = 0;
        return 1;
    }
    s->pc = ip;
    *rem_ptr = rem;
    return 5;
}

static int step_try_nop(State *s, uint64_t *rem_ptr, BaseLog *base, SegmentLog *seg,
                        uint64_t ip, uint64_t rem) {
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
                return step_finish(s, rem_ptr, base, seg, ip, rem);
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
        return step_try_nop(s, rem_ptr, base, seg, ip, rem);
    }

    for (;;) {
        if (rem == 0) {
            BatchLog *const batch = seg->batch;
            if (batch && !batch->stop_after_seg && batch->produced + 1 < batch->max_segments
                && !(ip & 3) && !step_is_halt(ip)) {
                segment_batch_commit(s, base, seg, batch, ip, batch->seg_budget, 1, 1);
                rem = batch->seg_budget;
            } else {
                return step_finish(s, rem_ptr, base, seg, ip, 0);
            }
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
                return step_finish(s, rem_ptr, base, seg, ip, rem);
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
            return step_finish(s, rem_ptr, base, seg, taken ? target : fallthrough, rem);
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
            return step_finish(s, rem_ptr, base, seg, target, rem);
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
            return step_finish(s, rem_ptr, base, seg, next, rem);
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
                return step_finish(s, rem_ptr, base, seg, ip, rem);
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
            return step_finish(s, rem_ptr, base, seg, ip, rem);
        }
        ++pos;
    }
}
