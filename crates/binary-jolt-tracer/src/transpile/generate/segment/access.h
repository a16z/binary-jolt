typedef struct {
    uint64_t rows, ports, straddles, tape_words, highest_word, record_start;
    int64_t nonzero_delta[65];
} Census;
typedef struct { uint64_t word; size_t tape_index; } Undo;
typedef struct { uint64_t cycle, post_start, post_count; } PortRecord;
typedef struct { uint64_t address; const uint64_t *words; size_t len; } PortInput;
typedef struct { PortInput input[3]; size_t writer; uint64_t post[25]; } SegmentPort;

typedef struct { uint64_t keccak[4], bigint; } CallCounts;
typedef struct SegmentLog {
    uint64_t obs_min, obs_span;
    uint64_t store_fast_min, store_fast_span;
    int64_t obs_max;
    uint64_t *tape;
    Undo *undo;
    uint64_t loaded;
    uint64_t ram_words, store_min_idx, store_words, ram_word_bias;
    uint64_t *tape_start;
    uint64_t *counts;
    Census *census;
    CallCounts *calls;
    PortRecord *ports;
    uint64_t *post, *dirty_pages, *dirty_bits;
    uint64_t post_origin;
    const uint64_t *post_start;
    int (*port)(void*,void*,uint64_t,size_t,const uint64_t*,SegmentPort*,uint64_t**);
    void *scratch;
} SegmentLog;

typedef struct {
    uint64_t ram_words;
    uint64_t store_min_idx;
    uint64_t store_words;
    uint64_t ram_word_bias;
    uint64_t *tape_start;
    uint64_t *counts;
    int64_t *nonzero_delta;
    uint64_t source_end;
    SegmentLog *seg;
    BaseMemory *mem;
} SegmentRO;

_Static_assert(sizeof(Census)==568 && sizeof(SegmentLog)==192 &&
               sizeof(SegmentPort)==280 && sizeof(Undo)==16 &&
               sizeof(PortRecord)==24, "native segment ABI");

static inline void segment_count(SegmentLog *log, unsigned domain) {
    if (domain != NO_DOMAIN) ++log->counts[domain];
}

static inline void segment_word(BaseLog *base, uint64_t address, uint64_t before,
                                uint64_t after, int store) {
    SegmentLog *log = base->segment;
    const uint64_t word = (address - base->lowest) >> 3;
    Census *census = log->census;
    if (word > census->highest_word) census->highest_word = word;
    if (store) {
        *log->undo++ = (Undo){word, (uint64_t)(log->tape - log->tape_start)};
        if (__builtin_expect((before == 0) != (after == 0), 0)) {
            const unsigned width = word ? 64 - __builtin_clzll(word) : 0;
            census->nonzero_delta[width] += (after != 0) ? 1 : -1;
        }
    }
    *log->tape++ = before;
}

#if defined(__clang__) && defined(__x86_64__) && __has_attribute(preserve_most)
#define SEGMENT_COLD_CALL __attribute__((visibility("hidden"), cold, noinline, preserve_most))
#else
#define SEGMENT_COLD_CALL __attribute__((visibility("hidden"), cold, noinline))
#endif

#if defined(__clang__) && __has_attribute(minsize)
#define SEGMENT_STEP_FN static __attribute__((cold, noinline, minsize))
#else
#define SEGMENT_STEP_FN static __attribute__((cold, noinline))
#endif

#if defined(__clang__) && __has_attribute(noescape)
#define JOLT_NOESCAPE __attribute__((noescape))
#else
#define JOLT_NOESCAPE
#endif

#if defined(__clang__) && __has_attribute(musttail)
#define JOLT_MUSTTAIL 1
#define JOLT_SEG_TAIL(fn, s, rem, ip, ro, ram, tape_idx) \
    __attribute__((musttail)) return (fn)((s), (rem), (ip), (ro), (ram), (tape_idx))
#else
#define JOLT_MUSTTAIL 0
#endif

SEGMENT_COLD_CALL
int jolt_segment_access_cold(BaseMemory*,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t*);
SEGMENT_COLD_CALL
void jolt_segment_observe_cold(BaseMemory*,uint64_t);
SEGMENT_COLD_CALL
void jolt_segment_nz_cold(int64_t*,uint64_t,uint64_t);

static inline void segment_refresh_bounds(BaseLog *base) {
    const NodeLog *const node = &base->common;
    SegmentLog *const seg = base->segment;
    const uint64_t ram_end = BASE_RAM_START + (seg->ram_words << 3);
    if (node->min_address >= ram_end) {
        seg->obs_min = 0;
        seg->obs_span = 0;
        seg->store_fast_min = 0;
        seg->store_fast_span = 0;
        return;
    }
    const uint64_t lo = (node->min_address <= BASE_RAM_START)
        ? 0
        : ((node->min_address - BASE_RAM_START + 7) >> 3);
    seg->obs_min = lo;
    seg->obs_span = seg->ram_words - lo;
    const uint64_t s_lo = lo > seg->store_min_idx ? lo : seg->store_min_idx;
    const uint64_t s_end = seg->store_min_idx + seg->store_words;
    if (s_lo < s_end) {
        seg->store_fast_min = s_lo;
        seg->store_fast_span = s_end - s_lo;
    } else {
        seg->store_fast_min = 0;
        seg->store_fast_span = 0;
    }
}

static inline __attribute__((always_inline))
uint64_t segment_extract_load(uint64_t pre, unsigned shift, unsigned width, int is_signed) {
    if (width == 8) return pre;
    const uint64_t shifted = pre >> shift;
    if (width == 4) {
        return is_signed ? (uint64_t)(int64_t)(int32_t)shifted : (uint64_t)(uint32_t)shifted;
    }
    if (width == 2) {
        return is_signed ? (uint64_t)(int64_t)(int16_t)shifted : (uint64_t)(uint16_t)shifted;
    }
    return is_signed ? (uint64_t)(int64_t)(int8_t)shifted : (uint64_t)(uint8_t)shifted;
}

#define SEGMENT_ADDR(W, A, IMM) \
    const uint64_t _off = (A) + ((IMM) - BASE_RAM_START); \
    uint64_t _idx; \
    int _bad = 0; \
    if ((W) == 8) { \
        _idx = (_off >> 3) | (_off << 61); \
    } else { \
        _bad = ((W) == 1) ? 0 \
            : BASE_MISALIGNED ? ((_off & 7) > (8 - (W))) \
            : ((_off & ((W) - 1)) != 0); \
        _idx = _off >> 3; \
    }

#define SEGMENT_LOAD(W, SIGNED, SITE, A, IMM, PC, META, ROW_OFF) do { \
    SEGMENT_ADDR((W), (A), (IMM)) \
    if (__builtin_expect((_idx - seg->obs_min >= seg->obs_span) | _bad, 0)) { \
        if (__builtin_expect(!_bad && _idx < ro->ram_words, 1)) { \
            jolt_segment_observe_cold(ro->mem, _idx); \
        } else { \
            seg->tape = tape_start + tape_idx; \
            const int _rc = jolt_segment_access_cold( \
                ro->mem, (SITE), (A), UINT64_C(0), (IMM), (ro->source_end - rem) + (ROW_OFF), (META), &seg->loaded); \
            ram = ro->mem->log->common.ram; \
            tape_idx = (size_t)(seg->tape - tape_start); \
            if (__builtin_expect(_rc != 0, 0)) { rem -= (ROW_OFF); ip = (PC); RETURN(BASE_ACCESS_ERROR); } \
            loaded = seg->loaded; \
            break; \
        } \
    } \
    if ((int64_t)_idx > obs_max) obs_max = (int64_t)_idx; \
    const uint64_t _pre = ram[_idx]; \
    tape_start[tape_idx++] = _pre; \
    loaded = segment_extract_load(_pre, (unsigned)(_off & 7) * 8, (W), (SIGNED)); \
    if ((unsigned)(META) != NO_DOMAIN) { \
        ++counts[(unsigned)(META)]; \
    } \
} while (0)

#define SEGMENT_STORE(W, SITE, A, B, IMM, PC, META, ROW_OFF) do { \
    SEGMENT_ADDR((W), (A), (IMM)) \
    if (__builtin_expect((_idx - seg->store_fast_min >= seg->store_fast_span) | _bad, 0)) { \
        if (__builtin_expect(!_bad && (_idx - ro->store_min_idx < ro->store_words), 1)) { \
            jolt_segment_observe_cold(ro->mem, _idx); \
        } else { \
            seg->tape = tape_start + tape_idx; \
            seg->undo = undo; \
            const int _rc = jolt_segment_access_cold( \
                ro->mem, (SITE), (A), (B), (IMM), (ro->source_end - rem) + (ROW_OFF), (META), &seg->loaded); \
            ram = ro->mem->log->common.ram; \
            tape_idx = (size_t)(seg->tape - tape_start); \
            undo = seg->undo; \
            if (__builtin_expect(_rc != 0, 0)) { rem -= (ROW_OFF); ip = (PC); RETURN(BASE_ACCESS_ERROR); } \
            break; \
        } \
    } \
    if ((int64_t)_idx > obs_max) obs_max = (int64_t)_idx; \
    uint64_t *const _slot = ram + _idx; \
    const uint64_t _pre = *_slot; \
    uint64_t _post; \
    if ((W) == 8) { \
        _post = (B); \
    } else { \
        const unsigned _shift = (unsigned)(_off & 7) * 8; \
        const uint64_t _mask = UINT64_MAX >> (64 - (W) * 8); \
        _post = (_pre & ~(_mask << _shift)) | (((B) & _mask) << _shift); \
    } \
    *_slot = _post; \
    const uint64_t _word = _idx + ro->ram_word_bias; \
    const size_t _tidx = tape_idx++; \
    tape_start[_tidx] = _pre; \
    *undo++ = (Undo){_word, _tidx}; \
    if (__builtin_expect((_pre == 0) != (_post == 0), 0)) { \
        jolt_segment_nz_cold(ro->nonzero_delta, _word, _post); \
    } \
    if ((unsigned)(META) != NO_DOMAIN) { \
        ++counts[(unsigned)(META)]; \
    } \
} while (0)

__attribute__((visibility("hidden")))
int jolt_segment_port(BaseMemory*,uint64_t,uint64_t,const uint64_t*,unsigned);

static inline int segment_port_ram(NodeLog *node, uint64_t address, size_t words, int store) {
    return !(address & 7) && address >= (store ? node->store_floor : BASE_RAM_START) &&
           address <= node->ram_end && 8 * words <= node->ram_end - address;
}
