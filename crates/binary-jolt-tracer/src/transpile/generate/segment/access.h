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
    uint64_t *tape;
    Undo *undo;
    PortRecord *ports;
    uint64_t *post, *dirty_pages, *dirty_bits, *counts;
    Census *census;
    CallCounts *calls;
    uint64_t post_origin;
    const uint64_t *tape_start, *post_start;
    int (*port)(void*,void*,uint64_t,size_t,const uint64_t*,SegmentPort*,uint64_t**);
    void *scratch;
} SegmentLog;

_Static_assert(sizeof(Census)==568 && sizeof(SegmentLog)==112 &&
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
        const uint64_t page = word >> SCOUT_PAGE_WORD_SHIFT;
        const uint64_t mask = UINT64_C(1) << (page & 63);
        uint64_t *bits = log->dirty_bits + (page >> 6);
        if (__builtin_expect(!(*bits & mask), 0)) {
            *bits |= mask;
            *log->dirty_pages++ = page;
        }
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

SEGMENT_COLD_CALL
int jolt_segment_access_cold(BaseMemory*,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t*);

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

#define SEGMENT_ACCESS(W, SIGNED, STORE, SITE, A, B, IMM, PC, META) do { \
    const uint64_t _ea = (A) + (IMM); \
    const uint64_t _boff = (STORE) ? (_ea - store_lo) : (_ea - BASE_RAM_START); \
    const uint64_t _bspan = (STORE) ? store_span : ram_span; \
    const int _bad = ((W) == 1) ? 0 \
        : BASE_MISALIGNED ? ((_ea & 7) > (8 - (W))) \
        : ((_ea & ((W) - 1)) != 0); \
    if (__builtin_expect(_boff >= _bspan || _bad, 0)) { \
        segment->tape = tape; \
        segment->undo = undo; \
        segment->dirty_pages = dirty_pages; \
        const int _rc = jolt_segment_access_cold( \
            &base_mem, (SITE), (A), (B), (IMM), budget - rem, (META), &m.loaded); \
        ram = node->ram; \
        tape = segment->tape; \
        undo = segment->undo; \
        dirty_pages = segment->dirty_pages; \
        if (__builtin_expect(_rc != 0, 0)) { ip = (PC); RETURN(BASE_ACCESS_ERROR); } \
    } else { \
        const uint64_t _idx = (_ea - BASE_RAM_START) >> 3; \
        uint64_t *const _slot = ram + _idx; \
        const uint64_t _pre = *_slot; \
        const size_t _tidx = (size_t)(tape - tape_start); \
        *tape++ = _pre; \
        if (_idx < fast_min_idx) fast_min_idx = _idx; \
        if (_idx > fast_max_idx) fast_max_idx = _idx; \
        if (STORE) { \
            uint64_t _post; \
            if ((W) == 8) { \
                _post = (B); \
            } else { \
                const unsigned _shift = (unsigned)(_ea & 7) * 8; \
                const uint64_t _mask = UINT64_MAX >> (64 - (W) * 8); \
                _post = (_pre & ~(_mask << _shift)) | (((B) & _mask) << _shift); \
            } \
            *_slot = _post; \
            const uint64_t _word = _idx + ram_word_bias; \
            *undo++ = (Undo){_word, _tidx}; \
            const uint64_t _page = _word >> SCOUT_PAGE_WORD_SHIFT; \
            if (__builtin_expect(_page != last_dirty_page, 0)) { \
                last_dirty_page = _page; \
                const uint64_t _pmask = UINT64_C(1) << (_page & 63); \
                uint64_t *const _pbits = dirty_bits + (_page >> 6); \
                if (__builtin_expect(!(*_pbits & _pmask), 0)) { \
                    *_pbits |= _pmask; \
                    *dirty_pages++ = _page; \
                } \
            } \
            if (__builtin_expect((_pre == 0) != (_post == 0), 0)) { \
                const unsigned _nzw = _word ? 64 - __builtin_clzll(_word) : 0; \
                census->nonzero_delta[_nzw] += (_post != 0) ? 1 : -1; \
            } \
        } else { \
            m.loaded = segment_extract_load(_pre, (unsigned)(_ea & 7) * 8, (W), (SIGNED)); \
        } \
        if ((unsigned)(META) != NO_DOMAIN) { \
            ++counts[(unsigned)(META)]; \
        } \
    } \
} while (0)

__attribute__((visibility("hidden")))
int jolt_segment_port(BaseMemory*,uint64_t,uint64_t,const uint64_t*,unsigned);

static inline int segment_port_ram(NodeLog *node, uint64_t address, size_t words, int store) {
    return !(address & 7) && address >= (store ? node->store_floor : BASE_RAM_START) &&
           address <= node->ram_end && 8 * words <= node->ram_end - address;
}
