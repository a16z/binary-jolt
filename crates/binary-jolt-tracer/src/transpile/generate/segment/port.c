#if defined(__AVX2__)
#include <immintrin.h>
#endif

static inline __attribute__((always_inline))
void segment_record_input(BaseLog *base, PortInput input, uint64_t *tape, const uint64_t *post_out) {
    SegmentLog *log = base->segment;
    Census *census = log->census;
    const uint64_t lowest = base->lowest;
    observe_ram(&base->common, input.address, input.address + 8 * (input.len - 1));
    const uint64_t first_word = (input.address - lowest) >> 3;
    const uint64_t last_word = first_word + input.len - 1;
    if (last_word > census->highest_word) census->highest_word = last_word;
    if (!post_out) {
        __builtin_memcpy(tape, input.words, input.len * sizeof(uint64_t));
        return;
    }
    const uint64_t *pre = input.words;
    for (uint64_t page = first_word >> SCOUT_PAGE_WORD_SHIFT;
         page <= last_word >> SCOUT_PAGE_WORD_SHIFT; ++page) {
        log->dirty_marks[page] = 1;
    }
    const unsigned first_width = first_word ? 64 - __builtin_clzll(first_word) : 0;
    const unsigned last_width = last_word ? 64 - __builtin_clzll(last_word) : 0;
    if (__builtin_expect(first_width == last_width, 1)) {
        int64_t delta = 0;
#if defined(__AVX2__)
        const __m256i zero = _mm256_setzero_si256();
        size_t lane = 0;
        for (; lane + 4 <= input.len; lane += 4) {
            const __m256i vpre = _mm256_loadu_si256((const __m256i *)(pre + lane));
            const __m256i vpost = _mm256_loadu_si256((const __m256i *)(post_out + lane));
            _mm256_storeu_si256((__m256i *)(tape + lane), vpre);
            const unsigned pre_z = (unsigned)_mm256_movemask_pd(
                _mm256_castsi256_pd(_mm256_cmpeq_epi64(vpre, zero)));
            const unsigned post_z = (unsigned)_mm256_movemask_pd(
                _mm256_castsi256_pd(_mm256_cmpeq_epi64(vpost, zero)));
            delta += (int64_t)__builtin_popcount(pre_z) - (int64_t)__builtin_popcount(post_z);
        }
        for (; lane < input.len; ++lane) {
            const uint64_t before = pre[lane];
            const uint64_t after = post_out[lane];
            tape[lane] = before;
            delta += (int64_t)(after != 0) - (int64_t)(before != 0);
        }
#else
        for (size_t lane = 0; lane < input.len; ++lane) {
            const uint64_t before = pre[lane];
            const uint64_t after = post_out[lane];
            tape[lane] = before;
            delta += (int64_t)(after != 0) - (int64_t)(before != 0);
        }
#endif
        if (delta) census->nonzero_delta[first_width] += delta;
    } else {
        for (size_t lane = 0; lane < input.len; ++lane) {
            const uint64_t word = first_word + lane;
            const uint64_t before = pre[lane];
            const uint64_t after = post_out[lane];
            tape[lane] = before;
            if (__builtin_expect((before == 0) != (after == 0), 0)) {
                const unsigned width = word ? 64 - __builtin_clzll(word) : 0;
                census->nonzero_delta[width] += (after != 0) ? 1 : -1;
            }
        }
    }
}

static inline void segment_finish_port(SegmentLog *log, uint64_t row, size_t words, size_t count) {
    *log->ports++ = (PortRecord){row, log->post_origin + (uint64_t)(log->post - log->post_start), count};
    log->tape += words;
    log->post += count;
    ++log->census->ports;
}

SEGMENT_COLD_CALL
int jolt_segment_port_slow(BaseMemory *mem, uint64_t pc, uint64_t row, const uint64_t *bases) {
    BaseLog *base = mem->log;
    SegmentLog *log = base->segment;
    SegmentPort sp = {0};
    if (log->batch) log->batch->stop_after_seg = 1;
    if (log->port(mem->ctx, log->scratch, pc, row, bases, &sp, &base->common.ram)) {
        return 1;
    }
    const size_t count = sp.input[sp.writer].len;
    __builtin_memcpy(log->post, sp.post, count * sizeof(uint64_t));
    size_t words = 0;
    for (size_t index = 0; index < 3; ++index) {
        const PortInput input = sp.input[index];
        if (!input.len) continue;
        segment_record_input(base, input, log->tape + words, index == sp.writer ? log->post : NULL);
        words += input.len;
    }
    segment_finish_port(log, row, words, count);
    return 0;
}
