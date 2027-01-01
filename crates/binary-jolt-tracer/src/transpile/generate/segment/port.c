#if defined(__AVX2__)
#include <immintrin.h>
#endif

SEGMENT_COLD_CALL
int jolt_segment_port_slow(BaseMemory *mem, uint64_t pc, uint64_t row,
                                  const uint64_t *bases, PortInput inputs[3],
                                  size_t *writer, uint64_t *post_out) {
    BaseLog *base = mem->log;
    SegmentLog *log = base->segment;
    SegmentPort sp = {0};
    if (log->batch) log->batch->stop_after_seg = 1;
    if (log->port(mem->ctx, log->scratch, pc, row, bases, &sp, &base->common.ram)) {
        return 1;
    }
    inputs[0] = sp.input[0];
    inputs[1] = sp.input[1];
    inputs[2] = sp.input[2];
    *writer = sp.writer;
    const size_t count = sp.input[sp.writer].len;
    __builtin_memcpy(post_out, sp.post, count * sizeof(uint64_t));
    return 0;
}

static inline void segment_copy_words(uint64_t *__restrict dst, const uint64_t *__restrict src,
                                      size_t len) {
    if (__builtin_expect(len == 4, 1)) {
        __builtin_memcpy(dst, src, 4 * sizeof(uint64_t));
    } else if (len == 25) {
        __builtin_memcpy(dst, src, 25 * sizeof(uint64_t));
    } else if (len == 17) {
        __builtin_memcpy(dst, src, 17 * sizeof(uint64_t));
    } else {
        __builtin_memcpy(dst, src, len * sizeof(uint64_t));
    }
}

int jolt_segment_port(BaseMemory *mem, uint64_t pc, uint64_t row,
                      const uint64_t *bases, unsigned call) {
    BaseLog *base = mem->log;
    SegmentLog *log = base->segment;
    PortInput inputs[3] = {{0}, {0}, {0}};
    size_t writer = 0;
    uint64_t io_buf[25];
#ifdef JOLT_COUNT_ONLY
    uint64_t post_out[25];
#else
    uint64_t *const post_out = log->post;
#endif
    const int fast = segment_fast_port(base, bases, call, inputs, &writer, post_out, io_buf);
    if (__builtin_expect(!fast, 0)) {
        if (jolt_segment_port_slow(mem, pc, row, bases, inputs, &writer, post_out)) {
            return 1;
        }
    }
    Census *census = log->census;
    const uint64_t lowest = base->lowest;
    for (size_t index = 0; index < 3; ++index) {
        const PortInput input = inputs[index];
        if (!input.len) continue;
        observe_ram(&base->common, input.address, input.address + 8 * (input.len - 1));
        const uint64_t first_word = (input.address - lowest) >> 3;
        const uint64_t last_word = first_word + input.len - 1;
        if (last_word > census->highest_word) census->highest_word = last_word;
        if (index != writer) {
#ifndef JOLT_COUNT_ONLY
            segment_copy_words(log->tape, input.words, input.len);
            log->tape += input.len;
#endif
            continue;
        }
#ifndef JOLT_COUNT_ONLY
        uint64_t *tape = log->tape;
#endif
        const uint64_t *pre = input.words;
#ifndef JOLT_COUNT_ONLY
        for (uint64_t page = first_word >> SCOUT_PAGE_WORD_SHIFT;
             page <= last_word >> SCOUT_PAGE_WORD_SHIFT; ++page) {
            log->dirty_marks[page] = 1;
        }
#endif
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
#ifndef JOLT_COUNT_ONLY
                _mm256_storeu_si256((__m256i *)(tape + lane), vpre);
#endif
                const unsigned pre_z = (unsigned)_mm256_movemask_pd(
                    _mm256_castsi256_pd(_mm256_cmpeq_epi64(vpre, zero)));
                const unsigned post_z = (unsigned)_mm256_movemask_pd(
                    _mm256_castsi256_pd(_mm256_cmpeq_epi64(vpost, zero)));
                delta += (int64_t)__builtin_popcount(pre_z) - (int64_t)__builtin_popcount(post_z);
            }
            for (; lane < input.len; ++lane) {
                const uint64_t before = pre[lane];
                const uint64_t after = post_out[lane];
#ifndef JOLT_COUNT_ONLY
                tape[lane] = before;
#endif
                delta += (int64_t)(after != 0) - (int64_t)(before != 0);
            }
#else
            for (size_t lane = 0; lane < input.len; ++lane) {
                const uint64_t before = pre[lane];
                const uint64_t after = post_out[lane];
#ifndef JOLT_COUNT_ONLY
                tape[lane] = before;
#endif
                delta += (int64_t)(after != 0) - (int64_t)(before != 0);
            }
#endif
            if (delta) census->nonzero_delta[first_width] += delta;
        } else {
            for (size_t lane = 0; lane < input.len; ++lane) {
                const uint64_t word = first_word + lane;
                const uint64_t before = pre[lane];
                const uint64_t after = post_out[lane];
#ifndef JOLT_COUNT_ONLY
                tape[lane] = before;
#endif
                if (__builtin_expect((before == 0) != (after == 0), 0)) {
                    const unsigned width = word ? 64 - __builtin_clzll(word) : 0;
                    census->nonzero_delta[width] += (after != 0) ? 1 : -1;
                }
            }
        }
#ifndef JOLT_COUNT_ONLY
        log->tape = tape + input.len;
#endif
    }
    if (__builtin_expect(fast, 1)) {
        const PortInput output = inputs[writer];
        segment_copy_words(base->common.ram + ((output.address - BASE_RAM_START) >> 3),
                           post_out, output.len);
    }
#ifndef JOLT_COUNT_ONLY
    const uint64_t count = inputs[writer].len;
    *log->ports++ = (PortRecord){row, log->post_origin + (uint64_t)(post_out - log->post_start), count};
    log->post = post_out + count;
#endif
    ++census->ports;
    return 0;
}
