static inline void segment_commit_port(BaseLog *base, uint64_t row,
                                       const PortInput inputs[3], size_t writer,
                                       uint64_t *__restrict post, int write_ram) {
    SegmentLog *const log = base->segment;
    Census *const census = log->census;
    const uint64_t lowest = base->lowest;
    for (size_t index = 0; index < 3; ++index) {
        const PortInput input = inputs[index];
        if (!input.len) continue;
        observe_ram(&base->common, input.address, input.address + 8 * (input.len - 1));
        const uint64_t first_word = (input.address - lowest) >> 3;
        const uint64_t last_word = first_word + input.len - 1;
        if (last_word > census->highest_word) census->highest_word = last_word;
        if (index != writer) {
            __builtin_memcpy(log->tape, input.words, input.len * sizeof(uint64_t));
            log->tape += input.len;
            continue;
        }
        uint64_t *__restrict tape = log->tape;
        Undo *__restrict undo = log->undo;
        const size_t tape_idx = (size_t)(tape - log->tape_start);
        const uint64_t *__restrict pre = input.words;
        const unsigned first_width = first_word ? 64 - __builtin_clzll(first_word) : 0;
        const unsigned last_width = last_word ? 64 - __builtin_clzll(last_word) : 0;
        if (__builtin_expect(first_width == last_width, 1)) {
            int64_t delta = 0;
            for (size_t lane = 0; lane < input.len; ++lane) {
                const uint64_t before = pre[lane];
                const uint64_t after = post[lane];
                undo[lane] = (Undo){first_word + lane, tape_idx + lane};
                tape[lane] = before;
                delta += (int64_t)(after != 0) - (int64_t)(before != 0);
            }
            if (delta) census->nonzero_delta[first_width] += delta;
        } else {
            for (size_t lane = 0; lane < input.len; ++lane) {
                const uint64_t word = first_word + lane;
                const uint64_t before = pre[lane];
                const uint64_t after = post[lane];
                undo[lane] = (Undo){word, tape_idx + lane};
                tape[lane] = before;
                if (__builtin_expect((before == 0) != (after == 0), 0)) {
                    const unsigned width = word ? 64 - __builtin_clzll(word) : 0;
                    census->nonzero_delta[width] += (after != 0) ? 1 : -1;
                }
            }
        }
        log->tape = tape + input.len;
        log->undo = undo + input.len;
    }
    const PortInput output = inputs[writer];
    if (write_ram) {
        __builtin_memcpy(base->common.ram + (output.address - BASE_RAM_START) / 8,
                         post, output.len * sizeof(uint64_t));
    }
    *log->ports++ = (PortRecord){row, log->post_origin + (uint64_t)(post - log->post_start), output.len};
    log->post = post + output.len;
    ++census->ports;
}

static __attribute__((cold, noinline))
int jolt_segment_port_slow(BaseMemory *mem, uint64_t pc, uint64_t row, const uint64_t *bases) {
    BaseLog *const base = mem->log;
    SegmentLog *const log = base->segment;
    SegmentPort port = {0};
    if (log->port(mem->ctx, log->scratch, pc, row, bases, &port, &base->common.ram)) {
        return 1;
    }
    const size_t count = port.input[port.writer].len;
    uint64_t *const post = log->post;
    __builtin_memcpy(post, port.post, count * sizeof(uint64_t));
    segment_commit_port(base, row, port.input, port.writer, post, 0);
    segment_refresh_bounds(base);
    return 0;
}

int jolt_segment_port(BaseMemory *mem, uint64_t pc, uint64_t row,
                      const uint64_t *bases, unsigned call) {
    BaseLog *const base = mem->log;
    SegmentLog *const log = base->segment;
    PortInput inputs[3] = {{0}, {0}, {0}};
    size_t writer = 0;
    uint64_t *const post = log->post;
    if (__builtin_expect(!segment_fast_port(&base->common, bases, call, inputs, &writer, post), 0)) {
        return jolt_segment_port_slow(mem, pc, row, bases);
    }
    const uint64_t old_min = base->common.min_address;
    segment_commit_port(base, row, inputs, writer, post, 1);
    if (__builtin_expect(base->common.min_address < old_min, 0)) {
        segment_refresh_bounds(base);
    }
    return 0;
}
