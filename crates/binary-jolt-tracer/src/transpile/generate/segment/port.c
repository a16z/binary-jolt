static inline void segment_port_mark_dirty(SegmentLog *log, uint64_t page) {
    const uint64_t mask = UINT64_C(1) << (page & 63);
    uint64_t *bits = log->dirty_bits + (page >> 6);
    if (__builtin_expect(!(*bits & mask), 0)) {
        *bits |= mask;
        *log->dirty_pages++ = page;
    }
}

int jolt_segment_port(BaseMemory *mem, uint64_t pc, uint64_t row,
                      const uint64_t *bases, unsigned call) {
    BaseLog *base = mem->log;
    SegmentLog *log = base->segment;
    SegmentPort port;
    port.input[0] = (PortInput){0};
    port.input[1] = (PortInput){0};
    port.input[2] = (PortInput){0};
    const int fast = segment_fast_port(&base->common, bases, call, &port);
    if (!fast && log->port(mem->ctx, log->scratch, pc, row, bases, &port, &base->common.ram)) {
        return 1;
    }
    Census *census = log->census;
    const uint64_t lowest = base->lowest;
    for (size_t index = 0; index < 3; ++index) {
        const PortInput input = port.input[index];
        if (!input.len) continue;
        observe_ram(&base->common, input.address, input.address + 8 * (input.len - 1));
        const uint64_t first_word = (input.address - lowest) >> 3;
        const uint64_t last_word = first_word + input.len - 1;
        if (last_word > census->highest_word) census->highest_word = last_word;
        if (index != port.writer) {
            __builtin_memcpy(log->tape, input.words, input.len * sizeof(uint64_t));
            log->tape += input.len;
            continue;
        }
        const uint64_t page_words = SCOUT_PAGE_BYTES / sizeof(uint64_t);
        const uint64_t first_page = first_word / page_words;
        const uint64_t last_page = last_word / page_words;
        for (uint64_t page = first_page; page <= last_page; ++page) {
            segment_port_mark_dirty(log, page);
        }
        uint64_t *tape = log->tape;
        Undo *undo = log->undo;
        const size_t tape_idx = (size_t)(tape - log->tape_start);
        const uint64_t *pre = input.words;
        const uint64_t *post = port.post;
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
    if (fast) {
        const PortInput output = port.input[port.writer];
        __builtin_memcpy(base->common.ram + (output.address - BASE_RAM_START) / 8,
                         port.post, output.len * sizeof(uint64_t));
    }
    const uint64_t count = port.input[port.writer].len;
    *log->ports++ = (PortRecord){row, log->post_origin + (uint64_t)(log->post - log->post_start), count};
    __builtin_memcpy(log->post, port.post, count * sizeof(uint64_t));
    log->post += count;
    ++census->ports;
    return 0;
}
