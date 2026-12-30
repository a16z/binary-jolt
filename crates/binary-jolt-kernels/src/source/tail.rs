//! The fold and deferred lift each specify the words, digit columns and
//! optional bytecode index that must be constant before skipping a suffix.

use super::{encode_digit, CycleSource, ValidatedTrace};
use rayon::prelude::*;

impl<S: CycleSource> ValidatedTrace<S> {
    pub(crate) fn router_suffix(&self, words: &[usize], columns: usize, bytecode: bool) -> usize {
        const TILE: usize = 256;
        let source = self.source();
        let cycles = source.cycles();
        if cycles < 128 {
            return cycles;
        }
        let last = cycles - 1;
        let row = bytecode.then(|| source.bytecode_index(last));
        let last_words: Vec<_> = words
            .iter()
            .map(|&w| (w, source.trace_word(w, last)))
            .collect();
        let digit = |c, i| encode_digit(source.digit(c, i));
        let last_digits: Vec<_> = (0..columns).map(|c| digit(c, last)).collect();
        let same = |i| {
            last_words
                .iter()
                .all(|&(w, x)| source.trace_word(w, i) == x)
                && row.is_none_or(|r| source.bytecode_index(i) == r)
                && last_digits
                    .iter()
                    .enumerate()
                    .all(|(c, &x)| digit(c, i) == x)
        };
        if !same(last - 1) {
            return cycles;
        }

        let mismatch = |digits: &mut Vec<u16>, tile: usize| {
            let start = tile * TILE;
            let end = (start + TILE).min(cycles);
            let mut raw = [0u64; TILE];
            let block = &mut raw[..end - start];
            for &(w, last) in &last_words {
                source.trace_word_block(w, start, block);
                if block.iter().any(|&x| x != last) {
                    return true;
                }
            }
            if row.is_some_and(|r| (start..end).any(|i| source.bytecode_index(i) != r)) {
                return true;
            }
            if columns == 0 {
                return false;
            }
            digits.resize((end - start) * columns, 0);
            if columns == source.digit_columns() {
                source.digits(start..end, digits);
            } else {
                source.digits_prefix(start..end, columns, digits);
            }
            digits
                .chunks_exact(columns)
                .any(|x| x != last_digits.as_slice())
        };
        let tile = (0..cycles.div_ceil(TILE))
            .into_par_iter()
            .map_init(Vec::new, |buf, i| mismatch(buf, i).then_some(i))
            .find_map_last(|x| x);
        let start = tile.map_or(0, |i| {
            let from = i * TILE;
            let end = (from + TILE).min(cycles);
            (from..end).rev().find(|&j| !same(j)).map_or(end, |j| j + 1)
        });
        if cycles - start < 64 {
            cycles
        } else {
            start
        }
    }
}
