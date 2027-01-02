//! Stack buffers of RAM words that the calls read and write.

/// A buffer of `words` RAM words at `ptr`.
#[derive(Clone, Copy)]
pub struct Buf {
    ptr: *mut u64,
    words: usize,
}

impl Buf {
    pub(crate) fn of<const W: usize>(buffer: *mut [u64; W]) -> Self {
        Self {
            ptr: buffer.cast(),
            words: W,
        }
    }

    #[inline(always)]
    pub(crate) fn at(self, word: usize) -> *mut u64 {
        debug_assert!(word < self.words);
        self.ptr.wrapping_add(word)
    }

    /// The address of byte `byte`.
    #[cfg(feature = "projected-calls")]
    #[inline(always)]
    pub(crate) fn byte_at(self, byte: usize) -> *mut u8 {
        debug_assert!(byte < 8 * self.words);
        self.ptr.cast::<u8>().wrapping_add(byte)
    }

    #[inline(always)]
    pub(crate) fn put(self, word: usize, value: u64) {
        debug_assert!(word < self.words);
        // SAFETY: `word` is inside the buffer; volatile keeps runs of stores from becoming `memset`.
        unsafe { self.ptr.add(word).write_volatile(value) }
    }

    /// Stores the four bytes of `value` at the 4-aligned byte `byte`.
    #[cfg(feature = "projected-calls")]
    #[inline(always)]
    pub(crate) fn put_u32(self, byte: usize, value: u32) {
        debug_assert!(byte.is_multiple_of(4) && byte < 8 * self.words);
        // SAFETY: `byte` is 4-aligned and inside the buffer.
        unsafe {
            self.ptr
                .cast::<u8>()
                .add(byte)
                .cast::<u32>()
                .write_volatile(value)
        }
    }

    #[inline(always)]
    pub(crate) fn put_byte(self, byte: usize, value: u8) {
        debug_assert!(byte < 8 * self.words);
        // SAFETY: `byte` is inside the buffer.
        unsafe { self.ptr.cast::<u8>().add(byte).write_volatile(value) }
    }

    #[inline(always)]
    pub(crate) fn byte(self, byte: usize) -> u8 {
        debug_assert!(byte < 8 * self.words);
        // SAFETY: `byte` is inside the buffer, which the call that wrote it initialized.
        unsafe { self.ptr.cast::<u8>().add(byte).read() }
    }

    #[inline(always)]
    pub(crate) fn word(self, word: usize) -> u64 {
        debug_assert!(word < self.words);
        // SAFETY: as for `byte`.
        unsafe { self.ptr.add(word).read() }
    }
}

/// A zero Keccak state, the source of the copy that starts a multi-block hash.
#[cfg(feature = "projected-calls")]
pub(crate) static ZERO: [u64; 25] = [0; 25];

/// Copies the 20 bytes at the 4-aligned `from` to the 4-aligned `to`, four at a time: the copy call moves whole words
/// only.
#[cfg(feature = "projected-calls")]
#[inline(always)]
pub(crate) fn move20(from: *const u8, to: *mut u8) {
    for k in 0..5 {
        // SAFETY: the caller passes 4-aligned ranges of 20 bytes.
        unsafe {
            to.add(4 * k)
                .cast::<u32>()
                .write_volatile(from.add(4 * k).cast::<u32>().read_volatile())
        };
    }
}

/// Copies `W` words from `a` to `d`, reading them all first.
#[cfg(not(feature = "projected-calls"))]
#[inline(always)]
pub(crate) fn copy<const W: usize>(a: *const u64, d: *mut u64) {
    // SAFETY: the caller passes `W` readable words at `a` and `W` writable words at `d`.
    unsafe {
        let words: [u64; W] = core::array::from_fn(|k| a.add(k).read());
        for (k, word) in words.into_iter().enumerate() {
            d.add(k).write_volatile(word);
        }
    }
}
