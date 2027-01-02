use std::{
    ffi::{c_int, c_void},
    fs::DirBuilder,
    num::NonZeroU64,
    os::unix::fs::DirBuilderExt,
    path::{self, Path, PathBuf},
    ptr::{null, null_mut},
    sync::Arc,
};

use binary_jolt_arith::Bytecode;
use binary_jolt_isa::{DecodeMode, PortCall, PortWords, SourceExecutionError, SourceTraceError};
use common::{constants::RAM_START_ADDRESS, protected_words::ProtectedWords};
use jolt_program::execution::TraceInputs;

use super::NativeBaseLog;
use crate::{
    segment::{
        CallCounts, Census, Checkpoint, DirtyPages, PortRecord, RecordDomains, Scout, Segment,
        SegmentData, SegmentError, TerminalEffect,
    },
    source_trace::{ram::RamWords, SourceCpu, SourceExecution},
    transpile::{
        base_packets::{
            has_segments,
            segment_cache::{
                segment_optimization, sha256_file_hex, verify_prebuilt_dir, write_manifest_atomic,
                PrebuiltScoutManifest, PREBUILT_OBJECT_FILE,
            },
            segment_key,
        },
        compile::compile_flags,
        loaded::checked_device,
        CaptureAbi, CaptureBuild, CompileTimings, Context, NativeBasePlan, NativeStop,
        Optimization, TranspileError, TranspiledProgram,
    },
    BinaryJoltProgram,
};

const MAX_PORT_WORDS: usize = 25;

pub(crate) enum NativeOutcome {
    Finished,
    Budget,
    Error(SourceTraceError),
}

#[derive(Clone, Copy)]
pub enum NativeSegmentOptimization {
    O1,
    O2,
    O3,
}

#[derive(Clone, Copy)]
pub struct NativeSegmentOptions<'a> {
    pub optimization: NativeSegmentOptimization,
    pub native_tuning: bool,
    /// Guest PCs from an earlier profile. Other regions share the RAM access helper.
    pub hot_pcs: &'a [u64],
}

impl Default for NativeSegmentOptions<'_> {
    fn default() -> Self {
        Self {
            optimization: NativeSegmentOptimization::O2,
            native_tuning: cfg!(target_arch = "aarch64"),
            hot_pcs: &[],
        }
    }
}

/// Output metadata from building a prebuilt native scout directory.
#[derive(Clone, Debug)]
pub struct PrebuiltScoutArtifact {
    pub directory: PathBuf,
    pub manifest_path: PathBuf,
    pub object_path: PathBuf,
    pub object_bytes: u64,
    pub manifest: PrebuiltScoutManifest,
    pub timings: CompileTimings,
}

/// A compiled scout bound to an ELF and its source and census classifications.
#[derive(Clone)]
pub struct NativeSegmentProgram {
    program: BinaryJoltProgram,
    native: Arc<TranspiledProgram>,
    timings: CompileTimings,
    lowest: u64,
    domains: usize,
    words_per_row: usize,
}

impl NativeSegmentProgram {
    /// Returns the compiler flags used to build a sharded native segment object.
    pub fn compile_flags_for(options: NativeSegmentOptions<'_>) -> Vec<&'static str> {
        let optimization = segment_optimization(options.optimization);
        let mut flags: Vec<&'static str> = compile_flags(optimization, options.native_tuning)
            .filter(|flag| *flag != "-shared")
            .collect();
        flags.push("-fno-asynchronous-unwind-tables");
        flags.push("-fno-unwind-tables");
        flags
    }

    pub fn compile<'a>(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        options: NativeSegmentOptions<'_>,
    ) -> Result<Self, TranspileError> {
        let plan = plan.into();
        let optimization = Self::validate_inputs(program, plan, options)?;
        let key = segment_key(
            program,
            mode,
            plan,
            protected_words.as_ref(),
            domains,
            options,
        );
        let (native, timings) = key.get_or_load(|| {
            let hot_regions = options.hot_regions();
            TranspiledProgram::prepare_execution(
                program,
                mode,
                plan,
                protected_words.clone(),
                None,
                Some(CaptureBuild {
                    abi: CaptureAbi::Segment(plan, domains, false),
                    optimization,
                    retain_binary: false,
                    hot_regions: &hot_regions,
                    native_tuning: options.native_tuning,
                    persist_to: None,
                }),
            )
        })?;
        Ok(Self::bind(program, plan, domains, native, timings))
    }

    /// Builds a portable prebuilt native scout shared object and its binding manifest
    /// into `dir`.
    pub fn build_prebuilt_dir<'a>(
        dir: &Path,
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        options: NativeSegmentOptions<'_>,
    ) -> Result<PrebuiltScoutArtifact, TranspileError> {
        Self::build_capture::<false>(dir, program, mode, plan, protected_words, domains, options)
    }

    /// The counting object has a distinct capture identity and no recording tape.
    #[cfg(all(feature = "test-utils", target_arch = "x86_64"))]
    pub fn build_counter(
        dir: &Path,
        program: &BinaryJoltProgram,
        bytecode: &Bytecode,
        protected: ProtectedWords,
        domains: &RecordDomains,
    ) -> Result<PrebuiltScoutArtifact, TranspileError> {
        Self::build_capture::<true>(
            dir,
            program,
            DecodeMode::DataHoles,
            bytecode,
            Some(protected),
            domains,
            NativeSegmentOptions::default(),
        )
    }

    fn build_capture<'a, const COUNT: bool>(
        dir: &Path,
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        options: NativeSegmentOptions<'_>,
    ) -> Result<PrebuiltScoutArtifact, TranspileError> {
        let plan = plan.into();
        let optimization = Self::validate_inputs(program, plan, options)?;
        let key = segment_key(
            program,
            mode,
            plan,
            protected_words.as_ref(),
            domains,
            options,
        )
        .for_capture(COUNT);
        let directory = path::absolute(dir)?;
        DirBuilder::new()
            .recursive(true)
            .mode(0o755)
            .create(&directory)?;
        let object_path = directory.join(PREBUILT_OBJECT_FILE);
        let hot_regions = options.hot_regions();
        let native = TranspiledProgram::prepare_execution(
            program,
            mode,
            plan,
            protected_words,
            None,
            Some(CaptureBuild {
                abi: CaptureAbi::Segment(plan, domains, COUNT),
                optimization,
                retain_binary: false,
                hot_regions: &hot_regions,
                native_tuning: options.native_tuning,
                persist_to: Some(&object_path),
            }),
        )?;
        let timings = native.timings();
        let (object_sha256, object_bytes) = sha256_file_hex(&object_path)?;
        let manifest =
            PrebuiltScoutManifest::for_key(key, PREBUILT_OBJECT_FILE.to_owned(), object_sha256);
        let manifest_path = write_manifest_atomic(&directory, &manifest)?;
        Ok(PrebuiltScoutArtifact {
            directory,
            manifest_path,
            object_path,
            object_bytes,
            manifest,
            timings,
        })
    }

    /// Verifies `dir`'s manifest and object SHA-256 against `program`, `plan`,
    /// `protected_words`, `domains`, and `options`, then loads the shared object
    /// without invoking a compiler. Fails closed on any missing or mismatched artifact.
    pub fn load_prebuilt_dir<'a>(
        dir: &Path,
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        options: NativeSegmentOptions<'_>,
    ) -> Result<Self, TranspileError> {
        Self::load_capture::<false>(dir, program, mode, plan, protected_words, domains, options)
    }

    /// The counting object has a distinct capture identity and no recording tape.
    #[cfg(all(feature = "test-utils", target_arch = "x86_64"))]
    pub fn load_counter(
        dir: &Path,
        program: &BinaryJoltProgram,
        bytecode: &Bytecode,
        protected: ProtectedWords,
        domains: &RecordDomains,
    ) -> Result<Self, TranspileError> {
        Self::load_capture::<true>(
            dir,
            program,
            DecodeMode::DataHoles,
            bytecode,
            Some(protected),
            domains,
            NativeSegmentOptions::default(),
        )
    }

    fn load_capture<'a, const COUNT: bool>(
        dir: &Path,
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        plan: impl Into<NativeBasePlan<'a>>,
        protected_words: Option<ProtectedWords>,
        domains: &RecordDomains,
        options: NativeSegmentOptions<'_>,
    ) -> Result<Self, TranspileError> {
        let plan = plan.into();
        let optimization = Self::validate_inputs(program, plan, options)?;
        let key = segment_key(
            program,
            mode,
            plan,
            protected_words.as_ref(),
            domains,
            options,
        )
        .for_capture(COUNT);
        let (object_bytes, object_sha256, _) = verify_prebuilt_dir(dir, key)?;
        let cache_key = key.with_object_sha256(object_sha256);
        let (native, timings) = cache_key.get_or_load(|| {
            let hot_regions = options.hot_regions();
            TranspiledProgram::prepare_execution(
                program,
                mode,
                plan,
                protected_words.clone(),
                Some(object_bytes.as_slice()),
                Some(CaptureBuild {
                    abi: CaptureAbi::Segment(plan, domains, COUNT),
                    optimization,
                    retain_binary: false,
                    hot_regions: &hot_regions,
                    native_tuning: options.native_tuning,
                    persist_to: None,
                }),
            )
        })?;
        Ok(Self::bind(program, plan, domains, native, timings))
    }

    fn validate_inputs(
        program: &BinaryJoltProgram,
        plan: NativeBasePlan<'_>,
        options: NativeSegmentOptions<'_>,
    ) -> Result<Optimization, TranspileError> {
        if !program.elf_bytes().starts_with(b"\x7fELF\x02\x01")
            || program.profile().supports_compressed()
        {
            return Err(TranspileError::TraceLog(
                "native scout requires little-endian ELF64 and four-byte text slots",
            ));
        }
        if program.profile() != plan.configuration().source_profile() {
            return Err(TranspileError::Identity);
        }
        Ok(segment_optimization(options.optimization))
    }

    pub(crate) fn cached(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        bytecode: &Bytecode,
        protected: Option<&ProtectedWords>,
        domains: &RecordDomains,
    ) -> Option<Self> {
        if !has_segments() || program.profile() != bytecode.configuration().source_profile() {
            return None;
        }
        let plan = bytecode.into();
        let native = segment_key(
            program,
            mode,
            plan,
            protected,
            domains,
            NativeSegmentOptions::default(),
        )
        .lookup()?;
        Some(Self::bind(
            program,
            plan,
            domains,
            native,
            CompileTimings::default(),
        ))
    }

    fn bind(
        program: &BinaryJoltProgram,
        plan: NativeBasePlan<'_>,
        domains: &RecordDomains,
        native: Arc<TranspiledProgram>,
        timings: CompileTimings,
    ) -> Self {
        let port_width = |index: usize| {
            PortCall::from_key(
                native.program.instructions[index]
                    .instruction
                    .source_instruction()
                    .row()
                    .inline?,
            )
            .map(|call| call.ports().map(|port| port.words).sum())
        };
        let words_per_row = match plan {
            NativeBasePlan::Registered(_) => native
                .program
                .table
                .port_calls()
                .iter()
                .filter_map(|&pc| native.program.table.lookup(pc))
                .filter_map(|index| port_width(index as usize))
                .fold(2, usize::max),
            NativeBasePlan::Fixture(_) => native
                .program
                .instructions
                .iter()
                .enumerate()
                .filter(|(_, instruction)| instruction.port_call().is_some())
                .filter_map(|(index, _)| port_width(index))
                .fold(2, usize::max),
        };
        Self {
            timings,
            program: program.clone(),
            native,
            lowest: plan.lowest_address(),
            domains: domains.count(),
            words_per_row,
        }
    }

    pub const fn timings(&self) -> CompileTimings {
        self.timings
    }

    pub fn start(&self, inputs: TraceInputs) -> Result<Scout, TranspileError> {
        self.start_with_ram(inputs, None)
    }

    /// Uses the admitted RAM when present. Only device I/O comes from the inputs.
    pub fn start_with_ram(
        &self,
        inputs: TraceInputs,
        image: Option<&[(u64, u64)]>,
    ) -> Result<Scout, TranspileError> {
        let device = checked_device(&inputs)?;
        let layout = &device.memory_layout;
        if layout.get_lowest_address() != self.lowest
            || self.native.program_end > layout.stack_end
            || layout.ram_size()? > isize::MAX as u64
            || layout.max_output_size > isize::MAX as u64
        {
            return Err(TranspileError::TraceLog(
                "invalid native scout memory layout",
            ));
        }
        self.native.check_program_identity(&self.program)?;
        let cpu = if let Some(image) = image {
            let words = RamWords::from_admitted_image(layout, image, self.native.has_tohost)
                .ok_or(TranspileError::TraceLog("invalid scout RAM image"))?;
            SourceCpu::from_device(self.native.entry, words, device, inputs.advice_tape)
        } else {
            let memory_init = self.native.segment_memory_init(self.program.elf_bytes())?;
            self.native
                .loaded
                .instantiate(&self.program, inputs, device, &memory_init)?
        };
        Scout::native(
            self.native.source_execution(cpu),
            self.clone(),
            self.domains,
        )
        .map_err(|_| TranspileError::TraceLog("invalid native scout geometry"))
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SegmentIoRegion {
    bytes: *const u8,
    start: u64,
    len: u64,
    end: u64,
}

#[repr(C)]
struct NativeBatchLog {
    segments: *mut Segment,
    checkpoints: *mut Checkpoint,
    counts_base: *mut u64,
    domain_count: u64,
    entry_cp_idx: u64,
    entry_row: u64,
    entry_tape_cursor: u64,
    tape_start: *const u64,
    ports_start: *const PortRecord,
    ports_origin_idx: u64,
    record_start_base: u64,
    word_zero: u64,
    reg32: u64,
    seg_budget: u64,
    max_segments: u64,
    produced: u64,
    stop_after_seg: u64,
    seg_start_tape: *const u64,
    cur_row: u64,
    cur_port_idx: u64,
    max_address: u64,
}

#[repr(C)]
struct SegmentLog {
    ram_words: u64,
    ram_span: u64,
    obs_min_idx: u64,
    obs_span_idx: u64,
    store_lo: u64,
    store_words: u64,
    store_span: u64,
    store_bias: u64,
    store_word_bias: u64,
    ram_word_bias: u64,
    counts: *mut u64,
    tape: *mut u64,
    dirty_marks: *mut u8,
    census: *mut Census,
    calls: *mut CallCounts,
    ports: *mut PortRecord,
    post: *mut u64,
    post_origin: u64,
    post_start: *const u64,
    port: SegmentPortFn,
    scratch: *mut [PortWords; 3],
    data_store_lo: u64,
    data_store_hi: u64,
    io_regions: [SegmentIoRegion; 3],
    batch: *mut NativeBatchLog,
}

const _: () = assert!(std::mem::size_of::<SegmentIoRegion>() == 32);
const _: () = assert!(std::mem::size_of::<NativeBatchLog>() == 168);
const _: () = assert!(std::mem::size_of::<SegmentLog>() == 288);

type SegmentPortFn = unsafe extern "C" fn(
    *mut c_void,
    *mut [PortWords; 3],
    u64,
    usize,
    *const [u64; 3],
    *mut SegmentPort,
    *mut *mut u64,
) -> c_int;

#[repr(C)]
#[derive(Clone, Copy)]
struct PortInput {
    address: u64,
    words: *const u64,
    len: usize,
}

#[repr(C)]
struct SegmentPort {
    input: [PortInput; 3],
    writer: usize,
    post: [u64; MAX_PORT_WORDS],
}

/// Per-execution cached native segment state so each segment call reuses the
/// precomputed `NativeBaseLog` and RAM bounds without re-initializing them.
pub(crate) struct NativeSegmentSession {
    kernel: NativeSegmentProgram,
    base: NativeBaseLog,
    ram_words: u64,
    ram_span: u64,
    store_lo: u64,
    store_words: u64,
    store_span: u64,
    store_bias: u64,
    store_word_bias: u64,
    ram_word_bias: u64,
    data_store_lo: u64,
    data_store_hi: u64,
    io_bounds: [(u64, u64); 3],
}

// SAFETY: transient raw pointers in `base` (`ram`, `segment`, `advice.bytes`)
// are populated only during a synchronous `run` call and nulled before return.
unsafe impl Send for NativeSegmentSession {}

impl NativeSegmentSession {
    pub(crate) fn new(
        kernel: NativeSegmentProgram,
        execution: &mut SourceExecution,
    ) -> Result<Self, TranspileError> {
        let base = NativeBaseLog::new(&mut execution.cpu, &execution.program.table)?;
        let ram_end = base.common.ram_end();
        let ram_span = ram_end.saturating_sub(RAM_START_ADDRESS);
        let store_lo = base
            .common
            .store_floor()
            .max(RAM_START_ADDRESS)
            .saturating_add(7)
            & !7;
        let store_span = ram_end.saturating_sub(store_lo);
        let (data_store_lo, data_store_hi) = execution
            .cpu
            .ram
            .data_store_window(execution.program.table.code_end(), ram_end);
        let lowest = kernel.lowest;
        let io_bound = |start: u64, end: u64| -> (u64, u64) {
            let end = end.min(RAM_START_ADDRESS);
            if start >= lowest && start.is_multiple_of(8) && end > start && end.is_multiple_of(8) {
                (start, end)
            } else {
                (0, 0)
            }
        };
        let layout = &execution.cpu.ram.jolt_device.memory_layout;
        let io_bounds = [
            io_bound(layout.untrusted_advice_start, layout.untrusted_advice_end),
            io_bound(layout.input_start, layout.input_end),
            io_bound(layout.trusted_advice_start, layout.trusted_advice_end),
        ];
        Ok(Self {
            kernel,
            base,
            ram_words: ram_span >> 3,
            ram_span,
            store_lo,
            store_words: store_span >> 3,
            store_span,
            store_bias: store_lo.saturating_sub(RAM_START_ADDRESS) >> 3,
            store_word_bias: store_lo.saturating_sub(lowest) >> 3,
            ram_word_bias: RAM_START_ADDRESS.saturating_sub(lowest) >> 3,
            data_store_lo,
            data_store_hi,
            io_bounds,
        })
    }

    pub(crate) fn supports_batch(&self) -> bool {
        self.kernel.native.supports_batch_segment()
    }

    fn io_regions(&self, execution: &SourceExecution) -> [SegmentIoRegion; 3] {
        let io_region = |(start, end): (u64, u64), bytes: &[u8]| -> SegmentIoRegion {
            if end != 0 {
                let len = (bytes.len() as u64).min(end - start);
                SegmentIoRegion {
                    bytes: if len == 0 { null() } else { bytes.as_ptr() },
                    start,
                    len,
                    end,
                }
            } else {
                SegmentIoRegion {
                    bytes: null(),
                    start: 0,
                    len: 0,
                    end: 0,
                }
            }
        };
        let device = &execution.cpu.ram.jolt_device;
        [
            io_region(self.io_bounds[0], &device.untrusted_advice),
            io_region(self.io_bounds[1], &device.inputs),
            io_region(self.io_bounds[2], &device.trusted_advice),
        ]
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the generated writer borrows disjoint scout buffers for one synchronous call"
    )]
    pub(crate) fn run(
        &mut self,
        execution: &mut SourceExecution,
        data: &mut SegmentData,
        dirty: &mut DirtyPages,
        census: &mut Census,
        scratch: &mut [PortWords; 3],
        calls: &mut CallCounts,
        terminal: &mut Option<(TerminalEffect, bool)>,
        budget: usize,
    ) -> Result<NativeOutcome, SegmentError> {
        // The low half of a GF pair may extend the budget by one row.
        let max_rows = budget + 1;
        let words = max_rows * self.kernel.words_per_row;
        let write_words = max_rows * MAX_PORT_WORDS;
        reserve(&mut data.tape, words)?;
        reserve(&mut data.ports, max_rows)?;
        reserve(&mut data.post_words, write_words)?;
        let min_address = execution
            .dimensions
            .ram_bounds
            .min()
            .map_or(u64::MAX, NonZeroU64::get);
        self.base.common.reset_bounds(min_address);
        let first_row = execution.dimensions.trace_length;
        self.base.source_row = first_row;
        let io_regions = self.io_regions(execution);
        let post = spare(&mut data.post_words);
        let mut log = SegmentLog {
            ram_words: self.ram_words,
            ram_span: self.ram_span,
            obs_min_idx: u64::MAX,
            obs_span_idx: 0,
            store_lo: self.store_lo,
            store_words: self.store_words,
            store_span: self.store_span,
            store_bias: self.store_bias,
            store_word_bias: self.store_word_bias,
            ram_word_bias: self.ram_word_bias,
            counts: data.record_counts[census.record_start as usize..].as_mut_ptr(),
            tape: spare(&mut data.tape),
            dirty_marks: dirty.marks.as_mut_ptr(),
            census,
            calls,
            ports: spare(&mut data.ports),
            post,
            post_origin: data.post_words.len() as u64,
            post_start: post,
            port: segment_port,
            scratch,
            data_store_lo: self.data_store_lo,
            data_store_hi: self.data_store_hi,
            io_regions,
            batch: null_mut(),
        };
        self.base.segment = std::ptr::from_mut(&mut log).cast();
        let stop = self.kernel.native.run_segment(
            &execution.program,
            &mut execution.cpu,
            &mut execution.dimensions,
            &mut self.base,
            terminal,
            budget,
        );
        self.base.common.ram = null_mut();
        self.base.segment = null_mut();
        // SAFETY: each row appends at most the decoded port width or two
        // scalar words, so every cursor stays inside the reserved capacity.
        unsafe {
            extend(&mut data.tape, log.tape);
            extend(&mut data.ports, log.ports);
            extend(&mut data.post_words, log.post);
        }
        let ran = execution.dimensions.trace_length - first_row;
        census.rows += ran as u64;
        self.base
            .common
            .finish_ram(&mut execution.cpu, &mut execution.dimensions);
        match stop {
            Ok(NativeStop::Finished) => Ok(NativeOutcome::Finished),
            Ok(NativeStop::Budget) => Ok(NativeOutcome::Budget),
            Err(TranspileError::Trace(SourceExecutionError::Source(error))) => {
                Ok(NativeOutcome::Error(error))
            }
            Err(error) => Err(error.into()),
            Ok(NativeStop::Call) => {
                Err(TranspileError::TraceLog("unexpected native scout exit").into())
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the batch native entry borrows disjoint scout slab buffers for one synchronous call"
    )]
    pub(crate) fn run_batch(
        &mut self,
        execution: &mut SourceExecution,
        data: &mut SegmentData,
        dirty: &mut DirtyPages,
        segments: &mut [Segment],
        word_zero: u64,
        scratch: &mut [PortWords; 3],
        calls: &mut CallCounts,
        terminal: &mut Option<(TerminalEffect, bool)>,
        budget: usize,
    ) -> Result<(usize, NativeOutcome), SegmentError> {
        let max_segments = segments.len();
        if max_segments == 0 || data.checkpoints.is_empty() {
            return Err(SegmentError::Geometry);
        }
        // SAFETY: `Segment` is `#[repr(C)]` plain integer fields whose default is all-zero.
        unsafe {
            std::ptr::write_bytes(segments.as_mut_ptr(), 0, max_segments);
        }
        let max_rows = max_segments
            .checked_mul(budget + 1)
            .ok_or(SegmentError::Geometry)?;
        let words = max_rows
            .checked_mul(self.kernel.words_per_row)
            .ok_or(SegmentError::Geometry)?;
        let write_words = max_rows
            .checked_mul(MAX_PORT_WORDS)
            .ok_or(SegmentError::Geometry)?;
        let total_counts = max_segments
            .checked_mul(self.kernel.domains)
            .ok_or(SegmentError::Geometry)?;
        reserve(&mut data.tape, words)?;
        reserve(&mut data.ports, max_rows)?;
        reserve(&mut data.post_words, write_words)?;
        reserve(&mut data.checkpoints, max_segments)?;
        let first_count = data.record_counts.len();
        reserve(&mut data.record_counts, total_counts)?;
        // SAFETY: `record_counts` has capacity for `total_counts` additional `u64`s.
        unsafe {
            std::ptr::write_bytes(
                data.record_counts.as_mut_ptr().add(first_count),
                0,
                total_counts,
            );
        }
        let min_address = execution
            .dimensions
            .ram_bounds
            .min()
            .map_or(u64::MAX, NonZeroU64::get);
        self.base.common.reset_bounds(min_address);
        let first_row = execution.dimensions.trace_length;
        self.base.source_row = first_row;
        let io_regions = self.io_regions(execution);
        let tape_start = spare(&mut data.tape);
        let ports_start = spare(&mut data.ports);
        let ports_origin_idx = data.ports.len() as u64;
        let post = spare(&mut data.post_words);
        let cp_out = spare(&mut data.checkpoints);
        let counts_base = spare(&mut data.record_counts);
        let entry_cp_idx = (data.checkpoints.len() - 1) as u64;
        let entry_tape_cursor = data.tape_origin + data.tape.len() as u64;
        let mut batch = NativeBatchLog {
            segments: segments.as_mut_ptr(),
            checkpoints: cp_out,
            counts_base,
            domain_count: self.kernel.domains as u64,
            entry_cp_idx,
            entry_row: first_row as u64,
            entry_tape_cursor,
            tape_start,
            ports_start,
            ports_origin_idx,
            record_start_base: first_count as u64,
            word_zero,
            reg32: execution.cpu.x[32] as u64,
            seg_budget: budget as u64,
            max_segments: max_segments as u64,
            produced: 0,
            stop_after_seg: 0,
            seg_start_tape: tape_start,
            cur_row: first_row as u64,
            cur_port_idx: ports_origin_idx,
            max_address: 0,
        };
        let mut log = SegmentLog {
            ram_words: self.ram_words,
            ram_span: self.ram_span,
            obs_min_idx: u64::MAX,
            obs_span_idx: 0,
            store_lo: self.store_lo,
            store_words: self.store_words,
            store_span: self.store_span,
            store_bias: self.store_bias,
            store_word_bias: self.store_word_bias,
            ram_word_bias: self.ram_word_bias,
            counts: counts_base,
            tape: tape_start,
            dirty_marks: dirty.marks.as_mut_ptr(),
            census: &raw mut segments[0].census,
            calls,
            ports: ports_start,
            post,
            post_origin: data.post_words.len() as u64,
            post_start: post,
            port: segment_port,
            scratch,
            data_store_lo: self.data_store_lo,
            data_store_hi: self.data_store_hi,
            io_regions,
            batch: &raw mut batch,
        };
        self.base.segment = std::ptr::from_mut(&mut log).cast();
        let stop = self.kernel.native.run_segment_batch(
            &execution.program,
            &mut execution.cpu,
            &mut execution.dimensions,
            &mut self.base,
            std::ptr::from_mut(&mut batch).cast(),
            terminal,
            budget,
        );
        self.base.common.ram = null_mut();
        self.base.segment = null_mut();
        let produced = batch.produced as usize;
        // SAFETY: `produced <= max_segments`, every committed segment initialized its
        // checkpoint and zeroed/updated its domain counts, and every slab cursor stays
        // within the reserved capacity.
        unsafe {
            extend(&mut data.tape, log.tape);
            extend(&mut data.ports, log.ports);
            extend(&mut data.post_words, log.post);
            data.checkpoints.set_len(data.checkpoints.len() + produced);
            data.record_counts
                .set_len(first_count + produced * self.kernel.domains);
        }
        if produced > 0 {
            if let Some(last_cp) = data.checkpoints.last_mut() {
                last_cp.registers[31] = execution.cpu.x[32] as u64;
            }
        }
        self.base
            .common
            .finish_ram(&mut execution.cpu, &mut execution.dimensions);
        let outcome = match stop {
            Ok(NativeStop::Finished) => NativeOutcome::Finished,
            Ok(NativeStop::Budget) => NativeOutcome::Budget,
            Err(TranspileError::Trace(SourceExecutionError::Source(error))) => {
                NativeOutcome::Error(error)
            }
            Err(error) => return Err(error.into()),
            Ok(NativeStop::Call) => {
                return Err(TranspileError::TraceLog("unexpected native scout exit").into());
            }
        };
        Ok((produced, outcome))
    }
}

#[inline]
fn reserve<T>(slab: &mut Vec<T>, additional: usize) -> Result<(), TranspileError> {
    if slab.capacity() - slab.len() >= additional {
        return Ok(());
    }
    reserve_cold(slab, additional)
}

#[cold]
#[inline(never)]
fn reserve_cold<T>(slab: &mut Vec<T>, additional: usize) -> Result<(), TranspileError> {
    slab.try_reserve(additional)
        .map_err(|error| TranspileError::Allocation(error.to_string()))
}

fn spare<T>(slab: &mut Vec<T>) -> *mut T {
    slab.as_mut_ptr().wrapping_add(slab.len())
}

unsafe fn extend<T>(slab: &mut Vec<T>, end: *mut T) {
    // SAFETY: the caller proves that the cursor bounds the initialized prefix.
    unsafe {
        let count = end.offset_from(spare(slab)) as usize;
        slab.set_len(slab.len() + count);
    }
}

unsafe extern "C" fn segment_port(
    context: *mut c_void,
    scratch: *mut [PortWords; 3],
    pc: u64,
    row: usize,
    bases: *const [u64; 3],
    output: *mut SegmentPort,
    ram: *mut *mut u64,
) -> c_int {
    // SAFETY: all pointers are synchronous loans from this scout's run and the
    // emitted call site. Scratch words remain borrowed until C appends the port.
    let (context, scratch, bases, output) = unsafe {
        (
            &mut *context.cast::<Context<'_>>(),
            &mut *scratch,
            *bases,
            &mut *output,
        )
    };
    context.callback(|context| {
        let invalid = || TranspileError::TraceLog("unknown native scout port");
        let index = context.program.table.lookup(pc).ok_or_else(invalid)?;
        let decoded = &context.program.instructions[index as usize];
        let call = decoded
            .instruction
            .source_instruction()
            .row()
            .inline
            .and_then(PortCall::from_key)
            .ok_or_else(invalid)?;
        let _ = context.run_fixture_call(pc, row, bases, Some(scratch))?;
        output.input.fill(PortInput {
            address: 0,
            words: null(),
            len: 0,
        });
        for (index, (port, snapshot)) in call.ports().zip(scratch).enumerate() {
            output.input[index] = PortInput {
                address: snapshot.first_address,
                words: snapshot.pre_words.as_ptr(),
                len: snapshot.pre_words.len(),
            };
            if port.access.writes() {
                output.writer = index;
                for (lane, word) in output.post[..port.words].iter_mut().enumerate() {
                    *word = context
                        .cpu
                        .ram
                        .load_doubleword_raw(snapshot.first_address + 8 * lane as u64);
                }
            }
        }
        // SAFETY: the native caller owns this pointer slot.
        unsafe { *ram = context.cpu.ram.data.native_flat_parts_tracked().0 };
        Ok(())
    })
}
