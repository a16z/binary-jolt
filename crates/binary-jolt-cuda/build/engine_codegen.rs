//! Straight-line CUDA codegen and shared FFI ABI generator for the Phase P2
//! batch engine (`$OUT_DIR/engine_summands.cuh`, `$OUT_DIR/engine_abi.rs`,
//! `$OUT_DIR/engine_abi.cuh`).

use std::cell::RefCell;
use std::error::Error;
use std::fmt::{Error as FmtError, Write};
use std::fs;
use std::path::Path;

use crate::round_recipe::{Additive, Arithmetic, Constants};

#[derive(Clone, Copy)]
struct Value(usize);

struct Instruction {
    expression: String,
    arguments: Vec<Value>,
}

struct Emitter(RefCell<Vec<Instruction>>);

impl Emitter {
    fn input(&self, expression: &str) -> Value {
        let mut values = self.0.borrow_mut();
        let value = Value(values.len());
        values.push(Instruction {
            expression: expression.to_owned(),
            arguments: Vec::new(),
        });
        value
    }

    fn call(&self, operation: &str, arguments: &[Value]) -> Value {
        let names = arguments
            .iter()
            .map(|value| format!("t{}", value.0))
            .collect::<Vec<_>>()
            .join(", ");
        let mut values = self.0.borrow_mut();
        let value = Value(values.len());
        values.push(Instruction {
            expression: format!("ops.{operation}({names})"),
            arguments: arguments.to_vec(),
        });
        value
    }

    fn function(
        name: &str,
        inputs: &[(&str, usize)],
        expression: impl FnOnce(&Self, &[Vec<Value>]) -> Vec<Value>,
    ) -> Result<String, FmtError> {
        let emitter = Self(RefCell::new(Vec::new()));
        let values = inputs
            .iter()
            .map(|(param, length)| {
                (0..*length)
                    .map(|i| emitter.input(&format!("{param}[{i}]")))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let outputs = expression(&emitter, &values);
        let parameters = inputs
            .iter()
            .map(|(param, _)| format!("const typename Ops::Value* {param}"))
            .collect::<Vec<_>>()
            .join(", ");
        let mut text = format!(
            "template <class Ops>\n\
             __device__ __forceinline__ void {name}(const Ops& ops, {parameters}, typename Ops::Value* out) {{\n"
        );
        let instructions = emitter.0.borrow();
        let mut used = vec![false; instructions.len()];
        let mut pending = outputs.clone();
        while let Some(value) = pending.pop() {
            if !used[value.0] {
                used[value.0] = true;
                pending.extend_from_slice(&instructions[value.0].arguments);
            }
        }
        for (i, instruction) in instructions.iter().enumerate().filter(|(i, _)| used[*i]) {
            writeln!(text, "  const auto t{i} = {};", instruction.expression)?;
        }
        for (i, value) in outputs.into_iter().enumerate() {
            writeln!(text, "  out[{i}] = t{};", value.0)?;
        }
        text.push_str("}\n");
        Ok(text)
    }
}

impl Additive for Emitter {
    type Value = Value;

    fn add(&self, left: Value, right: Value) -> Value {
        self.call("add", &[left, right])
    }

    fn sub(&self, left: Value, right: Value) -> Value {
        self.call("add", &[left, right])
    }
}

impl Constants for Emitter {
    fn one(&self) -> Value {
        self.call("one", &[])
    }
}

impl Arithmetic for Emitter {
    fn mul(&self, left: Value, right: Value) -> Value {
        self.call("mul", &[left, right])
    }
}

/// `[q(0), leading]` of the Spartan outer relation `A(X) * B(X) + C(X)` without `q(1)`.
fn spartan_outer_moments<O: Arithmetic>(
    ops: &O,
    a: [O::Value; 2],
    b: [O::Value; 2],
    c: [O::Value; 2],
) -> [O::Value; 2] {
    let q0 = ops.add(ops.mul(a[0], b[0]), c[0]);
    let da = ops.add(a[0], a[1]);
    let db = ops.add(b[0], b[1]);
    let lead = ops.mul(da, db);
    [q0, lead]
}

/// `[q(0), leading, q(1)]` of `A(X) * B(X) + C(X)` for the singular `tau == 0` round.
fn spartan_outer_moments_at_one<O: Arithmetic>(
    ops: &O,
    a: [O::Value; 2],
    b: [O::Value; 2],
    c: [O::Value; 2],
) -> [O::Value; 3] {
    let [q0, lead] = spartan_outer_moments(ops, a, b, c);
    let q1 = ops.add(ops.mul(a[1], b[1]), c[1]);
    [q0, lead, q1]
}

/// `[q(0), leading]` of a bilinear product `X(X) * Y(X)` without `q(1)`.
fn pair_quad_moments<O: Arithmetic>(
    ops: &O,
    left: [O::Value; 2],
    right: [O::Value; 2],
) -> [O::Value; 2] {
    let q0 = ops.mul(left[0], right[0]);
    let dx = ops.add(left[0], left[1]);
    let dy = ops.add(right[0], right[1]);
    let lead = ops.mul(dx, dy);
    [q0, lead]
}

/// `[q(0), leading, q(1)]` of `X(X) * Y(X)` for the singular `tau == 0` round.
fn pair_quad_moments_at_one<O: Arithmetic>(
    ops: &O,
    left: [O::Value; 2],
    right: [O::Value; 2],
) -> [O::Value; 3] {
    let [q0, lead] = pair_quad_moments(ops, left, right);
    let q1 = ops.mul(left[1], right[1]);
    [q0, lead, q1]
}

/// Recovers `q(1) = (claim + l0 * q0) * inv_l1` from the running unscaled claim.
fn gruen_recover_q1<O: Arithmetic>(
    ops: &O,
    claim: O::Value,
    l0: O::Value,
    q0: O::Value,
    inv_l1: O::Value,
) -> O::Value {
    let numer = ops.add(claim, ops.mul(l0, q0));
    ops.mul(numer, inv_l1)
}

/// Unscaled monomials `[p0, p1, p2, p3]` of `l(X) * q(X)` where
/// `l(X) = s * (1 + tau) + s * X` and `q(X) = q0 + (q0 + q1 + a) X + a X^2`.
fn gruen_cubic_unscaled<O: Arithmetic + Constants>(
    ops: &O,
    moments: [O::Value; 3],
    scalar: O::Value,
    tau: O::Value,
) -> [O::Value; 4] {
    let [q0, a, q1] = moments;
    let one = ops.one();
    let one_plus_tau = ops.add(one, tau);
    let l0 = ops.mul(scalar, one_plus_tau);
    let b = ops.add(ops.add(q0, q1), a);
    let p0 = ops.mul(l0, q0);
    let p1 = ops.add(ops.mul(l0, b), ops.mul(scalar, q0));
    let p2 = ops.add(ops.mul(l0, a), ops.mul(scalar, b));
    let p3 = ops.mul(scalar, a);
    [p0, p1, p2, p3]
}

/// Prefix-equality padding weight `weight * (1 + challenge)` in characteristic 2.
fn batch_pad_weight<O: Arithmetic + Constants>(ops: &O, weight: O::Value, r: O::Value) -> O::Value {
    ops.mul(weight, ops.add(ops.one(), r))
}

fn header() -> Result<String, Box<dyn Error>> {
    let mut text = String::from(
        "// Generated from the Phase P2 shared recipes by build/engine_codegen.rs.\n\
         #pragma once\n\
         namespace bje_recipe {\n",
    );
    text.push_str(&Emitter::function(
        "spartan_outer_moments",
        &[("a", 2), ("b", 2), ("c", 2)],
        |ops, v| {
            spartan_outer_moments(
                ops,
                [v[0][0], v[0][1]],
                [v[1][0], v[1][1]],
                [v[2][0], v[2][1]],
            )
            .to_vec()
        },
    )?);
    text.push_str(&Emitter::function(
        "spartan_outer_moments_at_one",
        &[("a", 2), ("b", 2), ("c", 2)],
        |ops, v| {
            spartan_outer_moments_at_one(
                ops,
                [v[0][0], v[0][1]],
                [v[1][0], v[1][1]],
                [v[2][0], v[2][1]],
            )
            .to_vec()
        },
    )?);
    text.push_str(&Emitter::function(
        "pair_quad_moments",
        &[("left", 2), ("right", 2)],
        |ops, v| pair_quad_moments(ops, [v[0][0], v[0][1]], [v[1][0], v[1][1]]).to_vec(),
    )?);
    text.push_str(&Emitter::function(
        "pair_quad_moments_at_one",
        &[("left", 2), ("right", 2)],
        |ops, v| pair_quad_moments_at_one(ops, [v[0][0], v[0][1]], [v[1][0], v[1][1]]).to_vec(),
    )?);
    text.push_str(&Emitter::function(
        "gruen_recover_q1",
        &[("claim", 1), ("l0", 1), ("q0", 1), ("inv_l1", 1)],
        |ops, v| vec![gruen_recover_q1(ops, v[0][0], v[1][0], v[2][0], v[3][0])],
    )?);
    text.push_str(&Emitter::function(
        "gruen_cubic_unscaled",
        &[("moments", 3), ("scalar", 1), ("tau", 1)],
        |ops, v| gruen_cubic_unscaled(ops, [v[0][0], v[0][1], v[0][2]], v[1][0], v[2][0]).to_vec(),
    )?);
    text.push_str(&Emitter::function(
        "batch_pad_weight",
        &[("weight", 1), ("r", 1)],
        |ops, v| vec![batch_pad_weight(ops, v[0][0], v[1][0])],
    )?);
    text.push_str("}  // namespace bje_recipe\n");
    Ok(text)
}

fn gf128_mul(mut a: u128, mut b: u128) -> u128 {
    const RED: u128 = 0x87;
    let mut acc = 0u128;
    while b != 0 {
        if (b & 1) != 0 {
            acc ^= a;
        }
        let hi = a >> 127;
        a = (a << 1) ^ if hi != 0 { RED } else { 0 };
        b >>= 1;
    }
    acc
}

fn gf128_inv(a: u128) -> Result<u128, Box<dyn Error>> {
    if a == 0 {
        return Ok(0);
    }
    let mut acc = 1u128;
    let mut sq = a;
    for _ in 0..127 {
        sq = gf128_mul(sq, sq);
        acc = gf128_mul(acc, sq);
    }
    if gf128_mul(a, acc) != 1 {
        return Err(format!("GF(2^128) inverse check failed for {a}").into());
    }
    Ok(acc)
}

const FLAG_PUB: u8 = 1 << 0;
const FLAG_CUDA: u8 = 1 << 1;
const FLAG_COPY: u8 = 1 << 2;

/// Single-source C ABI struct table: `(rust_name, cpp_name, flags, "field: type, ...")`.
const ABI_STRUCTS: &[(&str, &str, u8, &str)] = &[
    (
        "EngineCommand",
        "Command",
        FLAG_COPY,
        "tag: u32, a: u32, b: u32, out: u32, limit: u64, words: [u64; 4]",
    ),
    (
        "MemberState",
        "MemberState",
        FLAG_COPY,
        "scalar: f128, claim: f128, prev_poly: [f128; DEG1], weight: f128, initial_claim: f128, \
      coeff_slot: u32, offset: u32, end: u32, prev_degree: u32, gruen_start: u32, \
      flags: u32, pad0: u32, pad1: u32",
    ),
    (
        "SpongeState",
        "Sponge",
        0,
        "lanes: [u64; 25], absorb_pos: u32, squeeze_pos: u32",
    ),
    (
        "BatchState",
        "BatchState",
        FLAG_COPY,
        "sponge: sponge, wire: [f128; WIRE], members: addr:MemberState*, member_count: u32, \
      batch_round: u32, sponge_initialized: u32, arrival_counter: u32, reserved: u64",
    ),
    (
        "ChunkState",
        "ChunkState",
        FLAG_COPY,
        "sponge: sponge, fault: u32, cursor: u32, active: u32, reserved: u32",
    ),
    (
        "TailMember",
        "TailMember",
        FLAG_COPY,
        "bank_a: [addr:F128*; 3], bank_b: [addr:F128*; 3], tau: addr:const F128*, \
      eq: addr:const F128*, terminal_extra: addr:const F128*, lo_offsets: [u64; TAIL], \
      hi_offsets: [u64; TAIL], lo_bits: [u32; TAIL], pairs: u32, cols: u32, summand: u32, \
      active_in_a: u32, local_step: u32, active_log_t: u32, terminal_out_slot: u32, \
      terminal_lanes: u32, terminal_first_col: u32, needs_entry_bind: u32, flags: u32, \
      terminal_challenge_slot: u32",
    ),
    (
        "RoundSink",
        "RoundSink",
        FLAG_PUB | FLAG_CUDA,
        "ops: *c:const Command*, data: *m:F128*, state: *mut BatchState:BatchState*, \
      partials: *m:F128*, tau: *c:const F128*, member_idx: u32, local_round: u32, \
      batch_round: u32, joint_degree: u32, member_degree: u32, prev_challenge_slot: u32, \
      op_begin: u32, op_end: u32, mode: u32, flags: u32, blocks: u32, reserved: u32",
    ),
    (
        "EqJob",
        "EqJob",
        FLAG_CUDA,
        "coords: *c:const F128*, out: *m:F128*, ranges: *c:const F128*, gamma: *c:const F128*, \
      pw_out: *m:F128*, bits: u32, lo_bits: u32, mode: u32, indirect: u32, range_count: u32, \
      reserved: u32, draw_slots: [u32; BITS]",
    ),
    (
        "FusedRoundArgs",
        "FusedRoundArgs",
        FLAG_CUDA,
        "from: [*c:const F128*; 3], to: [*m:F128*; 3], eq: *c:const F128*, lo_offset: u64, \
      hi_offset: u64, pairs: u64, lo_bits: u32, summand: u32, challenge_slot: u32, \
      flags: u32, sink: sink",
    ),
    (
        "MultiPlainQuadShape",
        "MultiPlainQuadShape",
        FLAG_CUDA,
        "fold_in: *c:const F128*, weight_in: *c:const F128*, fold_out: *m:F128*, \
      weight_out: *m:F128*, items: u64, first_block: u32, blocks: u32, mode: u32, pad: u32",
    ),
    (
        "MultiPlainQuadArgs",
        "MultiPlainQuadArgs",
        FLAG_CUDA,
        "shapes: [mpq_shape; MPQ], shape_state: *m:F128*, sink: sink, shape_count: u32, \
      blocks: u32, first: u32, pad: u32",
    ),
    (
        "MultiPlainQuadTerminalArgs",
        "MultiPlainQuadTerminalArgs",
        FLAG_CUDA,
        "folds: [*c:const F128*; MPQ], data: *m:F128*, challenge_slot: u32, out_slot: u32, \
      shape_count: u32, bind_mask: u32",
    ),
    (
        "TailArgs",
        "TailArgs",
        FLAG_CUDA,
        "ops: *c:const Command*, data: *m:F128*, state: *mut BatchState:BatchState*, \
      members: *mut TailMember:TailMember*, round_op_begin: [u32; TAIL], \
      round_op_end: [u32; TAIL], round_joint_degree: [u32; TAIL], \
      round_prev_challenge: [u32; TAIL], start_batch_round: u32, num_tail_rounds: u32, \
      post_op_begin: u32, post_op_end: u32",
    ),
    (
        "ScheduleOpsArgs",
        "ScheduleOpsArgs",
        FLAG_CUDA,
        "ops: *c:const Command*, data: *m:F128*, state: *mut BatchState:BatchState*, \
      src: *c:const F128*, dst: *m:F128*, chunk: *mut ChunkState:ChunkState*, \
      direct_sink: sink, limit: u64, op_begin: u32, op_end: u32, native_width: u32, \
      action: u32, aux: u32, reserved: u32",
    ),
    (
        "RouterSlotsGatherRoundArgs",
        "RouterSlotsGatherRoundArgs",
        FLAG_CUDA,
        "pairs: *m:F128*, sink: sink, count: u32, width: u32, round: u32, members: u32, \
      shares: u32, pad: u32",
    ),
    (
        "RouterSlotsGatherExitArgs",
        "RouterSlotsGatherExitArgs",
        FLAG_CUDA,
        "pairs: *c:const F128*, ranges: *c:const F128*, receipt: *m:F128*, \
      out_shares: *m:F128*, challenge: *c:const F128*, alpha: *c:const F128*, \
      members: u32, width: u32, shares: u32, pairs_count: u32",
    ),
    (
        "OuterRowsArgs",
        "OuterRowsArgs",
        FLAG_CUDA,
        "words: *c:const uint64_t*, flags: *c:const uint8_t*, patches: *c:const F128*, \
      status: *c:const F128*, cycle_eq: *c:const F128*, eq_lo_offset: u64, eq_hi_offset: u64, \
      cycles: u64, patch_count: u64, eq_lo_bits: u32, round: u32, regular_blocks: u32, \
      patch_blocks: u32, bound_slots: [u32; 5], pad: u32, sink: sink",
    ),
    (
        "OuterDecodeArgs",
        "OuterDecodeArgs",
        FLAG_CUDA,
        "words: *c:const uint64_t*, flags: *c:const uint8_t*, patches: *c:const F128*, \
      status: *c:const F128*, eq: *c:const F128*, out: [*m:F128*; 3], eq_lo_offset: u64, \
      eq_hi_offset: u64, cycles: u64, patch_count: u64, pairs: u64, eq_lo_bits: u32, \
      cycle_round: u32, challenge_slot: u32, pad: u32, bound_slots: [u32; 6], sink: sink",
    ),
    (
        "OuterTerminalArgs",
        "OuterTerminalArgs",
        FLAG_CUDA,
        "bank: [*c:const F128*; 3], challenge: *c:const F128*, out: *m:F128*",
    ),
];

/// Single-source `extern "C"` entries: `(name, "param=rust_ty|cpp_ty; ...")`.
const ABI_ENTRIES: &[(&str, &str)] = &[
    ("bje_eq_build", "job=*const EqJob|const bje::EqJob*; stream=Handle|void*"),
    ("bje_round_fused", "args=*const FusedRoundArgs|const bje::FusedRoundArgs*; stream=Handle|void*"),
    ("bje_round_multi_plain_quad", "args=*const MultiPlainQuadArgs|const bje::MultiPlainQuadArgs*; stream=Handle|void*"),
    ("bje_multi_plain_quad_terminal", "args=*const MultiPlainQuadTerminalArgs|const bje::MultiPlainQuadTerminalArgs*; stream=Handle|void*"),
    ("bje_tail_run", "args=*const TailArgs|const bje::TailArgs*; stream=Handle|void*"),
    ("bje_schedule_ops", "args=*const ScheduleOpsArgs|const bje::ScheduleOpsArgs*; stream=Handle|void*"),
    ("bje_schedule_grind", "ops=*const EngineCommand|const bje::Command*; index=u32|uint32_t; data=*mut c_void|bje::F128*; state=*mut BatchState|bje::BatchState*; scratch=*mut c_void|void*; sms=u32|uint32_t; bits=u32|uint32_t; stream=Handle|void*"),
    ("bje_router_slots_fold", "args=*const c_void|const void*; stream=Handle|void*"),
    ("bje_router_slots_weights", "program=*const c_void|const void*; weight=*mut c_void|void*; output_weights=*const c_void|const void*; routes=u64|uint64_t; route_runs=u32|uint32_t; fold_fields=u64|uint64_t; stream=Handle|void*"),
    ("bje_router_slots_gather_round", "args=*const RouterSlotsGatherRoundArgs|const bje::RouterSlotsGatherRoundArgs*; stream=Handle|void*"),
    ("bje_router_slots_gather_exit", "args=*const RouterSlotsGatherExitArgs|const bje::RouterSlotsGatherExitArgs*; stream=Handle|void*"),
    ("bje_outer_rows", "args=*const OuterRowsArgs|const bje::OuterRowsArgs*; stream=Handle|void*"),
    ("bje_outer_decode", "args=*const OuterDecodeArgs|const bje::OuterDecodeArgs*; stream=Handle|void*"),
    ("bje_outer_terminal", "args=*const OuterTerminalArgs|const bje::OuterTerminalArgs*; stream=Handle|void*"),
];

fn entry_sig(spec: &str, cpp: bool) -> Result<String, Box<dyn Error>> {
    let mut parts = Vec::new();
    for item in spec.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let (p, tys) = item
            .split_once('=')
            .ok_or_else(|| format!("bad entry param: {item}"))?;
        let (r, c) = tys
            .split_once('|')
            .ok_or_else(|| format!("bad entry type: {item}"))?;
        parts.push(if cpp {
            format!("{c} {p}")
        } else {
            format!("{p}: {r}")
        });
    }
    Ok(parts.join(", "))
}

fn base_type(tok: &str) -> Result<(usize, usize, String, String), Box<dyn Error>> {
    Ok(match tok {
        "u32" => (4, 4, "u32".into(), "uint32_t".into()),
        "u64" => (8, 8, "u64".into(), "uint64_t".into()),
        "f128" => (16, 16, "RawF128".into(), "F128".into()),
        "sponge" => (208, 8, "SpongeState".into(), "Sponge".into()),
        "sink" => (88, 8, "RoundSink".into(), "RoundSink".into()),
        "mpq_shape" => (
            56,
            8,
            "MultiPlainQuadShape".into(),
            "MultiPlainQuadShape".into(),
        ),
        _ if tok.starts_with("addr:") => (8, 8, "u64".into(), tok["addr:".len()..].into()),
        _ if tok.starts_with("*c:") => (8, 8, "*const c_void".into(), tok["*c:".len()..].into()),
        _ if tok.starts_with("*m:") => (8, 8, "*mut c_void".into(), tok["*m:".len()..].into()),
        _ => {
            let (rust_ty, cpp_ty) = tok
                .split_once(':')
                .ok_or_else(|| format!("unknown ABI type token: {tok}"))?;
            (8, 8, rust_ty.into(), cpp_ty.into())
        }
    })
}

fn array_len(tok: &str) -> Result<(usize, String, String), Box<dyn Error>> {
    Ok(match tok {
        "DEG1" => (32, "MAX_DEGREE + 1".into(), "kMaxDegree + 1".into()),
        "WIRE" => (32, "WIRE_SLOTS".into(), "kWireSlots".into()),
        "TAIL" => (12, "MAX_TAIL_ROUNDS".into(), "kMaxTailRounds".into()),
        "BITS" => (32, "MAX_POINT_BITS".into(), "kMaxPointBits".into()),
        "MPQ" => (8, "MAX_MULTI_SHAPES".into(), "kMaxMultiShapes".into()),
        other => (other.parse::<usize>()?, other.into(), other.into()),
    })
}

struct ParsedField<'a> {
    name: &'a str,
    size: usize,
    align: usize,
    rust_ty: String,
    cpp_decl: String,
}

fn parse_fields(spec: &str) -> Result<Vec<ParsedField<'_>>, Box<dyn Error>> {
    spec.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|item| {
            let (name, ty) = item
                .split_once(':')
                .ok_or_else(|| format!("field must be `name: type`: {item}"))?;
            let (name, ty) = (name.trim(), ty.trim());
            if let Some(inner) = ty.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                let (elem, len_tok) = inner
                    .split_once(';')
                    .ok_or_else(|| format!("array must be `[T; N]`: {ty}"))?;
                let (esz, eal, erust, ecpp) = base_type(elem.trim())?;
                let (len, lrust, lcpp) = array_len(len_tok.trim())?;
                Ok(ParsedField {
                    name,
                    size: esz * len,
                    align: eal,
                    rust_ty: format!("[{erust}; {lrust}]"),
                    cpp_decl: format!("{ecpp} {name}[{lcpp}]"),
                })
            } else {
                let (size, align, rust_ty, cpp_ty) = base_type(ty)?;
                Ok(ParsedField {
                    name,
                    size,
                    align,
                    rust_ty,
                    cpp_decl: format!("{cpp_ty} {name}"),
                })
            }
        })
        .collect()
}

struct StructLayout<'a> {
    size: usize,
    align: usize,
    offsets: Vec<(&'a str, usize)>,
}

fn layout_of<'a>(
    name: &str,
    fields: &[ParsedField<'a>],
) -> Result<StructLayout<'a>, Box<dyn Error>> {
    let (mut off, mut max_align) = (0usize, 1usize);
    let mut offsets = Vec::with_capacity(fields.len());
    for f in fields {
        if !off.is_multiple_of(f.align) {
            return Err(format!("implicit padding before {name}.{}", f.name).into());
        }
        offsets.push((f.name, off));
        off += f.size;
        max_align = max_align.max(f.align);
    }
    if !off.is_multiple_of(max_align) {
        return Err(format!("trailing padding in {name}").into());
    }
    Ok(StructLayout {
        size: off,
        align: max_align,
        offsets,
    })
}

fn abi_rust() -> Result<String, Box<dyn Error>> {
    let mut out = String::from(
        "// Generated by build/engine_codegen.rs from ABI_STRUCTS and ABI_ENTRIES.\n\
         pub const MAX_DEGREE: usize = 31;\n\
         pub const WIRE_SLOTS: usize = 32;\n\
         pub const MAX_POINT_BITS: usize = 32;\n\
         pub const MAX_TAIL_ROUNDS: usize = 12;\n\
         pub const MAX_MULTI_SHAPES: usize = 8;\n\
         pub(crate) const ABSENT: u32 = u32::MAX;\n\n\
         #[repr(C, align(16))]\n\
         #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]\n\
         pub(crate) struct RawF128 {\n\
             pub(crate) lo: u64,\n\
             pub(crate) hi: u64,\n\
         }\n\
         const _: () = assert!(size_of::<RawF128>() == 16 && align_of::<RawF128>() == 16);\n\n",
    );
    let emit = |buf: &mut String,
                name: &str,
                flags: u8,
                spec: &str,
                ind: &str|
     -> Result<(), Box<dyn Error>> {
        let fields = parse_fields(spec)?;
        let StructLayout {
            size,
            align,
            offsets,
        } = layout_of(name, &fields)?;
        let vis = if flags & FLAG_PUB != 0 {
            "pub"
        } else {
            "pub(crate)"
        };
        let derives = if flags & FLAG_CUDA != 0 {
            "Clone, Copy, Debug"
        } else {
            "Clone, Copy, Debug, Default, PartialEq, Eq"
        };
        writeln!(
            buf,
            "{ind}#[repr(C)]\n{ind}#[derive({derives})]\n{ind}{vis} struct {name} {{"
        )?;
        for f in &fields {
            writeln!(buf, "{ind}    pub(crate) {}: {},", f.name, f.rust_ty)?;
        }
        writeln!(
            buf,
            "{ind}}}\n{ind}const _: () = assert!(size_of::<{name}>() == {size} && align_of::<{name}>() == {align});"
        )?;
        for (fname, off) in offsets {
            writeln!(
                buf,
                "{ind}const _: () = assert!(offset_of!({name}, {fname}) == {off});"
            )?;
        }
        if flags & FLAG_COPY != 0 {
            writeln!(
                buf,
                "{ind}// SAFETY: layout verified padding-free by engine_codegen.\n\
                 {ind}unsafe impl DeviceCopy for {name} {{}}"
            )?;
        }
        writeln!(buf)?;
        Ok(())
    };
    for &(rname, _, flags, spec) in ABI_STRUCTS.iter().filter(|s| s.2 & FLAG_CUDA == 0) {
        emit(&mut out, rname, flags, spec, "")?;
    }
    out.push_str(
        "#[cfg(feature = \"cuda\")]\n\
         pub(crate) mod launch {\n\
             use std::ffi::c_void;\n\
             use std::mem::{align_of, offset_of, size_of};\n\
             use super::{\n\
                 BatchState, ChunkState, EngineCommand, TailMember, MAX_MULTI_SHAPES, MAX_POINT_BITS, MAX_TAIL_ROUNDS,\n\
             };\n\n\
             const _: () = assert!(size_of::<*const c_void>() == 8);\n\n",
    );
    for &(rname, _, flags, spec) in ABI_STRUCTS.iter().filter(|s| s.2 & FLAG_CUDA != 0) {
        emit(&mut out, rname, flags, spec, "    ")?;
    }
    out.push_str(
        "    pub(crate) mod ops {\n\
                 use std::ffi::c_void;\n\
                 use super::{\n\
                     BatchState, EngineCommand, EqJob, FusedRoundArgs, MultiPlainQuadArgs,\n\
                     MultiPlainQuadTerminalArgs, OuterDecodeArgs, OuterRowsArgs,\n\
                     OuterTerminalArgs, RouterSlotsGatherExitArgs,\n\
                     RouterSlotsGatherRoundArgs, ScheduleOpsArgs, TailArgs,\n\
                 };\n\
                 use crate::device::{Handle, Status};\n\n\
                 extern \"C\" {\n",
    );
    for &(name, params) in ABI_ENTRIES {
        writeln!(
            out,
            "            pub(crate) fn {name}({}) -> Status;",
            entry_sig(params, false)?
        )?;
    }
    out.push_str("        }\n    }\n}\n");
    Ok(out)
}

fn abi_cpp() -> Result<String, Box<dyn Error>> {
    let mut out = String::from(
        "// Generated by build/engine_codegen.rs from ABI_STRUCTS and ABI_ENTRIES.\n\
         #pragma once\n\
         namespace bje {\n\n\
         constexpr uint32_t kMaxDegree = 31;\n\
         constexpr uint32_t kWireSlots = 32;\n\
         constexpr uint32_t kMaxPointBits = 32;\n\
         constexpr uint32_t kMaxTailRounds = 12;\n\
         constexpr uint32_t kMaxMultiShapes = 8;\n\
         constexpr uint32_t kAbsent = UINT32_MAX;\n\n\
         // Precomputed GF(2^128) inverses of F128(k) for k in 0..32 (k=0 unused).\n\
         __device__ constexpr F128 kInvSmall[32] = {\n",
    );
    for k in 0u128..32 {
        let inv = gf128_inv(k)?;
        writeln!(
            out,
            "  {{0x{:016x}ull, 0x{:016x}ull}},",
            inv as u64,
            (inv >> 64) as u64
        )?;
    }
    out.push_str("};\n\n");
    for &(_, cname, _, spec) in ABI_STRUCTS {
        let fields = parse_fields(spec)?;
        let StructLayout {
            size,
            align,
            offsets,
        } = layout_of(cname, &fields)?;
        writeln!(out, "struct {cname} {{")?;
        for f in &fields {
            writeln!(out, "  {};", f.cpp_decl)?;
        }
        writeln!(
            out,
            "}};\nstatic_assert(sizeof({cname}) == {size} && alignof({cname}) == {align});"
        )?;
        for (fname, off) in offsets {
            writeln!(out, "static_assert(offsetof({cname}, {fname}) == {off});")?;
        }
        writeln!(out)?;
    }
    out.push_str("}  // namespace bje\n\nextern \"C\" {\n");
    for &(name, params) in ABI_ENTRIES {
        writeln!(out, "int {name}({});", entry_sig(params, true)?)?;
    }
    out.push_str("}\n");
    Ok(out)
}

pub fn generate(out: &Path) -> Result<(), Box<dyn Error>> {
    fs::write(out.join("engine_summands.cuh"), header()?)?;
    fs::write(out.join("engine_abi.rs"), abi_rust()?)?;
    fs::write(out.join("engine_abi.cuh"), abi_cpp()?)?;
    Ok(())
}
