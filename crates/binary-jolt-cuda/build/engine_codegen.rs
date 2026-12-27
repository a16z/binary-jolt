//! Straight-line CUDA codegen for the Phase P2 batch engine summands and Gruen
//! message reconstruction.
//!
//! Extends the SSA `Emitter` pattern of `build/round_codegen.rs` to generate
//! device-only `__device__ __forceinline__` kernels in `$OUT_DIR/engine_summands.cuh`
//! without `F128Mul{zero}` or host `#ifdef __CUDACC__` guards.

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
        // Binary field subtraction equals addition.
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
/// Shared by `ram_read_checking` cycles, `registers_read_checking` cycles, and `ram_output_check`.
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

/// `[c0, c1, c2, c3]` of the cubic `Val(X) * (Lo(X) + Pair(X) * Hi(X))` for paired registers.
fn paired_reg_cubic_monomials<O: Arithmetic>(
    ops: &O,
    lo: [O::Value; 2],
    val: [O::Value; 2],
    pair: [O::Value; 2],
    hi: [O::Value; 2],
) -> [O::Value; 4] {
    let dlo = ops.add(lo[0], lo[1]);
    let dv = ops.add(val[0], val[1]);
    let dp = ops.add(pair[0], pair[1]);
    let dh = ops.add(hi[0], hi[1]);
    let ph0 = ops.mul(pair[0], hi[0]);
    let s2 = ops.mul(dp, dh);
    let ph1 = ops.mul(pair[1], hi[1]);
    let s0 = ops.add(lo[0], ph0);
    let s1 = ops.add(dlo, ops.add(ops.add(ph1, ph0), s2));
    let s_at1 = ops.add(lo[1], ph1);
    let c0 = ops.mul(val[0], s0);
    let c3 = ops.mul(dv, s2);
    let v_at1 = ops.mul(val[1], s_at1);
    let c1 = ops.add(ops.mul(val[0], s1), ops.mul(dv, s0));
    let c2 = ops.add(ops.add(ops.add(v_at1, c0), c3), c1);
    [c0, c1, c2, c3]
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

/// Unscaled monomials `[p0, p1, p2, p3, p4]` of `l(X) * (c0 + c1 X + c2 X^2 + c3 X^3)`.
fn gruen_quartic_unscaled<O: Arithmetic + Constants>(
    ops: &O,
    coeffs: [O::Value; 4],
    scalar: O::Value,
    tau: O::Value,
) -> [O::Value; 5] {
    let [c0, c1, c2, c3] = coeffs;
    let one = ops.one();
    let l0 = ops.mul(scalar, ops.add(one, tau));
    let p0 = ops.mul(l0, c0);
    let p1 = ops.add(ops.mul(l0, c1), ops.mul(scalar, c0));
    let p2 = ops.add(ops.mul(l0, c2), ops.mul(scalar, c1));
    let p3 = ops.add(ops.mul(l0, c3), ops.mul(scalar, c2));
    let p4 = ops.mul(scalar, c3);
    [p0, p1, p2, p3, p4]
}

/// Evaluates `p0 + r * (p1 + r * (p2 + r * p3))` to advance the unscaled running claim.
fn horner_cubic<O: Arithmetic>(ops: &O, poly: [O::Value; 4], r: O::Value) -> O::Value {
    let a = ops.add(poly[2], ops.mul(r, poly[3]));
    let b = ops.add(poly[1], ops.mul(r, a));
    ops.add(poly[0], ops.mul(r, b))
}

/// Evaluates degree-4 polynomial at `r` to advance the unscaled running claim.
fn horner_quartic<O: Arithmetic>(ops: &O, poly: [O::Value; 5], r: O::Value) -> O::Value {
    let a = ops.add(poly[3], ops.mul(r, poly[4]));
    let b = ops.add(poly[2], ops.mul(r, a));
    let c = ops.add(poly[1], ops.mul(r, b));
    ops.add(poly[0], ops.mul(r, c))
}

/// Linear multilinear bind `lo + r * (lo + hi)` in characteristic 2.
fn bind_linear<O: Arithmetic>(ops: &O, pair: [O::Value; 2], r: O::Value) -> O::Value {
    ops.add(pair[0], ops.mul(r, ops.add(pair[0], pair[1])))
}

/// Prefix-equality padding weight `weight * (1 + challenge)` in characteristic 2.
fn batch_pad_weight<O: Arithmetic + Constants>(ops: &O, weight: O::Value, r: O::Value) -> O::Value {
    ops.mul(weight, ops.add(ops.one(), r))
}

/// Degree-2 wire layout `[c0, c2, c1]` from `[q0, q1, lead]` where `c1 = q0 + q1 + lead`.
fn deg2_wire_from_moments<O: Additive>(ops: &O, moments: [O::Value; 3]) -> [O::Value; 3] {
    let [q0, q1, lead] = moments;
    let c1 = ops.add(ops.add(q0, q1), lead);
    [q0, lead, c1]
}

pub fn header() -> Result<String, Box<dyn Error>> {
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
        "paired_reg_cubic_monomials",
        &[("lo", 2), ("val", 2), ("pair", 2), ("hi", 2)],
        |ops, v| {
            paired_reg_cubic_monomials(
                ops,
                [v[0][0], v[0][1]],
                [v[1][0], v[1][1]],
                [v[2][0], v[2][1]],
                [v[3][0], v[3][1]],
            )
            .to_vec()
        },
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
        "gruen_quartic_unscaled",
        &[("coeffs", 4), ("scalar", 1), ("tau", 1)],
        |ops, v| {
            gruen_quartic_unscaled(ops, [v[0][0], v[0][1], v[0][2], v[0][3]], v[1][0], v[2][0])
                .to_vec()
        },
    )?);
    text.push_str(&Emitter::function(
        "horner_cubic",
        &[("poly", 4), ("r", 1)],
        |ops, v| {
            vec![horner_cubic(
                ops,
                [v[0][0], v[0][1], v[0][2], v[0][3]],
                v[1][0],
            )]
        },
    )?);
    text.push_str(&Emitter::function(
        "horner_quartic",
        &[("poly", 5), ("r", 1)],
        |ops, v| {
            vec![horner_quartic(
                ops,
                [v[0][0], v[0][1], v[0][2], v[0][3], v[0][4]],
                v[1][0],
            )]
        },
    )?);
    text.push_str(&Emitter::function(
        "bind_linear",
        &[("pair", 2), ("r", 1)],
        |ops, v| vec![bind_linear(ops, [v[0][0], v[0][1]], v[1][0])],
    )?);
    text.push_str(&Emitter::function(
        "batch_pad_weight",
        &[("weight", 1), ("r", 1)],
        |ops, v| vec![batch_pad_weight(ops, v[0][0], v[1][0])],
    )?);
    text.push_str(&Emitter::function(
        "deg2_wire_from_moments",
        &[("moments", 3)],
        |ops, v| deg2_wire_from_moments(ops, [v[0][0], v[0][1], v[0][2]]).to_vec(),
    )?);
    text.push_str("}  // namespace bje_recipe\n");
    Ok(text)
}

pub fn generate(out: &Path) -> Result<(), Box<dyn Error>> {
    fs::write(out.join("engine_summands.cuh"), header()?)?;
    Ok(())
}
