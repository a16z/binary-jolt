//! Markdown reports of a certified manifest: the size tables, the committed-mode
//! openings and the composed soundness bounds. Every printed decimal is the exact value
//! rounded half to even.

use std::collections::HashMap;
use std::fmt::Write;

use binary_jolt_verifier::whir::params::LevelKind;
use binary_jolt_verifier::whir::params::ParameterSet;
use num::bigint::BigInt;
use num::{BigRational, Integer, Signed};
use thiserror::Error;

use binary_jolt_arith::LOG_T_MAX;
use binary_jolt_verifier::grinding::policy::DEFAULT_MAX_BITS;

use crate::certificate::{certify_private, Certified};
use crate::compose::{
    compose, execution_rows, milli_log2, public_floor, public_front_ends, scaled_six, Bound,
    COMMITTED_KAPPA_MILLI, COMPOSE_HEADER, PUBLIC_KAPPA_MILLI,
};
use crate::cost::Wire;
use crate::exact::{Bytes, Dyadic};
use crate::geometry::level0_layout;
use crate::join::{committed_openings, Choice, Opening, SliceJoin};
use crate::levels::{base_forbidden, Level};
use crate::phases::entry_phases;
use crate::row::{Row, RowId};
use crate::search::{search_private_row, search_row};

/// `x` rounded half to even at `places` decimals.
fn fixed(x: &BigRational, places: u32) -> String {
    let scale = BigInt::from(10u32).pow(places);
    let scaled = x.abs() * BigRational::from_integer(scale.clone());
    let (whole, rest) = scaled.numer().div_rem(scaled.denom());
    let twice = rest * 2u32;
    let up = twice > *scaled.denom() || twice == *scaled.denom() && whole.is_odd();
    let rounded = if up { whole + 1u32 } else { whole };
    let (int, frac) = rounded.div_rem(&scale);
    let sign = if x.is_negative() { "-" } else { "" };
    if places == 0 {
        format!("{sign}{int}")
    } else {
        format!("{sign}{int}.{frac:0>width$}", width = places as usize)
    }
}

/// `x` rounded half to even to an integer, with thousands separators.
fn show(x: &BigRational) -> String {
    let digits = fixed(x, 0);
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn milliseconds(row_seconds: &BigRational) -> String {
    fixed(&(row_seconds * BigRational::from_integer(1000.into())), 4)
}

fn bytes(x: Bytes) -> BigRational {
    x.to_rational()
}

fn initial(kind: LevelKind) -> char {
    kind.name().chars().next().unwrap_or('?')
}

fn trace_row(certified: &Certified, t: u32, set: ParameterSet) -> Result<&Row, ReportError> {
    certified
        .traces()
        .iter()
        .find(|r| r.id == RowId::Trace { t, set })
        .ok_or_else(|| {
            ReportError(format!(
                "no certified row for {} at log T = {t}",
                set.name()
            ))
        })
}

/// The Johnson trace, static and snapshot size tables.
pub fn table(certified: &Certified, sets: &[ParameterSet]) -> Result<String, ReportError> {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "| set | log T | Johnson opening | Folds | Levels (kind:A0/n,Q) |"
    );
    let _ = writeln!(out, "|:--|--:|--:|:--|:--|");
    for &set in sets {
        for t in [16, 20, 22, 24, 26, 28, 30, 32] {
            let b = trace_row(certified, t, set)?;
            let folds: Vec<String> = b.levels.iter().map(|v| v.level.k.to_string()).collect();
            let desc: Vec<String> = b
                .levels
                .iter()
                .map(|v| {
                    let v = &v.level;
                    let ratio = BigRational::new(v.a0.unwrap_or(0).into(), BigInt::from(v.n()));
                    format!("{}:{},{}", initial(v.kind), fixed(&ratio, 3), v.q)
                })
                .collect();
            let _ = writeln!(
                out,
                "| {} | {t} | {} | {} | {} |",
                set.name(),
                show(&bytes(b.bytes)),
                folds.join(","),
                desc.join(", ")
            );
        }
    }
    let levels = |row: &Row| -> String {
        let parts: Vec<String> = row
            .levels
            .iter()
            .map(|v| format!("{},{},{}", initial(v.level.kind), v.level.d, v.level.q))
            .collect();
        parts.join(", ")
    };
    let _ = writeln!(out);
    let _ = writeln!(out, "| b_s | Johnson opening | levels (kind,d,Q) |");
    let _ = writeln!(out, "|--:|--:|:--|");
    for row in certified.statics() {
        let RowId::Static { b_s } = row.id else {
            continue;
        };
        let _ = writeln!(
            out,
            "| {b_s} | {} | {} |",
            show(&bytes(row.bytes)),
            levels(row)
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| s | Johnson snapshot | grinding ms | certificate 2^128 F_V | levels (kind,d,Q) |"
    );
    let _ = writeln!(out, "|--:|--:|--:|--:|:--|");
    for row in certified.snapshots() {
        let RowId::Snapshot { s } = row.id else {
            continue;
        };
        // The opening's own bound, without the commit session.
        let bound = Bound::of_phases(&row.opening_phases(false));
        let _ = writeln!(
            out,
            "| {s} | {} | {} | {} | {} |",
            show(&bytes(row.bytes)),
            milliseconds(&row.seconds.to_rational()),
            scaled_six(&bound.fv),
            levels(row)
        );
    }
    Ok(out)
}

/// The private (zero-knowledge) trace rows at each logical `(log T, carried fields)`,
/// certified and priced next to the clear default-set row of the same size, and their
/// grinding sites level by level.
pub fn private_report(points: &[(u32, u64)]) -> Result<String, ReportError> {
    let (mut rows, mut sites) = (String::new(), String::new());
    let _ = writeln!(
        rows,
        "| log T | carried | root | k | K | E | p | r | A0 | Q clear → ZK | clear bytes | clear bytes, fixed wire | ZK bytes | increase | κ_avg clear → ZK | hiding bits |\n|--:|--:|:--|:--|:--|:--|:--|:--|:--|:--|--:|--:|--:|--:|--:|--:|"
    );
    let _ = writeln!(
        sites,
        "| log T | carried | root | entry bits | fold bits | position bits | far threshold | base bits | base witness (m, D, B) | base X |\n|--:|--:|:--|:--|:--|:--|:--|--:|:--|--:|"
    );
    let milli = |m: u64| format!("{}.{:03}", m / 1000, m % 1000);
    for &(t, carry) in points {
        if !(1..=u32::from(LOG_T_MAX)).contains(&t) || carry >= 1 << 33 {
            return Err(ReportError::new(format!(
                "log T = {t} outside 1..={LOG_T_MAX} or {carry} carried fields from 2^33"
            )));
        }
        let missing = || ReportError::new(format!("no row at log T = {t} with {carry} carried"));
        let id = RowId::Trace {
            t,
            set: ParameterSet::default(),
        };
        let clear = search_row(id, DEFAULT_MAX_BITS).ok_or_else(missing)?;
        let (_, clear_milli) = public_floor(&clear, &public_front_ends(t));
        let clear_fixed = bytes(clear.bytes_on(Wire::Fixed));
        let (k0, _, _) = level0_layout(RowId::Private { t, carry }.mu(), 1);
        for (root, widths) in [("any", 3..=8), ("clear", k0..=k0)] {
            let private = search_private_row(t, carry, widths).ok_or_else(missing)?;
            let bounds =
                certify_private(&private, t, carry).map_err(|e| ReportError::new(e.to_string()))?;
            let each = |row: &Row, f: &dyn Fn(usize, &Level) -> String| {
                let values: Vec<String> = row
                    .levels
                    .iter()
                    .enumerate()
                    .map(|(i, b)| f(i, &b.level))
                    .collect();
                values.join(",")
            };
            let lanes = |v: &Level| {
                v.lanes
                    .clone()
                    .unwrap_or_else(|| unreachable!("a private level"))
            };
            let _ = writeln!(
            rows,
            "| {t} | {carry} | {root} | {} | {} | {} | {} | {} | {} | {} → {} | {} | {} | {} | {} | {} → {} | {} |",
            each(&private, &|_, v| v.k.to_string()),
            each(&private, &|_, v| v.big_k().to_string()),
            each(&private, &|_, v| v.extra().to_string()),
            each(&private, &|_, v| lanes(v).p.to_string()),
            each(&private, &|_, v| lanes(v).r.to_string()),
            each(&private, &|_, v| v.a0.unwrap_or(0).to_string()),
            each(&clear, &|_, v| v.q.to_string()),
            each(&private, &|_, v| v.q.to_string()),
            show(&bytes(clear.bytes)),
            show(&clear_fixed),
            show(&bytes(private.bytes)),
            show(&(bytes(private.bytes) - &clear_fixed)),
            milli(clear_milli),
            milli(bounds.kappa_milli),
            bounds.hiding_bits,
        );
            let entry = |i: usize, v: &Level| {
                let previous = i.checked_sub(1).map(|p| private.levels[p].level.q);
                let (phases, _) = entry_phases(v, i, previous, private.role());
                phases.iter().map(|p| p.bits).sum::<u32>().to_string()
            };
            let folds = |_, v: &Level| {
                let mut runs: Vec<(u32, usize)> = Vec::new();
                for &g in &v.gf {
                    match runs.last_mut() {
                        Some((bits, count)) if *bits == g => *count += 1,
                        _ => runs.push((g, 1)),
                    }
                }
                let runs: Vec<String> = runs.iter().map(|(g, n)| format!("{g}^{n}")).collect();
                runs.join(" ")
            };
            let last = &private.levels[private.levels.len() - 1].level;
            let (base_bits, (m, big_d, b)) = lanes(last).base.unwrap_or_else(|| unreachable!());
            let _ = writeln!(
            sites,
            "| {t} | {carry} | {root} | {} | {} | {} | {} | {base_bits} | ({m}, {big_d}, {b}) | {} |",
            each(&private, &entry),
            each(&private, &folds).replace(',', " / "),
            each(&private, &|_, v| v.gq.to_string()),
            each(&private, &|_, v| v.far_agreement().unwrap_or(0).to_string()),
            base_forbidden(last.k, last.length(), last.d),
        );
        }
    }
    Ok(format!(
        "{rows}\nOpening bytes: clear rows on the clear wire (expected LEB128 nonces, count words, \
         paths rounded per level) and on the fixed wire of private rows (8-byte nonces, inferred \
         counts, exact path fractions). Root \"any\" searches every width 3 <= k_0 <= 8, \"clear\" \
         the clear root width. κ_avg composes with the clear public front ends. The \
         hiding bits cover only the unopened-leaf term of the per-query account \
         Adv(Q) <= Q / 2^128; the root and duplex terms are added when the full account is \
         certified (milestone M8). Prover time is unavailable.\n\n{sites}\n\
         Entry bits use the clear entry calculation: level 0's bridge of degree 127 and a later \
         level's previous Q, without the private padding, equation-batching and packing phases, \
         until the opening track prices them. \
         The base charge is 1 + 2L residual units, as at an ordinary level; X bounds |U_star| >= (q - 1)(q - 1 - X).\n"
    ))
}

/// A report request that fails validation or violates a soundness floor.
#[derive(Debug, Error)]
#[error("report: {0}")]
pub struct ReportError(String);

impl ReportError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

/// The committed-mode openings of a certified manifest for nonempty, distinct parameter
/// sets: one per `(set, log T, b_s)`, whose slice-join tails may use any set. Only
/// [`openings`] builds one, so [`join_report`], [`compose_report`] and
/// [`crate::families_report`] find every opening and trace row they look up.
pub struct Openings<'a> {
    certified: &'a Certified,
    sets: Vec<ParameterSet>,
    list: Vec<Opening>,
}

impl<'a> Openings<'a> {
    pub(crate) fn certified(&self) -> &'a Certified {
        self.certified
    }

    pub(crate) fn sets(&self) -> &[ParameterSet] {
        &self.sets
    }

    pub(crate) fn list(&self) -> &[Opening] {
        &self.list
    }
}

/// The committed-mode openings of `certified` for `sets`.
pub fn openings<'a>(
    certified: &'a Certified,
    sets: &[ParameterSet],
) -> Result<Openings<'a>, ReportError> {
    if sets.is_empty() {
        return Err(ReportError("no parameter set".into()));
    }
    if let Some(set) = sets
        .iter()
        .enumerate()
        .find_map(|(i, set)| sets[..i].contains(set).then_some(set))
    {
        return Err(ReportError(format!("parameter set {} repeats", set.name())));
    }
    let tails = certified.candidates().trace();
    if let Some(set) = sets.iter().find(|set| !tails.contains(set)) {
        return Err(ReportError(format!(
            "parameter set {} is not a trace candidate",
            set.name()
        )));
    }
    Ok(Openings {
        certified,
        sets: sets.to_vec(),
        list: committed_openings(certified.traces(), certified.statics(), sets, &tails),
    })
}

/// Show the default trace set when requested, otherwise the first requested set.
#[expect(
    clippy::expect_used,
    reason = "Openings holds one opening per (set, log T, b_s) of a nonempty set list"
)]
pub fn join_report(openings: &Openings) -> String {
    let joins = openings
        .list
        .iter()
        .filter(|o| matches!(o.choice, Choice::SliceJoin(_)))
        .count();
    let other = openings
        .list
        .iter()
        .filter(|o| o.source.set != o.set)
        .count();
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Certified {} committed-mode openings ({joins} slice joins, {other} on a source other than \
         the configured set); every phase error <= 2^-128 and every site within its class maximum.",
        openings.list.len()
    );
    let _ = writeln!(out, "| log T | b_s | set | selected | source set | entrances (trace, static) | bytes | two recursions | grinding ms |");
    let _ = writeln!(out, "|--:|--:|:--|:--|:--|:--|--:|--:|--:|");
    let default = ParameterSet::default();
    let set = if openings.sets.contains(&default) {
        default
    } else {
        openings.sets[0]
    };
    for (t, b_s) in [
        (16, 16),
        (20, 21),
        (22, 21),
        (22, 22),
        (24, 21),
        (26, 24),
        (32, 21),
        (32, 29),
    ] {
        let o = openings
            .list
            .iter()
            .find(|o| (o.t, o.set, o.b_s) == (t, set, b_s))
            .expect("every committed opening is selected");
        let (name, entrances) = match o.choice {
            Choice::TwoRecursions { .. } => ("two recursions", "-".to_string()),
            Choice::SliceJoin(SliceJoin { it, js, m, .. }) => (
                "slice join",
                format!("L{}, L{}; tail M={m}", it - 1, js - 1),
            ),
        };
        let _ = writeln!(
            out,
            "| {t} | {b_s} | {} | {name} | {} | {entrances} | {} | {} | {} |",
            set.name(),
            o.source.set.name(),
            show(&bytes(o.bytes)),
            show(&bytes(o.two_recursions)),
            milliseconds(&o.seconds.to_rational())
        );
    }
    out
}

/// The composed soundness bounds of each set of `openings`, from its Johnson trace rows.
pub fn compose_report(openings: &Openings) -> Result<String, ReportError> {
    type StaticBounds<'a> = HashMap<(u32, u8), Vec<(u32, &'a Bound, &'a Bound)>>;
    let mut statics: StaticBounds = HashMap::new();
    for o in &openings.list {
        statics
            .entry((o.t, o.set.id()))
            .or_default()
            .push((o.b_s, &o.commit, &o.bound));
    }
    for bounds in statics.values_mut() {
        bounds.sort_by_key(|b| b.0);
    }
    let traces: Vec<&Row> = execution_rows(openings.certified.traces())
        .filter(|r| matches!(r.id, RowId::Trace { set, .. } if openings.sets.contains(&set)))
        .collect();
    let rows = compose(
        &traces,
        |row: &Row| {
            let RowId::Trace { t, set, .. } = row.id else {
                unreachable!("trace rows")
            };
            statics[&(t, set.id())]
                .iter()
                .map(|b| (b.1.clone(), b.2.clone()))
                .collect()
        },
        &openings.sets,
    );
    let unit = Dyadic::units(1_u32);
    let mut out = String::new();
    let _ = writeln!(out, "{COMPOSE_HEADER}");
    for row in rows {
        let public_milli = milli_log2(&row.public.0);
        if row.public_eta != unit || public_milli < PUBLIC_KAPPA_MILLI {
            return Err(ReportError::new(format!(
                "{}: public kappa_avg {}.{:03} below floor or eta != 2^-128",
                row.set.name(),
                public_milli / 1000,
                public_milli % 1000
            )));
        }
        let committed_milli = milli_log2(&row.committed.0);
        if row.committed_eta != unit || committed_milli < COMMITTED_KAPPA_MILLI {
            return Err(ReportError::new(format!(
                "{}: committed kappa_avg {}.{:03} below floor or eta != 2^-128",
                row.set.name(),
                committed_milli / 1000,
                committed_milli % 1000
            )));
        }
        let _ = writeln!(out, "{}", row.line());
    }
    Ok(out)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::candidates::Candidates;
    use crate::certificate::check;
    use crate::emit::parse_manifest;

    fn certified() -> Certified {
        let manifest = parse_manifest(
            include_str!("../../../scripts/binary_jolt_johnson_schedules.json"),
            &Candidates::legacy(),
        )
        .unwrap();
        check(&manifest).unwrap()
    }

    /// `r2-s2` composed alone reproduces its line of the six-set report.
    #[test]
    fn one_set_composes_alone() {
        let certified = certified();
        let sets = Candidates::legacy().trace();
        let openings = openings(&certified, &sets[5..]).unwrap();
        assert_eq!(
            compose_report(&openings).unwrap(),
            format!(
                "{COMPOSE_HEADER}\n{}",
                include_str!("report/fixtures/r2_s2_composition.txt")
            )
        );
    }

    #[test]
    fn openings_need_nonempty_distinct_sets() {
        let certified = certified();
        let sets = Candidates::legacy().trace();
        let err = openings(&certified, &[]).err().unwrap();
        assert_eq!(err.to_string(), "report: no parameter set");
        let err = openings(&certified, &[sets[1], sets[0], sets[1]])
            .err()
            .unwrap();
        assert_eq!(err.to_string(), "report: parameter set r2-s1 repeats");
    }
}
