//! Zero-knowledge BitZ candidates, steps 1 to 3 of `specs/zk-bitz.md` ("Planner and
//! admission"): for each `r_max`, the pad block, the prime source with its charge `G`, and the
//! split lists of the witness and pad blocks under step 2's constraints. Step 4 prices and
//! selects the tuples. Until it exists, the witness frontier is the clear generator under the
//! one-column stop rule (`generate::terminal_candidates`), which only the clear pricing prunes.

use super::super::geometry::{merged_rows, Level, PadBlock};
use super::super::prime::{Charge, PrimeSource, ZkSites};
use super::{fq_sends, BitzVersion, FqSites, PlanError, ScheduleRequest};

/// The clear P5 inputs of a reservation and `E`, the most equations of one reserved record.
#[derive(Clone, Copy, Debug)]
pub(in crate::bitz::plan) struct ZkRequest {
    pub request: ScheduleRequest,
    pub equations: u64,
}

/// The candidates of one `r_max`: its pad block and its admissible prime source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::bitz::plan) struct Bucket {
    pub r_max: u8,
    pub pad: PadBlock,
    pub source: PrimeSource,
    pub charge: Charge,
}

/// The nonterminal row exponents of one block and the exponent it stops at.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::bitz::plan) struct Splits {
    pub rows: Vec<u8>,
    pub stop: u8,
}

/// A step 2 tuple: both blocks' splits and the merged terminal column of `2^r` rows.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::bitz::plan) struct Tuple {
    pub witness: Splits,
    pub pad: Splits,
    pub r: u8,
}

impl ZkRequest {
    /// `L = Q + 10`: the clear integer PIOP's sends with `E` triples, the residual pairs and
    /// the batch send `(a, d)`.
    pub fn sends(&self) -> Result<u64, PlanError> {
        let residual = 2 * ZkSites::RESIDUAL_ROUNDS + ZkSites::BATCH_SENDS;
        fq_sends(self.request.log_records, self.request.log_N, self.equations)?
            .checked_add(residual)
            .ok_or(PlanError::Overflow)
    }

    /// Steps 1 and 3: every `r_max` through `r_log_cap_for(n)`, not truncated at `n`, whose
    /// source meets the grind limits.
    pub fn buckets(&self, version: &BitzVersion) -> Result<Vec<Bucket>, PlanError> {
        let ScheduleRequest {
            log_N,
            log_records,
            guards,
            defect_bits,
            ..
        } = self.request;
        let sites = ZkSites(FqSites::new(log_records, log_N, guards));
        let sends = self.sends()?;
        let mut buckets = Vec::new();
        for r_max in 1..=version.r_log_cap_for(log_N) {
            let pad = PadBlock::new(sends, r_max)?;
            if let Some((source, charge)) = PrimeSource::choose_zk(defect_bits, r_max, sites)? {
                buckets.push(Bucket {
                    r_max,
                    pad,
                    source,
                    charge,
                });
            }
        }
        Ok(buckets)
    }
}

impl Bucket {
    /// Step 2's tuples over `witness`: every pad split list, one terminal column, and
    /// `max(X ++ Y ++ [r]) = r_max`.
    pub fn tuples(&self, witness: &[Splits]) -> Result<Vec<Tuple>, PlanError> {
        let pads = block_splits(self.pad.start, self.pad.least_split, self.r_max);
        let mut tuples = Vec::new();
        for x in witness {
            for y in &pads {
                let r = merged_rows(x.stop, Some(y.stop))?;
                let rows = x.rows.iter().chain(&y.rows).copied();
                if rows.chain([r]).max() == Some(self.r_max) {
                    tuples.push(Tuple {
                        witness: x.clone(),
                        pad: y.clone(),
                        r,
                    });
                }
            }
        }
        Ok(tuples)
    }
}

/// Every split list of a block of `2^start` terms with row exponents at most `r_max`, the
/// first at least `least`.
pub(in crate::bitz::plan) fn block_splits(start: u8, least: u8, r_max: u8) -> Vec<Splits> {
    fn walk(t: u8, least: u8, r_max: u8, rows: &mut Vec<u8>, out: &mut Vec<Splits>) {
        out.push(Splits {
            rows: rows.clone(),
            stop: t,
        });
        for s in least..=r_max {
            if let Some(next) = Level::split(t, s, least, r_max) {
                rows.push(s);
                walk(next, 0, r_max, rows, out);
                let _ = rows.pop();
            }
        }
    }
    let mut out = Vec::new();
    walk(start, least, r_max, &mut Vec::new(), &mut out);
    out
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "the vectors index the fixed catalogue; a missing plan or other planner error fails the test"
)]
mod tests {
    use super::super::generate::terminal_candidates;
    use super::super::Tail;
    use super::*;
    use crate::bitz::plan::catalog::IntegerClass;
    use crate::bitz::plan::layout::Present;
    use crate::bitz::plan::plan_present;
    use std::collections::BTreeMap;

    type Counts = [u64; IntegerClass::COUNT];

    /// The `log_N` of a capacity vector and the work of its one-column schedule at `budget`.
    fn one_column(
        counts: &Counts,
        xbigint: bool,
        budget: u64,
        buckets: &mut BTreeMap<(u8, u8), Vec<Tail>>,
    ) -> (u8, Option<u64>) {
        let base = [BitzVersion::DEFAULT, BitzVersion::XBIGINT][usize::from(xbigint)];
        let m = IntegerClass::ALL.map(|class| class.is_m());
        let mut present =
            Present::all(&std::array::from_fn(|i| counts[i] * u64::from(m[i]))).unwrap();
        for (i, &class) in IntegerClass::ALL.iter().enumerate() {
            if !m[i] && counts[i] != 0 {
                present.push(Present::bigint(class, counts[i]).unwrap());
            }
        }
        let total: u64 = counts.iter().sum();
        let log_T = total.next_power_of_two().trailing_zeros().max(1) as u8;
        let version = BitzVersion {
            work_budget: budget,
            ..base
        };
        let mut log_N = 0;
        let plan = plan_present(&present, log_T, &version, None, |request, version| {
            log_N = request.log_N;
            request.select(version, None, |n, r_max, _| {
                let bucket = buckets.entry((n, r_max));
                // Both models share the weights that price a bucket.
                let tails =
                    bucket.or_insert_with(|| terminal_candidates(n, r_max, version, true).unwrap());
                Ok(tails.clone())
            })
        });
        match plan {
            Ok(plan) => (log_N, Some(plan.unwrap().schedule.work)),
            Err(PlanError::NoSchedule) => (log_N, None),
            Err(error) => panic!("{error:?}"),
        }
    }

    // keep: (c) Under the clear pricing, the one-column stop reproduces the offline replay
    // population of `specs/zk-bitz.md`: four mixed minima, and fits for the other vectors.
    #[test]
    fn one_column_replay_reproduces_the_offline_minima() {
        use IntegerClass::{Mul, Mulw, Rem, Secp256k1InvMod, Secp256k1MulMod};
        let at = |class: IntegerClass| IntegerClass::ALL.iter().position(|&c| c == class).unwrap();
        let only = |class, cap| -> Counts {
            let mut counts = [0; IntegerClass::COUNT];
            counts[at(class)] = cap;
            counts
        };
        let every = |cap| -> Counts { [cap; IntegerClass::COUNT] };
        let is_m = |i: usize| IntegerClass::ALL[i].is_m();
        let mut dm: Counts = std::array::from_fn(|i| u64::from(is_m(i)) * ((1 << 22) - 1));
        dm[at(Rem)] += 1 << 23;
        let k: [u8; IntegerClass::COUNT] = [
            18, 18, 18, 18, 19, 20, 19, 20, 20, 21, 21, 20, 21, 18, 16, 18, 16, 18, 16, 18, 16, 18,
            16,
        ];
        let split = |s: u8| -> Counts { std::array::from_fn(|i| (1u64 << (k[i] - s)) - 1) };
        let mut near_32 = every((1 << 18) - 1);
        near_32[at(Secp256k1MulMod)] = 685_145;
        let mut near_33: Counts = std::array::from_fn(|i| match i {
            _ if is_m(i) => (1 << 17) - 1,
            _ if format!("{:?}", IntegerClass::ALL[i]).ends_with("MulMod") => (1 << 20) - 1,
            _ => (1 << 18) - 1,
        });
        near_33[at(Secp256k1MulMod)] = 1_177_918;
        let mut dense = every(511);
        dense[at(Secp256k1MulMod)] += (1 << 24) - (1 << 20);
        let mut tiles: Counts = std::array::from_fn(|i| if is_m(i) && i < 11 { 1023 } else { 511 });
        tiles[at(Secp256k1MulMod)] = (1 << 24) - (1 << 15) - 1;
        let mut mix = only(Rem, 1 << 24);
        mix[at(Secp256k1MulMod)] = 3 << 22;

        let mut fitting = Vec::new();
        for xbigint in [false, true] {
            fitting.extend((7..=34).map(|n| (xbigint, n, only(Mulw, 1 << (n - 7)))));
            fitting.extend((8..=35).map(|n| (xbigint, n, only(Mul, 1 << (n - 8)))));
            fitting.push((xbigint, 34, dm));
        }
        fitting.extend((9..=36).map(|n| (false, n, only(Rem, 1 << (n - 9)))));
        fitting.extend((10..=35).map(|n| (true, n, only(Secp256k1InvMod, 1 << (n - 10)))));
        fitting.extend((11..=35).map(|n| (true, n, only(Secp256k1MulMod, 1 << (n - 11)))));
        fitting.push((true, 14, every(1)));
        fitting.extend((2..=18).map(|k| (true, k + 14, every((1 << k) - 1))));
        fitting.extend([
            (true, 30, split(2)),
            (true, 31, split(1)),
            (true, 32, near_32),
        ]);
        fitting.push((true, 35, mix));
        assert_eq!(fitting.len(), 85 + 57 + 51 + 24 - 2);

        let mut buckets = BTreeMap::new();
        for (xbigint, n, counts) in &fitting {
            let budget = [BitzVersion::DEFAULT, BitzVersion::XBIGINT][usize::from(*xbigint)];
            let (log_N, work) = one_column(counts, *xbigint, budget.work_budget, &mut buckets);
            assert!(log_N == *n && work.is_some(), "{n} {counts:?}");
        }
        for (n, counts, minimum) in [
            (32, split(0), 134_255),
            (33, near_33, 136_682),
            (35, dense, 133_367),
            (35, tiles, 135_179),
        ] {
            let fit = one_column(&counts, true, minimum, &mut buckets);
            assert_eq!(fit, (n, Some(minimum)));
            assert_eq!(
                one_column(&counts, true, minimum - 1, &mut buckets),
                (n, None)
            );
        }
    }

    // keep: (c) Step 2's tuples equal a direct search over every row sequence.
    #[test]
    fn tuples_match_a_direct_search() {
        let request = |log_N| ZkRequest {
            request: ScheduleRequest {
                log_N,
                defect_bits: 64,
                log_records: 0,
                fq_rows: 1,
                fq_multiplications: 0,
                late: None,
                guards: false,
            },
            equations: 1,
        };
        // The smallest arithmetic needs 28 pads, a 2^13 pad block and a first split of 5 rows.
        let smallest = request(7);
        assert_eq!(smallest.sends(), Ok(28));
        assert_eq!(
            PadBlock::new(28, 12),
            Ok(PadBlock {
                start: 13,
                least_split: 5
            })
        );
        let r_maxes = |log_N| -> Vec<u8> {
            let buckets = request(log_N).buckets(&BitzVersion::DEFAULT).unwrap();
            buckets.iter().map(|bucket| bucket.r_max).collect()
        };
        assert_eq!(r_maxes(7), (1..=9).collect::<Vec<_>>());

        // Every sequence of row exponents up to the row limit, kept when each split shrinks
        // its block and the first meets the least split.
        let mut sequences = vec![Vec::new()];
        for len in 0..5 {
            let longer: Vec<Vec<u8>> = sequences
                .iter()
                .filter(|rows| rows.len() == len)
                .flat_map(|rows| (1..=12).map(move |s| [rows.as_slice(), &[s]].concat()))
                .collect();
            sequences.extend(longer);
        }
        let direct = |start: u8, least: u8, r_max: u8| -> Vec<Splits> {
            let stop = |rows: &[u8]| {
                rows.iter().enumerate().try_fold(start, |t, (i, &s)| {
                    let allowed = s >= 8 && s < t && s <= r_max && (i > 0 || s >= least);
                    allowed.then(|| t + 7 - s)
                })
            };
            let splits = sequences.iter().filter_map(|rows| {
                stop(rows).map(|stop| Splits {
                    rows: rows.clone(),
                    stop,
                })
            });
            splits.collect()
        };
        // Five splits reach every stop of these pad blocks: 2^13 terms from r_max = 8, and no
        // split below it.
        for log_N in [7, 8, 9] {
            for bucket in request(log_N).buckets(&BitzVersion::DEFAULT).unwrap() {
                let (r_max, pad) = (bucket.r_max, bucket.pad);
                let witness = block_splits(log_N, 0, r_max);
                let pads = direct(pad.start, pad.least_split, r_max);
                let mut expected = Vec::new();
                for x in direct(log_N, 0, r_max) {
                    for y in pads.iter().cloned() {
                        let terms = (1u32 << x.stop) + (1 << y.stop);
                        let r = (0..32u8).find(|&r| 1u32 << r >= terms).unwrap();
                        let rows = x.rows.iter().chain(&y.rows).chain([&r]);
                        if rows.max() == Some(&r_max) {
                            expected.push(Tuple {
                                witness: x.clone(),
                                pad: y,
                                r,
                            });
                        }
                    }
                }
                let mut tuples = bucket.tuples(&witness).unwrap();
                tuples.sort();
                expected.sort();
                assert_eq!(tuples, expected, "{log_N} {r_max}");
            }
        }
    }
}
