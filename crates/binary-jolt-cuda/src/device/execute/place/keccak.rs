use std::mem::size_of_val;

use binary_jolt_arith::family::capacity::ranges;
use binary_jolt_arith::family::pointer::packed::RecordSpan;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_isa::PortCall;
use binary_jolt_prover::family::FamilyWitness;
use binary_jolt_verifier::stages::link::keccak_port::KeccakSegment;
use binary_jolt_verifier::statement::FamilyDescriptor;

use super::{narrow, pod_bytes, ExecError, ExecSidecarArena, Field, Handle, Tile, INVALID};
use crate::device::ffi::bjg_exec_keccak;

#[repr(C)]
struct Keccak {
    ports: Handle,
    tape: Handle,
    post: Handle,
    indices: Handle,
    rules: Handle,
    rows: Handle,
    fault: Handle,
    tape_words: u64,
    post_words: u64,
    lowest: u64,
    port_count: u32,
    live: u32,
    capacity: u32,
    rule_count: u32,
    height: u32,
    sponge: u32,
    codes: [u32; 2],
}

const _: () = assert!(size_of::<Keccak>() == 112);

impl ExecSidecarArena {
    pub(super) fn place_keccak(
        &self,
        descriptor: &FamilyDescriptor,
        witness: &FamilyWitness,
        offset: u64,
        rows: usize,
    ) -> Result<(), ExecError> {
        let ctx = &self.scratch.ctx;
        for family in descriptor.keccak_ports() {
            let shape = &family.shape;
            let partition = shape.partition();
            let calls = witness.device_call_headers().ok_or(INVALID)?;
            if calls.len() != self.count as usize || family.rects.len() != shape.exponents().len() {
                return Err(INVALID);
            }
            // The router's partition order is the stable subsequence of the
            // executor's port stream. Only the ordinals cross the bus.
            let indices = calls
                .iter()
                .enumerate()
                .filter_map(|(i, call)| {
                    match PortCall::from_advice_code(u32::from(call.advice_code)) {
                        Some(PortCall::Keccak(k)) if KeccakPartition::of(k) == partition => {
                            Some(i as u32)
                        }
                        _ => None,
                    }
                })
                .collect::<Vec<_>>();
            let capacity = shape.capacity();
            if indices.len() as u64 > capacity {
                return Err(INVALID);
            }
            let mut rules = Vec::new();
            let mut dest = Tile {
                rules: &mut rules,
                local: 0,
                ranks: 0..capacity,
                rows: rows as u64,
            };
            for (i, (first, log_records)) in ranges(capacity).enumerate() {
                let span = |segment, start: usize, log_width| -> Result<_, ExecError> {
                    Ok(RecordSpan {
                        rect: *family
                            .rects
                            .get(shape.rect_index(segment, i))
                            .ok_or(INVALID)?,
                        first,
                        log_records,
                        offset: start as u64,
                        log_width,
                    })
                };
                for segment in shape.segments() {
                    match segment {
                        KeccakSegment::Increment | KeccakSegment::S12 => {
                            let field = if segment == KeccakSegment::S12 {
                                Field::Checkpoint
                            } else {
                                Field::Increment
                            };
                            for piece in shape.word_segments(segment) {
                                let rect = span(piece.segment, 0, 6 + piece.lane_bits as u32)?;
                                if let Some(rule) =
                                    dest.intersect(&rect, field, piece.first_lane as u32)?
                                {
                                    dest.rules.push(rule);
                                }
                            }
                        }
                        KeccakSegment::Flags => {
                            let segment = shape.first_segment(segment).ok_or(INVALID)?;
                            dest.word(&span(segment, 0, 1)?, Field::Flags, 0)?;
                        }
                        KeccakSegment::Cycle | KeccakSegment::Base(_) => {
                            let pointer = shape.pointer_segments(segment).ok_or(INVALID)?;
                            let widths = shape.pointer_widths(segment).ok_or(INVALID)?;
                            let field = match segment {
                                KeccakSegment::Cycle => Field::Cycle,
                                KeccakSegment::Base(i) => {
                                    *[Field::Base, Field::Second, Field::Third]
                                        .get(i)
                                        .ok_or(INVALID)?
                                }
                                _ => return Err(INVALID),
                            };
                            for block in &pointer.blocks {
                                let rect = span(
                                    block.segment,
                                    block.columns.start,
                                    block.columns.len().ilog2(),
                                )?;
                                let mut shift = 0;
                                for (&width, columns) in widths.iter().zip(&pointer.chunks) {
                                    let end = shift + width as usize;
                                    dest.digit(&rect, field, shift..end, columns.clone(), 1)?;
                                    shift = end;
                                }
                            }
                        }
                    }
                }
            }
            let map = 8 + size_of_val(rules.as_slice());
            let bytes = map + size_of_val(indices.as_slice());
            let base = if bytes <= self.post.min(self.decoded).min(self.mul) {
                0
            } else {
                self.end
            };
            if base + bytes > self.scratch.len() * 8 {
                return Err(INVALID);
            }
            ctx.zero_bytes_at(&self.scratch, base, 8)?;
            ctx.write_host_bytes_at(&self.scratch, base + 8, pod_bytes(&rules))?;
            ctx.write_host_bytes_at(&self.scratch, base + map, pod_bytes(&indices))?;
            let ptr = self.scratch.device_mut();
            let args = Keccak {
                ports: ptr.wrapping_byte_add(self.ports),
                tape: ptr.wrapping_byte_add(self.decoded),
                post: ptr.wrapping_byte_add(self.post),
                indices: ptr.wrapping_byte_add(base + map),
                rules: ptr.wrapping_byte_add(base + 8),
                rows: ctx.device().arena.wrapping_byte_add(offset as usize),
                fault: ptr.wrapping_byte_add(base),
                tape_words: self.tape_words,
                post_words: self.post_words,
                lowest: self.lowest,
                port_count: self.count,
                live: narrow(indices.len() as u64)?,
                capacity: narrow(capacity)?,
                rule_count: narrow(rules.len() as u64)?,
                height: narrow(rows as u64)?,
                sponge: u32::from(partition == KeccakPartition::Sponge),
                codes: partition
                    .flavours()
                    .map(|k| PortCall::Keccak(k).advice_code()),
            };
            ctx.launch_leases(
                "bjg_exec_keccak",
                std::iter::once(&self.scratch.lease),
                |stream| {
                    // SAFETY: the lease covers the checked input ranges and rule table.
                    // Each partition writes only its admitted rectangles in the claim.
                    unsafe { bjg_exec_keccak((&raw const args).cast(), stream) }
                },
            )?;
            self.check_placement(args.fault)?;
        }
        Ok(())
    }
}
