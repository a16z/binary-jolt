use std::{collections::BTreeMap, fmt::Write};

use binary_jolt_arith::{
    family::capacity::RecordType,
    straddle::{source_kind, Pair},
    AccessKind, KeccakCallExt,
};
use binary_jolt_isa::{BinaryMultiply, KeccakCall, PortCall};
use jolt_riscv::{NormalizedOperands, SourceInstructionKind as Kind};
use tracer::instruction::Instruction;

use super::literal;
use crate::{segment::RecordDomains, transpile::TranspileError};

mod bigint;
mod reachability;

use bigint::write_segment_bigint;
pub(super) use reachability::reachable;

const NO_DOMAIN: u64 = u8::MAX as u64 + 1;

pub(super) struct SegmentCodegen {
    starts: BTreeMap<u64, Option<u8>>,
    straddles: [u8; RecordType::STRADDLE_CLASSES],
}

impl SegmentCodegen {
    pub(super) fn new(domains: &RecordDomains) -> Self {
        Self {
            starts: domains.starts().iter().copied().collect(),
            straddles: domains.straddles(),
        }
    }

    pub(super) fn domain(&self, pc: u64) -> Option<u8> {
        self.starts.get(&pc).copied().flatten()
    }

    // The low half selects the ordinary domain. The high half indexes the
    // crossing table when the effective address spans two words.
    pub(super) fn access_metadata(&self, pc: u64, kind: Kind, rd: u8) -> u64 {
        let access = source_kind(kind, rd).map_or(0, |kind| kind.index() as u64);
        (access << 32) | self.domain(pc).map_or(NO_DOMAIN, u64::from)
    }

    #[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
    pub(super) fn preamble(&self, out: &mut String) {
        writeln!(out, "#define JOLT_SEGMENT\n#define NO_DOMAIN {NO_DOMAIN}").unwrap();
        out.push_str(
            "#ifdef JOLT_X86_SINGLE_TU\n\
             __attribute__((visibility(\"hidden\"))) const uint16_t jolt_x86_straddle_domains[][8] = {\n\
             #define straddle_domains jolt_x86_straddle_domains\n\
             #else\n\
             static const uint16_t straddle_domains[][8] = {\n\
             #endif\n",
        );
        for kind in AccessKind::ALL {
            write!(out, "[{}]={{", kind.index()).unwrap();
            for offset in 0..8 {
                let domain = RecordType::straddle(Pair { kind, offset })
                    .and_then(RecordType::straddle_index)
                    .map_or(NO_DOMAIN, |index| u64::from(self.straddles[index]));
                write!(out, "{domain},").unwrap();
            }
            out.push_str("},\n");
        }
        out.push_str("};\n");
    }

    #[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
    pub(super) fn count(&self, out: &mut String, pc: u64) {
        if let Some(domain) = self.domain(pc) {
            writeln!(out, "++segment->counts[{domain}];").unwrap();
        }
    }

    #[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
    pub(super) fn binary(
        &self,
        out: &mut String,
        binary: BinaryMultiply,
        pc: u64,
        operands: NormalizedOperands,
    ) -> Result<(), TranspileError> {
        let (Some(rd), Some(rs1), Some(rs2)) = (operands.rd, operands.rs1, operands.rs2) else {
            return Err(TranspileError::TraceLog("native segment binary operands"));
        };
        let register = |r| {
            if r == 0 {
                "UINT64_C(0)".to_owned()
            } else {
                format!("s->x[{r}]")
            }
        };
        match binary {
            BinaryMultiply::Clmul | BinaryMultiply::Clmulh | BinaryMultiply::Clmulr => {
                if rd != 0 {
                    let shift = match binary {
                        BinaryMultiply::Clmul => 0,
                        BinaryMultiply::Clmulh => 64,
                        _ => 63,
                    };
                    writeln!(
                        out,
                        "s->x[{rd}]=(uint64_t)(segment_clmul({},{})>>{shift});",
                        register(rs1),
                        register(rs2),
                    )
                    .unwrap();
                }
                self.count(out, pc);
            }
            BinaryMultiply::Fmul128 | BinaryMultiply::Fmacc128 | BinaryMultiply::Fhorner128 => {
                let (a0, a1, b0, b1) = match binary {
                    BinaryMultiply::Fhorner128 => (rd, rd + 1, rs1, rs1 + 1),
                    _ => (rs1, rs1 + 1, rs2, rs2 + 1),
                };
                writeln!(
                    out,
                    "{{u128 product=segment_gf({},{},{},{});",
                    register(a0),
                    register(a1),
                    register(b0),
                    register(b1),
                )
                .unwrap();
                let xor = match binary {
                    BinaryMultiply::Fmacc128 => Some(rd),
                    BinaryMultiply::Fhorner128 => Some(rs2),
                    _ => None,
                };
                if let Some(r) = xor {
                    writeln!(
                        out,
                        "product^=(u128){}|((u128){}<<64);",
                        register(r),
                        register(r + 1),
                    )
                    .unwrap();
                }
                writeln!(
                    out,
                    "s->x[{rd}]=(uint64_t)product;s->x[{}]=(uint64_t)(product>>64);}}",
                    rd + 1
                )
                .unwrap();
                self.count(out, pc);
            }
        }
        Ok(())
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn write_segment_ports<'a>(
    out: &mut String,
    instructions: impl Iterator<Item = &'a Instruction>,
) {
    let calls: BTreeMap<_, _> = instructions
        .filter_map(|instruction| {
            PortCall::from_key(instruction.source_instruction().row().inline?)
        })
        .map(|call| (call.advice_code(), call))
        .collect();
    if calls
        .values()
        .any(|call| matches!(call, PortCall::Bigint(_)))
    {
        write_segment_bigint(out);
    }
    out.push_str(include_str!("segment/port.c"));
    out.push_str(
        "int jolt_segment_port(BaseMemory *mem,uint64_t pc,uint64_t row,const uint64_t *bases,unsigned call){\n\
         BaseLog *base=mem->log;SegmentLog *log=base->segment;uint64_t *post=log->post;\n\
         uint64_t io_buf[25];size_t io_used=0;(void)io_used;(void)io_buf;(void)post;\n\
         switch(call){\n",
    );
    for (&code, &call) in &calls {
        let ports: Vec<_> = call.ports().collect();
        let writer = ports.iter().position(|port| port.access.writes());
        let Some(writer) = writer else {
            continue;
        };
        writeln!(out, "case {code}: {{").unwrap();
        for (index, port) in ports.iter().enumerate() {
            let base_reg = port.base_register - PortCall::ROW_OPERANDS.0;
            let offset = port.ram_first_word * 8;
            writeln!(
                out,
                "if(bases[{base_reg}]>UINT64_MAX-{offset})goto slow;\n\
                 const uint64_t a{index}=bases[{base_reg}]+{offset};"
            )
            .unwrap();
            if port.access.writes() {
                writeln!(
                    out,
                    "const uint64_t *p{index}=segment_port_write_words(base,a{index},{});",
                    port.words
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "const uint64_t *p{index}=segment_port_read_words(base,a{index},{},io_buf,&io_used);",
                    port.words
                )
                .unwrap();
            }
            writeln!(out, "if(!p{index})goto slow;").unwrap();
        }
        match call {
            PortCall::Keccak(KeccakCall::KeccakF | KeccakCall::KeccakFXor) => {
                writeln!(
                    out,
                    "__builtin_memcpy(post,p0,{} * sizeof(*post));",
                    ports[0].words
                )
                .unwrap();
                if let Some(message) = ports.get(1) {
                    writeln!(
                        out,
                        "for(unsigned i=0;i<{};++i)post[i]^=p1[i];",
                        message.words
                    )
                    .unwrap();
                }
                out.push_str("base->segment->permute(post);\n");
            }
            PortCall::Keccak(flavour @ (KeccakCall::Sha3_256_64 | KeccakCall::Keccak256_64)) => {
                // Only the four digest words fit in the post record.
                writeln!(
                    out,
                    "uint64_t state[25]={{0}};\n\
                     __builtin_memcpy(state,p0,{} * sizeof(*state));\n\
                     __builtin_memcpy(state+{},p1,{} * sizeof(*state));\n\
                     state[8]={};state[16]={};\n\
                     base->segment->permute(state);\n\
                     __builtin_memcpy(post,state,{} * sizeof(*post));",
                    ports[0].words,
                    ports[1].record_first_word,
                    ports[1].words,
                    literal(flavour.initialization_constant(8)),
                    literal(flavour.initialization_constant(16)),
                    ports[writer].words,
                )
                .unwrap();
            }
            PortCall::Bigint(flavour) if flavour.is_inverse() => writeln!(
                out,
                "if(!jolt_segment_invmod(post,p0,{}))goto slow;",
                flavour.prime_slot()
            )
            .unwrap(),
            PortCall::Bigint(flavour) => writeln!(
                out,
                "jolt_segment_mulmod(post,p0,p1,{});",
                flavour.prime_slot()
            )
            .unwrap(),
        }
        // A later reader may alias the writer. Record every preword before writeback.
        let mut offset = 0;
        for (index, port) in ports.iter().enumerate() {
            let result = if index == writer { "post" } else { "NULL" };
            writeln!(
                out,
                "segment_record_input(base,(PortInput){{a{index},p{index},{}}},log->tape+{offset},{result});",
                port.words
            )
            .unwrap();
            offset += port.words;
        }
        let count = ports[writer].words;
        writeln!(
            out,
            "__builtin_memcpy(base->common.ram+((a{writer}-BASE_RAM_START)>>3),post,{count}*sizeof(*post));\n\
             segment_finish_port(log,row,{offset},{count});return 0;\n}}"
        )
        .unwrap();
    }
    out.push_str(
        "default:goto slow;\n}\nslow:return jolt_segment_port_slow(mem,pc,row,bases);\n}\n",
    );
}
