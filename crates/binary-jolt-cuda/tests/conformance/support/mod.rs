use binary_jolt_transcript::schedule::{
    run_host, BatchClaim, EndState, Error as ScheduleError, Failure, Op, OpSink, ProducerInputs,
    RoundMessage, Schedule, ValueRange, Values,
};
use binary_jolt_transcript::LaneKeccak;
use jolt_transcript::ProverState;

pub fn draw(start: u32, len: u32) -> Op {
    Op::Squeeze {
        into: ValueRange { start, len },
    }
}

pub fn schedule(
    (fields, digests, nonces): (u32, u32, u32),
    claim: Option<BatchClaim>,
    ops: impl IntoIterator<Item = Op>,
) -> Result<Schedule, ScheduleError> {
    let mut builder = Schedule::builder(fields, digests, nonces);
    for op in ops {
        builder.push(op)?;
    }
    builder.build(claim)
}

pub struct Messages;

impl OpSink for Messages {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        Err(Failure::Sink)
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "the empty schedule must accept the test transcript"
)]
pub fn snapshot(transcript: &mut ProverState<LaneKeccak>) -> EndState {
    let schedule = schedule((0, 0, 0), None, []).unwrap();
    run_host(
        &schedule,
        transcript,
        &mut Values::new([], vec![]),
        &mut Messages,
    )
    .unwrap()
    .end_state
}
