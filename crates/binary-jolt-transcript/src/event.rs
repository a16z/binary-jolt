//! Identity of the stage elements a prover sends, and the one transformation
//! each sent element passes through before the transcript binds it.

/// The message of a batch that an event carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Message {
    /// Input claims bound before the batch's first draw.
    Input,
    /// One compressed round.
    Round,
    /// The native running claim and the exit shares of a prefix-exit batch.
    Exit,
    /// Output claims bound after the last round.
    Output,
}

/// How the transcript frames an event's fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Encoding {
    /// Each field is bound with its own field frame.
    Claims,
    /// The scheduled round vector: the constant term, the terms above the
    /// linear one and zeros up to the round's degree, bound as one message.
    ScheduledRound,
}

/// Identifies one event. `member` is the batch index of the event's first
/// claim and zero for rounds and exits. `occurrence` is the round number and
/// zero otherwise. `width` counts the event's fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EventId<'a> {
    /// The batch label.
    pub stage: &'a str,
    /// The message the fields belong to.
    pub message: Message,
    /// The batch index of the first claim.
    pub member: usize,
    /// The round number.
    pub occurrence: usize,
    /// The framing of the fields.
    pub encoding: Encoding,
    /// The number of fields.
    pub width: usize,
}

/// The prover calls exactly one method per event, in transcript order.
///
/// For a send, the caller forms the complete scheduled vector first, calls
/// [`Self::send`] once, and writes and binds the same transformed vector. It
/// keeps the clear values for all later arithmetic. An absorb binds derived
/// clear values and writes nothing. A skip reuses an element already sent and
/// neither writes nor binds anything.
pub trait Sends<F> {
    /// Transforms the fields of one send in place.
    fn send(&mut self, event: &EventId<'_>, fields: &mut [F]);

    /// Notes a bind of derived values that leave nothing on the wire.
    fn absorb(&mut self, _event: &EventId<'_>) {}

    /// Notes an alias of elements already sent.
    fn skip(&mut self, _event: &EventId<'_>) {}
}

/// The clear proof: every send is the identity.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClearSends;

impl<F> Sends<F> for ClearSends {
    #[inline(always)]
    fn send(&mut self, _: &EventId<'_>, _: &mut [F]) {}
}

/// Why an implementation that checks events against an expected list
/// rejects the sequence the prover produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventError<'a> {
    /// The prover produced an event the list lacks, or with another action.
    Missing(EventId<'a>),
    /// The prover produced the same event twice.
    Duplicate(EventId<'a>),
    /// The list holds an event the prover never produced.
    Unused(EventId<'a>),
}
