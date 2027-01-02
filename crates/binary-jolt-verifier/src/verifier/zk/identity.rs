//! The independent identities `J` of an instance and their root spacing
//! (`specs/zk-formats.md`, "Root spacing and private leaves").

use super::instance::{push_raw, push_words};
use crate::transcript::{Digest256, PayloadBuffer, PayloadError};
use binary_jolt_transcript::LANE_RATE_BYTES;

/// The bytes of the session ID that open an instance's absorb phase.
const SESSION_ID: usize = 32;

/// A completed independent identity `J = commitment_nonce || W(component_set) || root || answers`.
#[derive(Clone, Copy, Debug)]
pub struct Identity<'a> {
    pub nonce: &'a [u8; 16],
    pub set: u8,
    pub root: &'a [u8; 32],
    pub answers: &'a [u8],
}

impl Identity<'_> {
    /// Pushes `J`, its root through `roots` in an instance and raw in a hash preimage.
    pub fn push(
        &self,
        out: &mut PayloadBuffer,
        roots: Option<&mut Roots>,
    ) -> Result<(), PayloadError> {
        push_raw(out, self.nonce)?;
        push_words(out, &[self.set.into()])?;
        match roots {
            Some(roots) => roots.push(out, self.root)?,
            None => out.push(&Digest256(*self.root)),
        }
        push_raw(out, self.answers)
    }
}

/// The root ends of an instance's absorb phase, which the session ID opens, most recent last.
#[derive(Debug, Default)]
pub struct Roots([Option<usize>; 3]);

impl Roots {
    /// Pushes `root` after `max(0, h + 128 − e)` zero bytes, where `e` is the root's last offset
    /// without fill and `h` the end of the third most recent root. Every instance field is
    /// word-aligned, so the fill is whole words.
    pub fn push(&mut self, out: &mut PayloadBuffer, root: &[u8; 32]) -> Result<(), PayloadError> {
        let end = SESSION_ID + out.as_bytes().len() + 31;
        let [h, second, last] = self.0;
        let fill = h.map_or(0, |h| (h + LANE_RATE_BYTES).saturating_sub(end));
        push_words(out, &vec![0; fill / 8])?;
        out.push(&Digest256(*root));
        self.0 = [second, last, Some(end + fill)];
        Ok(())
    }
}
