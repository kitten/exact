//! Explicit aliases end at resource lifetime boundaries. The async planner
//! stops at each destroy, so no work on a previous occupant crosses a handoff.
use super::*;

impl MetalDevice {
    /// Submit one frame with optional scratch storage reuse. A rejected plan
    /// returns synchronously, without submission. Poll for the normal device
    /// replies, including staging failures. Counts apply only on commit.
    pub fn submit_with_placement(
        &mut self,
        id: SubmissionId,
        frame: &Frame,
        hints: &[PlacementHint],
    ) -> Result<PlacementReport, Refusal> {
        self.submit_with_indirect_passes(id, frame, hints, &[])
    }

    /// Submit with optional runs of buffer compute and indirect depth passes.
    /// The caller supplies a current-frame condition covering *all* effects in
    /// each range, including compute writes and every draw. For example, guard
    /// a bank of retries with the overflow word written by its first pass.
    /// Leave clears and the first draw outside the range. Supply up to 31
    /// ordered, disjoint ranges before any present. Each must end in a
    /// depth-only render pass that loads and stores its attachment.
    ///
    /// This waits on the submitting thread once per range. All commands are
    /// validated and encoded before any are committed. A zero condition omits
    /// the entire range from the GPU queue. As with [Self::submit_with_placement],
    /// poll for frame validation, encoding and completion replies.
    pub fn submit_with_indirect_passes(
        &mut self,
        id: SubmissionId,
        frame: &Frame,
        hints: &[PlacementHint],
        conditions: &[IndirectPasses],
    ) -> Result<PlacementReport, Refusal> {
        if hints.is_empty() && conditions.is_empty() {
            self.submit(id, frame);
            return Ok(PlacementReport::default());
        }
        let plan = (!hints.is_empty())
            .then(|| PlacementPlan::checked(frame, hints, |i| self.layer_memory.contains_key(&i)))
            .transpose()?;
        IndirectPasses::validate_all(frame, conditions)?;
        let mut checked = self.check(frame);
        if let Ok((_, _, _, scan)) = &mut checked {
            scan.conditions.extend_from_slice(conditions);
        }
        if !self.submit_checked(plan.as_ref(), id, frame, checked) {
            return Ok(PlacementReport::default());
        }
        // Identical descriptors reuse the same tracked native object even
        // when the root itself was allocated outside a placement heap.
        Ok(PlacementReport {
            reused: hints.len(),
            fallback: 0,
        })
    }
}
