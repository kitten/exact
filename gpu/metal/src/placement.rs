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
        if hints.is_empty() {
            self.submit(id, frame);
            return Ok(PlacementReport::default());
        }
        let plan = PlacementPlan::checked(frame, hints, |i| self.layer_memory.contains_key(&i))?;
        if !self.submit_checked(Some(&plan), id, frame, self.check(frame)) {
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
