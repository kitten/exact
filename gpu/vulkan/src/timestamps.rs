//! Submission-owned Vulkan timestamp query pools (LLP 1232.001 D4).
use crate::{ffi, *};
use ash::vk;

pub(super) const MAX_TIMESTAMP_PASSES: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanSubmission {
    pub id: SubmissionId,
    pub gpu_elapsed_ns: u64,
}

impl<M: Mode> GraphicsQueue<M> {
    /// Bracket future GPU work including transfer-only submissions.
    /// On supported queues without TIMESTAMP_QUERIES this records just the
    /// start and final join, leaving pass replies and encoding unchanged.
    pub fn measure_gpu_elapsed(&mut self, enabled: bool) {
        if enabled && self.cx.profile.timestamp_queries {
            self.timestamps.get_or_insert_with(Timestamps::default);
        }
        if let Some(ts) = &mut self.timestamps {
            ts.measure_elapsed = enabled;
            ts.recent.clear();
        }
    }

    /// Clip each future pass to the preceding recorded pass end in this submission.
    /// This uses recording order, including across forks. It does not identify queue idle time.
    pub fn exclude_pass_overlap(&mut self, enabled: bool) {
        if let Some(ts) = &mut self.timestamps {
            ts.exclude_overlap = enabled;
        }
    }

    /// Completed intervals for the last three measured command buffers in this generation.
    pub fn submission_metrics(&self, id: SubmissionId) -> Option<VulkanSubmission> {
        self.timestamps
            .as_ref()?
            .recent
            .iter()
            .rev()
            .find(|m| m.id == id)
            .copied()
    }
}

pub(super) struct Submission {
    pool: ffi::timestamps::QueryPool,
    passes: Vec<u32>,
    overflow: Vec<u32>,
    capacity: usize,
    whole: bool,
    exclude_overlap: bool,
}

impl Submission {
    pub(super) fn end_submission(&self, encoder: &ffi::Encoder) {
        if self.whole {
            encoder.write_timestamp(vk::PipelineStageFlags::BOTTOM_OF_PIPE, &self.pool, 1);
        }
    }

    pub(super) fn begin_pass(&mut self, encoder: &ffi::Encoder, pass: u32) -> Option<u32> {
        let slot = self.passes.len();
        if slot >= MAX_TIMESTAMP_PASSES || slot >= self.capacity {
            self.overflow.push(pass);
            return None;
        }
        let slot = slot + usize::from(self.whole);
        self.passes.push(pass);
        encoder.write_timestamp(
            vk::PipelineStageFlags::TOP_OF_PIPE,
            &self.pool,
            (slot as u32) * 2,
        );
        Some(slot as u32)
    }

    pub(super) fn end_pass(&self, encoder: &ffi::Encoder, slot: Option<u32>) {
        if let Some(slot) = slot {
            encoder.write_timestamp(
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                &self.pool,
                slot * 2 + 1,
            );
        }
    }
}

#[derive(Default)]
pub(super) struct Timestamps {
    free: Vec<ffi::timestamps::QueryPool>,
    pub(super) measure_elapsed: bool,
    exclude_overlap: bool,
    recent: VecDeque<VulkanSubmission>,
}

fn query_count(passes: usize, whole: bool) -> u32 {
    let slots = if passes == 0 {
        0
    } else {
        (passes * 2).next_power_of_two().max(64)
    };
    (slots + 2 * usize::from(whole)) as u32
}

impl Timestamps {
    pub(super) fn begin(
        &mut self,
        cx: &Rc<ffi::Context>,
        encoder: &ffi::Encoder,
        expected_passes: usize,
    ) -> Result<Submission, ffi::Error> {
        let cap_passes = expected_passes.min(MAX_TIMESTAMP_PASSES);
        let extra = usize::from(self.measure_elapsed);
        let needed = query_count(cap_passes, self.measure_elapsed);
        let pool = match self.free.iter().position(|p| p.capacity() >= needed) {
            Some(index) => self.free.swap_remove(index),
            None => cx.query_pool(needed)?,
        };
        let capacity = (pool.capacity() as usize) / 2 - extra;
        encoder.reset_query_pool(&pool, pool.capacity());
        if self.measure_elapsed {
            encoder.write_timestamp(vk::PipelineStageFlags::TOP_OF_PIPE, &pool, 0);
        }
        Ok(Submission {
            whole: self.measure_elapsed,
            exclude_overlap: self.exclude_overlap,
            pool,
            passes: Vec::with_capacity(cap_passes),
            overflow: Vec::new(),
            capacity,
        })
    }

    pub(super) fn finish(
        &mut self,
        cx: &ffi::Context,
        id: SubmissionId,
        sub: Submission,
    ) -> Vec<ReplyBody> {
        let valid_bits = cx.profile.timestamp_valid_bits;
        let period = cx.properties.limits.timestamp_period;
        let offset = 2 * usize::from(sub.whole);
        let query_count = (offset + sub.passes.len() * 2) as u32;
        let values = cx.read_timestamps(&sub.pool, query_count).ok();
        if sub.whole && self.measure_elapsed {
            if self.recent.len() == 3 {
                self.recent.pop_front();
            }
            if let Some(gpu_elapsed_ns) = values
                .as_ref()
                .and_then(|v| convert_ticks(v[0], v[1], valid_bits, period))
            {
                self.recent
                    .push_back(VulkanSubmission { id, gpu_elapsed_ns });
            }
        }
        let mut out = Vec::with_capacity(sub.passes.len() + sub.overflow.len());
        for (slot, pass) in sub.passes.into_iter().enumerate() {
            let index = offset + slot * 2;
            let nanos = values.as_ref().and_then(|v| {
                let previous = (sub.exclude_overlap && slot > 0).then(|| v[index - 1]);
                pass_nanos(v[index], v[index + 1], previous, valid_bits, period)
            });
            out.push(ReplyBody::PassTime { pass, nanos });
        }
        for pass in sub.overflow {
            out.push(ReplyBody::PassTime { pass, nanos: None });
        }
        if self.free.len() < 3 {
            self.free.push(sub.pool);
        }
        out
    }

    pub(super) fn clear(&mut self) {
        self.free.clear();
        self.recent.clear();
    }
}

/// Masks a Vulkan timestamp pair by `valid_bits` (handling wrap modulo `2^valid_bits`)
/// and multiplies by `limits.timestamp_period` (nanoseconds per tick).
pub(super) fn convert_ticks(start: u64, end: u64, valid_bits: u32, period_ns: f32) -> Option<u64> {
    pass_nanos(start, end, None, valid_bits, period_ns)
}

fn pass_nanos(
    start: u64,
    end: u64,
    previous_end: Option<u64>,
    valid_bits: u32,
    period_ns: f32,
) -> Option<u64> {
    if valid_bits == 0 || valid_bits > 64 || !period_ns.is_finite() || period_ns <= 0.0 {
        return None;
    }
    let mask = if valid_bits == 64 {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    };
    // BOTTOM_OF_PIPE ends are ordered. Compare distances from this end
    // so a wrapped counter still selects the later start, before rounding.
    let since = |tick| end.wrapping_sub(tick) & mask;
    let delta = since(start).min(since(previous_end.unwrap_or(start)));
    if period_ns == 1.0 {
        return Some(delta);
    }
    let nanos = (delta as f64) * f64::from(period_ns);
    if !nanos.is_finite() || nanos < 0.0 {
        return None;
    }
    let rounded = nanos.round();
    (rounded < 18_446_744_073_709_551_616.0).then_some(rounded as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_timing_uses_just_one_pair_without_pass_queries() {
        assert_eq!(query_count(0, true), 2);
        assert_eq!(query_count(1, false), 64);
        assert_eq!(query_count(42, true), 130);
        assert_eq!(query_count(MAX_TIMESTAMP_PASSES, true), 4098);
    }

    #[test]
    fn pass_overlap_is_local_to_a_submission_and_handles_wrap() {
        let span = |previous| pass_nanos(250, 10, previous, 8, 1.5);
        assert_eq!(span(None), Some(24));
        assert_eq!(span(Some(240)), Some(24));
        assert_eq!(span(Some(254)), Some(18));
        assert_eq!(span(Some(0x104)), Some(9));
        assert_eq!(span(Some(10)), Some(0));
        assert_eq!(pass_nanos(5, 8, Some(7), 64, 0.5), Some(1));
    }

    #[test]
    fn vulkan_timestamp_conversion_handles_valid_bits_wrap_and_period() {
        // 32-bit counter wrap across 2^32 boundary.
        assert_eq!(convert_ticks(0xffff_fff0, 0x0000_0010, 32, 1.0), Some(0x20));
        // 36-bit counter scaled by period.
        assert_eq!(convert_ticks(100, 200, 36, 41.666_668), Some(4_167));
        // Invalid valid_bits or period fails closed to None.
        assert_eq!(convert_ticks(10, 20, 0, 1.0), None);
        assert_eq!(convert_ticks(10, 20, 65, 1.0), None);
        assert_eq!(convert_ticks(10, 20, 64, 0.0), None);
        assert_eq!(convert_ticks(10, 20, 64, f32::NAN), None);
    }
}
