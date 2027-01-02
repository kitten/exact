//! Offline measurements cover every command buffer committed for a submission.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalSubmission {
    pub id: SubmissionId,
    /// Earliest GPU start to latest GPU end across both queues, including gaps.
    pub gpu_elapsed_ns: u64,
    /// Portion of this span already covered by earlier measured submissions.
    /// Subtract once when aggregating pipelined GPU time. The raw span stays intact.
    pub previous_overlap_ns: u64,
    /// Primary command buffer only, for comparison with single-buffer captures.
    pub primary_elapsed_ns: u64,
    pub command_buffers: u32,
    pub auxiliary_passes: u32,
    pub indexed_indirect_draws: u32,
    pub clamp_dispatches: u32,
}

fn bounds(spans: impl Iterator<Item = (f64, f64)>) -> Option<(f64, f64)> {
    let mut first = f64::INFINITY;
    let mut last = 0.0_f64;
    for (start, end) in spans {
        if !start.is_finite() || !end.is_finite() || start <= 0.0 || end < start {
            return None;
        }
        first = first.min(start);
        last = last.max(end);
    }
    (last > first).then_some((first, last))
}

fn elapsed(spans: impl Iterator<Item = (f64, f64)>) -> Option<u64> {
    bounds(spans).map(|(first, last)| nanos(last - first))
}

fn nanos(seconds: f64) -> u64 {
    (seconds * 1e9).round() as u64
}

fn overlap(first: f64, last: f64, previous: Option<f64>) -> u64 {
    previous.map_or(0, |end| nanos(end.clamp(first, last) - first))
}

impl InFlight {
    fn buffers(&self) -> impl Iterator<Item = &Obj<dyn MTLCommandBuffer>> {
        self.transfers
            .prefixes
            .iter()
            .chain(&self.transfers.auxiliary)
            .chain([&self.cmd])
    }

    pub(super) fn failed(&self) -> Option<&Obj<dyn MTLCommandBuffer>> {
        self.buffers()
            .find(|cmd| cmd.status() == MTLCommandBufferStatus::Error)
    }

    pub(super) fn wait_for_timestamps(&self) {
        for cmd in self.buffers() {
            cmd.waitUntilCompleted();
        }
    }

    pub(super) fn complete(&self) -> bool {
        self.buffers()
            .all(|cmd| cmd.status() == MTLCommandBufferStatus::Completed)
    }

    fn measurement(&self, previous: &mut Option<f64>) -> Option<MetalSubmission> {
        let (first, last) = bounds(
            self.buffers()
                .map(|cmd| (cmd.GPUStartTime(), cmd.GPUEndTime())),
        )?;
        let metrics = MetalSubmission {
            id: self.submission,
            gpu_elapsed_ns: nanos(last - first),
            previous_overlap_ns: overlap(first, last, *previous),
            primary_elapsed_ns: elapsed(std::iter::once((
                self.cmd.GPUStartTime(),
                self.cmd.GPUEndTime(),
            )))?,
            command_buffers: self.buffers().count() as u32,
            auxiliary_passes: self.transfers.auxiliary_passes,
            indexed_indirect_draws: self.transfers.indexed_indirect_draws,
            clamp_dispatches: self.transfers.clamp_dispatches,
        };
        *previous = Some(previous.map_or(last, |end| end.max(last)));
        Some(metrics)
    }
}

impl MetalDevice {
    /// Offline captures wait for final command buffer timestamps on retirement.
    pub fn measure_gpu_elapsed(&mut self, enabled: bool) {
        self.measure_elapsed = enabled;
        self.measurements.clear();
        self.measured_end = None;
    }

    /// The three most recently retired GPU submissions cover the in-flight limit.
    pub fn submission_metrics(&self, id: SubmissionId) -> Option<MetalSubmission> {
        self.measurements.iter().rev().find(|m| m.id == id).copied()
    }

    pub(super) fn record(&mut self, flight: &InFlight) {
        if let Some(metrics) = flight.measurement(&mut self.measured_end) {
            if let Some(report) = self.completion {
                report(metrics.id, metrics.gpu_elapsed_ns);
            }
            if self.measure_elapsed {
                if self.measurements.len() == 3 {
                    self.measurements.pop_front();
                }
                self.measurements.push_back(metrics);
            }
        }
    }
}

#[test]
fn elapsed_includes_queue_gaps_without_double_counting_overlap() {
    assert_eq!(
        elapsed([(2., 4.), (1., 3.)].into_iter()),
        Some(3_000_000_000)
    );
    assert_eq!(
        elapsed([(1., 2.), (3., 4.)].into_iter()),
        Some(3_000_000_000)
    );
    for invalid in [(0., 1.), (2., 1.), (f64::NAN, 3.), (2., f64::INFINITY)] {
        assert_eq!(elapsed([(1., 2.), invalid].into_iter()), None);
    }
}

#[test]
fn overlap_excludes_idle_gaps_and_never_exceeds_the_current_span() {
    assert_eq!(overlap(2., 4., None), 0);
    assert_eq!(overlap(2., 4., Some(1.)), 0);
    assert_eq!(overlap(2., 4., Some(3.)), 1_000_000_000);
    assert_eq!(overlap(2., 4., Some(5.)), 2_000_000_000);
}
