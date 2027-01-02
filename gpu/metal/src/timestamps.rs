//! Submission-owned per-pass Metal timestamp counter sample buffers (LLP 1232.001 D4).
use super::*;

pub(super) const MAX_TIMESTAMP_PASSES: usize = 2048;

pub(super) struct Submission {
    buffer: Obj<dyn MTLCounterSampleBuffer>,
    passes: Vec<(u32, usize, bool)>,
    followers: Vec<u32>,
    overflow: Vec<u32>,
}

impl Submission {
    pub(super) fn len(&self) -> usize {
        self.passes.len()
    }

    pub(super) fn skip(&mut self, slots: std::ops::Range<usize>) {
        for (_, _, skipped) in &mut self.passes[slots] {
            *skipped = true;
        }
    }

    pub(super) fn attach_pass(
        &mut self,
        pass: u32,
    ) -> Option<(&ProtocolObject<dyn MTLCounterSampleBuffer>, usize, usize)> {
        self.attach_group(pass, &[])
    }

    pub(super) fn attach_group(
        &mut self,
        pass: u32,
        followers: &[u32],
    ) -> Option<(&ProtocolObject<dyn MTLCounterSampleBuffer>, usize, usize)> {
        let slot = self.passes.len();
        if slot >= MAX_TIMESTAMP_PASSES || (slot + 1) * 2 > self.buffer.sampleCount() {
            self.overflow.push(pass);
            self.overflow.extend_from_slice(followers);
            return None;
        }
        self.passes.push((pass, followers.len(), false));
        self.followers.extend_from_slice(followers);
        Some((&*self.buffer, slot * 2, slot * 2 + 1))
    }
}

pub(super) struct Timestamps {
    set: Obj<dyn MTLCounterSet>,
    base: (u64, u64),
    free: Vec<Submission>,
}

impl Timestamps {
    pub(super) fn new(raw: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        let set =
            ffi::timestamp_counter_set(raw).ok_or("Metal timestamp counter set unavailable")?;
        let base = ffi::sample_timestamps(raw);
        Ok(Self {
            set,
            base,
            free: Vec::new(),
        })
    }

    pub(super) fn begin(
        &mut self,
        raw: &ProtocolObject<dyn MTLDevice>,
        expected_passes: usize,
    ) -> Result<Submission, String> {
        let cap_passes = expected_passes.clamp(1, MAX_TIMESTAMP_PASSES);
        let needed = (cap_passes * 2)
            .next_power_of_two()
            .clamp(64, MAX_TIMESTAMP_PASSES * 2);
        if let Some(index) = self
            .free
            .iter()
            .position(|sub| sub.buffer.sampleCount() >= needed)
        {
            return Ok(self.free.swap_remove(index));
        }
        let buffer = ffi::counter_sample_buffer(raw, &self.set, needed)?;
        // Replace one undersized idle slot so the larger one stays in the ring.
        self.free.pop();
        Ok(Submission {
            buffer,
            passes: Vec::with_capacity(needed / 2),
            followers: Vec::new(),
            overflow: Vec::new(),
        })
    }

    pub(super) fn finish_into(
        &mut self,
        raw: &ProtocolObject<dyn MTLDevice>,
        mut sub: Submission,
        mut emit: impl FnMut(u32, Option<u64>),
    ) {
        let now = ffi::sample_timestamps(raw);
        ffi::with_resolved_timestamps(&sub.buffer, sub.passes.len() * 2, |bytes| {
            let mut followers = sub.followers.as_slice();
            for (slot, &(pass, count, skipped)) in sub.passes.iter().enumerate() {
                let nanos = if skipped {
                    Some(0)
                } else {
                    bytes.and_then(|raw| {
                        let at = slot * 16;
                        let start =
                            u64::from_ne_bytes(raw[at..at + 8].try_into().expect("8 bytes"));
                        let end =
                            u64::from_ne_bytes(raw[at + 8..at + 16].try_into().expect("8 bytes"));
                        convert_ticks(start, end, self.base, now)
                    })
                };
                let (group, rest) = followers.split_at(count);
                emit_interval(pass, group, nanos, &mut emit);
                followers = rest;
            }
        });
        for pass in std::mem::take(&mut sub.overflow) {
            emit(pass, None);
        }
        sub.passes.clear();
        sub.followers.clear();
        self.free.push(sub);
    }

    pub(super) fn clear(&mut self) {
        self.free.clear();
    }
}

// A concurrent encoder measures one interval. Charge it to the first
// tag and retire every other tag with zero additional time.
fn emit_interval(
    pass: u32,
    followers: &[u32],
    nanos: Option<u64>,
    emit: &mut impl FnMut(u32, Option<u64>),
) {
    emit(pass, nanos);
    for &tag in followers {
        emit(tag, nanos.map(|_| 0));
    }
}

/// Converts a resolved Metal timestamp sample pair into nanoseconds using the
/// device's `sampleTimestamps` CPU/GPU calibration slope. Returns `None` on
/// `MTLCounterErrorValue` or degenerate calibration; never falls back to whole-CB time.
pub(super) fn convert_ticks(
    start: u64,
    end: u64,
    (cpu0, gpu0): (u64, u64),
    (cpu1, gpu1): (u64, u64),
) -> Option<u64> {
    if start == MTLCounterErrorValue || end == MTLCounterErrorValue {
        return None;
    }
    let d_cpu = cpu1.checked_sub(cpu0).filter(|&d| d > 0)?;
    let d_gpu = gpu1.checked_sub(gpu0).filter(|&d| d > 0)?;
    let scale = (d_cpu as f64) / (d_gpu as f64);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let delta = end.saturating_sub(start);
    let nanos = ((delta as f64) * scale).round();
    (nanos.is_finite() && (0.0..18_446_744_073_709_551_616.0).contains(&nanos))
        .then_some(nanos as u64)
}

#[cfg(all(test, any(target_os = "macos", target_env = "sim")))]
#[path = "timestamps_tests.rs"]
mod tests;
