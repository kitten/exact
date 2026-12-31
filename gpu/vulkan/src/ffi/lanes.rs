//! One submission owns all command pools and timeline values until the
//! graphics completion serial retires. No side queue waits for a future
//! submit: even a partially submitted frame can be drained on recovery.
use super::*;
use crate::overlap::Fork;

impl Context {
    pub(crate) fn compute_family(&self) -> Option<u32> {
        self.compute.map(|(_, families)| families[1])
    }

    pub(super) fn share_buffer<'a>(
        &'a self,
        info: vk::BufferCreateInfo<'a>,
    ) -> vk::BufferCreateInfo<'a> {
        match &self.compute {
            Some((_, families)) => info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families),
            None => info,
        }
    }

    pub(super) fn share_image<'a>(
        &'a self,
        info: vk::ImageCreateInfo<'a>,
    ) -> vk::ImageCreateInfo<'a> {
        match &self.compute {
            Some((_, families)) => info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families),
            None => info,
        }
    }
}

struct Segment {
    fork: Fork,
    dispatch: Encoder,
    independent: Encoder,
    joined: Encoder,
}

pub(crate) struct Lanes {
    segments: Vec<Segment>,
    pools: [Owned<vk::CommandPool>; 2],
    timeline: Owned<vk::Semaphore>,
    base: u64,
    queue: vk::Queue,
}

impl Lanes {
    pub(crate) fn record(
        cx: &Rc<Context>,
        forks: Vec<Fork>,
        retired: Option<Self>,
    ) -> Result<Option<Self>> {
        if forks.is_empty() {
            return Ok(None);
        }
        let (queue, families) = cx.compute.expect("planned compute family");
        // SAFETY: Each pair of pools belongs to one flight on this device.
        // The final graphics signal covers every compute join. Only after
        // observing it can the queue return these buffers for a pool reset.
        unsafe {
            let begin = |cmd| {
                cx.raw.begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
            };
            if let Some(mut lanes) = retired
                && lanes.segments.len() == forks.len()
                && let Some(base) = crate::queue_policy::next_base(lanes.base, lanes.count())
            {
                for pool in &lanes.pools {
                    cx.raw
                        .reset_command_pool(pool.raw, vk::CommandPoolResetFlags::empty())?;
                }
                for (segment, fork) in lanes.segments.iter_mut().zip(forks) {
                    segment.fork = fork;
                    begin(segment.dispatch.cmd)?;
                    begin(segment.independent.cmd)?;
                    begin(segment.joined.cmd)?;
                }
                lanes.base = base;
                return Ok(Some(lanes));
            }
            let pool = |family| {
                let info = vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT);
                cx.raw
                    .create_command_pool(&info, None)
                    .map(|p| Owned::new(p, cx))
            };
            let pools = [pool(families[0])?, pool(families[1])?];
            let mut ty =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let timeline = Owned::new(
                cx.raw.create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut ty),
                    None,
                )?,
                cx,
            );
            let commands = |pool, n| {
                let info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(n);
                cx.raw.allocate_command_buffers(&info)
            };
            let graphics = commands(pools[0].raw, 2 * forks.len() as u32)?;
            let side = commands(pools[1].raw, forks.len() as u32)?;
            let encoder = |cmd| -> Result<Encoder> {
                begin(cmd)?;
                Ok(Encoder {
                    cmd,
                    cx: cx.clone(),
                })
            };
            let mut segments = Vec::with_capacity(forks.len());
            for (i, fork) in forks.into_iter().enumerate() {
                segments.push(Segment {
                    fork,
                    dispatch: encoder(side[i])?,
                    independent: encoder(graphics[2 * i])?,
                    joined: encoder(graphics[2 * i + 1])?,
                });
            }
            Ok(Some(Self {
                segments,
                pools,
                base: 0,
                timeline,
                queue,
            }))
        }
    }

    pub(crate) fn graphics<'a>(&'a self, i: usize, prefix: &'a Encoder) -> &'a Encoder {
        // The selected pass records barriers on the prefix. Its dispatch
        // runs on the other family after that prefix signals.
        match self.segments.iter().rev().find(|s| s.fork.start < i) {
            None => prefix,
            Some(s) if i < s.fork.join => &s.independent,
            Some(s) => &s.joined,
        }
    }

    pub(crate) fn dispatch(&self, i: usize) -> Option<&Encoder> {
        self.segments
            .iter()
            .find(|s| s.fork.start == i)
            .map(|s| &s.dispatch)
    }

    pub(crate) fn end(&self, cx: &Context) -> Result<()> {
        for s in &self.segments {
            cx.end(&s.dispatch)?;
            cx.end(&s.independent)?;
            cx.end(&s.joined)?;
        }
        Ok(())
    }

    pub(crate) fn count(&self) -> u64 {
        self.segments.len() as u64
    }

    pub(crate) fn submit(
        &self,
        first: &Encoder,
        serial: u64,
        batch: &crate::present::Presentation,
    ) -> std::result::Result<(), SubmitError> {
        let cx = &first.cx;
        let sem = [self.timeline.raw];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let mut prefix = first.cmd;
        for (i, s) in self.segments.iter().enumerate() {
            let prior = [self.base + 2 * i as u64];
            let ready = [prior[0] + 1];
            let done = [prior[0] + 2];
            let mut before =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&ready);
            let mut signal = vk::SubmitInfo::default()
                .command_buffers(std::slice::from_ref(&prefix))
                .signal_semaphores(&sem);
            if i != 0 {
                before = before.wait_semaphore_values(&prior);
                signal = signal.wait_semaphores(&sem).wait_dst_stage_mask(&stages);
            }
            let parallel =
                vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&s.independent.cmd));
            let mut side = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&ready)
                .signal_semaphore_values(&done);
            let compute = vk::SubmitInfo::default()
                .command_buffers(std::slice::from_ref(&s.dispatch.cmd))
                .wait_semaphores(&sem)
                .wait_dst_stage_mask(&stages)
                .signal_semaphores(&sem)
                .push_next(&mut side);
            // Signals alternate queues, with each producer submitted
            // before its consumer. A failed suffix cannot strand a wait.
            cx.submit_unfenced(cx.queue, &[signal.push_next(&mut before), parallel])
                .map_err(if i == 0 {
                    SubmitError::Queue
                } else {
                    SubmitError::Partial
                })?;
            cx.submit_unfenced(self.queue, &[compute])
                .map_err(SubmitError::Partial)?;
            prefix = s.joined.cmd;
        }
        let last = &self.segments.last().unwrap().joined;
        cx.submit(
            last,
            serial,
            batch,
            None,
            Some((self.timeline.raw, self.base + self.count() * 2)),
        )
        .map_err(|err| match err {
            SubmitError::Queue(e) | SubmitError::Before(e) | SubmitError::Partial(e) => {
                SubmitError::Partial(e)
            }
        })
    }
}
