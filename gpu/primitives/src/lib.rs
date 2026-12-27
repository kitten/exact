//! Persistent compute plans for word-addressed storage buffers.
//! Create a plan once, record setup once per device generation, then dispatch
//! whenever the input changes. The count and all intermediate data stay on GPU.
#![forbid(unsafe_code)]
use exact_gpu_device::*;
mod bindings;
pub use bindings::Prepared;

/// Offsets and stride are in u32 words. The selected field is relative to each record.
#[derive(Clone, Copy, Debug)]
pub struct Records {
    pub start: u32,
    pub stride: u32,
    pub field: u32,
    pub count: u32,
}

impl Records {
    pub fn words(count: u32) -> Self {
        Self {
            start: 0,
            stride: 1,
            field: 0,
            count,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Reduction {
    /// Wrapping addition. Empty input yields zero.
    Sum = 0,
    /// Empty input yields u32::MAX.
    Min = 1,
    /// Empty input yields zero.
    Max = 2,
}

#[derive(Clone, Copy, Debug)]
pub enum Operation {
    /// Reduce the selected field to one word using the device's granted capabilities.
    Reduce {
        reduction: Reduction,
        granted: Capabilities,
    },
    /// One wrapping u32 prefix per record.
    Exclusive,
    Inclusive,
    /// Copy whole records with a nonzero field in input order. Write the
    /// number copied to a separate word in the destination buffer.
    Compact {
        count_word: u32,
    },
    /// Stable ascending order by the low 1..=32 bits of the selected field.
    RadixSort {
        bits: u32,
    },
}

/// Bake each needed module once and select its registered handle at setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Scan,
    Tree,
    Subgroup,
}

impl Kernel {
    pub fn requires(self) -> Capabilities {
        if self == Self::Subgroup {
            Capabilities::COMPUTE_SUBGROUPS
        } else {
            Capabilities(0)
        }
    }

    #[cfg(not(exact_baked_shaders))]
    pub fn wgsl(self) -> &'static str {
        match self {
            Self::Scan => concat!(
                include_str!("common.wgsl"),
                include_str!("radix.wgsl"),
                include_str!("scan.wgsl")
            ),
            Self::Tree => concat!(
                include_str!("common.wgsl"),
                include_str!("tree.wgsl"),
                include_str!("reduce.wgsl")
            ),
            Self::Subgroup => concat!(
                include_str!("common.wgsl"),
                include_str!("subgroup.wgsl"),
                include_str!("reduce.wgsl")
            ),
        }
    }
}

pub struct Plan {
    kernel: Kernel,
    input_words: u32,
    output_words: u32,
    scratch_words: u32,
    steps: Vec<[u32; 12]>,
}

impl Plan {
    /// The destination starts at output_word. Even empty arrays need a
    /// four-byte binding. The returned sizes include all leading offsets.
    pub fn new(records: Records, op: Operation, output_word: u32) -> Result<Self, &'static str> {
        let Records {
            start,
            stride,
            field,
            count,
        } = records;
        if field >= stride || count > 65535 * 128 {
            return Err(
                "select a field inside each record and at most 65535 groups of 128 records",
            );
        }
        let words = count
            .checked_mul(stride)
            .ok_or("record span overflows u32")?;
        let input_words = start
            .checked_add(words)
            .ok_or("source end overflows u32")?
            .max(1);
        let (operation, argument, width) = match op {
            Operation::Reduce { reduction, .. } => (reduction as u32, 0, 1),
            Operation::RadixSort { bits } if (1..=32).contains(&bits) => (3, 0, words),
            Operation::RadixSort { .. } => return Err("select 1 to 32 radix bits"),
            Operation::Exclusive => (0, 0, count),
            Operation::Inclusive => (1, 0, count),
            Operation::Compact { count_word } => (2, count_word, words),
        };
        let end = output_word
            .checked_add(width)
            .ok_or("destination end overflows u32")?;
        let mut output_words = end.max(1);
        if let Operation::Compact { count_word } = op {
            if (output_word..end).contains(&count_word) {
                return Err("move the count outside the compacted records");
            }
            output_words = output_words.max(
                count_word
                    .checked_add(1)
                    .ok_or("count offset overflows u32")?,
            );
        }

        if let Operation::Reduce { granted, .. } = op {
            let kernel = if granted.has(Capability::ComputeSubgroups) {
                Kernel::Subgroup
            } else {
                Kernel::Tree
            };
            let mut length = count;
            let mut base = 0;
            let mut parent = 0;
            let mut steps = vec![];
            loop {
                let stage = u32::from(!steps.is_empty());
                steps.push([
                    count,
                    start,
                    stride,
                    field,
                    output_word,
                    operation,
                    0,
                    stage,
                    length,
                    base,
                    parent,
                    0,
                ]);
                if length <= 128 {
                    break;
                }
                length = length.div_ceil(128);
                base = parent;
                parent += length;
            }
            return Ok(Self {
                kernel,
                input_words,
                output_words,
                scratch_words: parent.max(1),
                steps,
            });
        }

        // Each level holds local exclusive ranks. Its block totals are the
        // next level's input. The final single word remains the grand total.
        let mut levels = Vec::new();
        let mut base = 0;
        let mut length = count;
        loop {
            let parent = base + length.max(1);
            levels.push((length, base, parent));
            base = parent;
            if length <= 128 {
                break;
            }
            length = length.div_ceil(128);
        }
        let total = base;
        let mut steps = vec![];
        let mut push = |operation, argument, stage, (length, base, parent)| {
            steps.push([
                count,
                start,
                stride,
                field,
                output_word,
                operation,
                argument,
                stage,
                length,
                base,
                parent,
                total,
            ]);
        };
        let (passes, indices) = match op {
            Operation::RadixSort { bits } => (bits, 2 * count),
            _ => (1, 0),
        };
        for bit in 0..passes {
            let operation = if operation == 3 && bit + 1 == passes {
                4
            } else {
                operation
            };
            for &level in &levels {
                push(operation, argument + bit, 0, level);
            }
            for &level in levels.iter().rev().skip(1) {
                push(operation, argument + bit, 1, level);
            }
            push(operation, argument + bit, 2, levels[0]);
        }
        Ok(Self {
            kernel: Kernel::Scan,
            input_words,
            output_words,
            scratch_words: total + 1 + indices,
            steps,
        })
    }

    pub fn input_bytes(&self) -> u64 {
        u64::from(self.input_words) * 4
    }
    pub fn output_bytes(&self) -> u64 {
        u64::from(self.output_words) * 4
    }
    pub fn scratch_bytes(&self) -> u64 {
        u64::from(self.scratch_words) * 4
    }
    pub fn dispatches(&self) -> usize {
        self.steps.len()
    }

    pub fn kernel(&self) -> Kernel {
        self.kernel
    }
}
