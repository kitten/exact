//! Opt-in reuse for consecutive, identically described scratch resources.
//! Neither endpoint may survive the submission. The normal frame validator
//! still checks every direct and indirect use, including groups and views.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementHint {
    Texture(Handle<Texture>, Handle<Texture>),
    Buffer(Handle<Buffer>, Handle<Buffer>),
}

/// Counts for explicit handoffs. A refused submission reports zero for both.
/// A driver requiring dedicated or incompatible storage gets separate allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlacementReport {
    pub reused: usize,
    pub fallback: usize,
}

impl TexturePlacements {
    /// Reserve each explicit texture chain before assigning automatic slots.
    /// Keep the checked plan separate so reports count only requested pairs.
    pub fn plan_with_hints(
        frame: &Frame,
        explicit: Option<&PlacementPlan>,
        external: impl Fn(u32) -> bool,
    ) -> Self {
        let Some(plan) = explicit else {
            return Self::plan_excluding(frame, external);
        };
        let mut slots =
            Self::plan_excluding(frame, |id| external(id) || plan.textures.root(id).is_some());
        slots.0.extend(&plan.textures.0);
        slots
    }

    /// Suggest independent chains of frame-local textures. Hosts supplying
    /// external images must omit those pairs before submission.
    pub fn hints(frame: &Frame) -> Vec<PlacementHint> {
        let local: BTreeSet<_> = frame
            .commands
            .iter()
            .filter_map(|c| match c {
                Command::Destroy(Kind::Texture, h) => Some(h.index),
                _ => None,
            })
            .collect();
        let slots = Self::plan_excluding(frame, |id| !local.contains(&id));
        let mut last = BTreeMap::new();
        let mut hints = Vec::new();
        for c in &frame.commands {
            if let Command::CreateTexture(h, _) | Command::CreateMipTexture(h, _, _) = c
                && let Some(root) = slots.root(h.index)
                && let Some(before) = last.insert(root, *h)
            {
                hints.push(PlacementHint::Texture(before, *h));
            }
        }
        hints
    }
}

/// Native executor input. This proof is valid only for the exact frame supplied
/// and must be paired with a successful full validation against the live table.
#[derive(Default, Debug)]
pub struct PlacementPlan {
    textures: TexturePlacements,
    buffers: BTreeMap<u32, u32>,
}

#[derive(PartialEq, Eq)]
enum Desc<'a> {
    Texture(&'a TextureDesc, u32),
    Buffer(&'a BufferDesc),
}

type Key = (u32, u32, u32);
fn key<T>(kind: Kind, h: Handle<T>) -> Key {
    (kind as u32, h.index, h.generation)
}

impl PlacementPlan {
    pub fn checked(
        frame: &Frame,
        hints: &[PlacementHint],
        external: impl Fn(u32) -> bool,
    ) -> Result<Self, Refusal> {
        use Command::*;
        let invalid = |index: usize, reason: &str| Refusal {
            command_index: index as u32,
            reason: format!(
                "{reason}; fix: pair equal frame-local scratch resources in destroy/create order"
            ),
        };
        let mut edges = BTreeMap::new();
        let mut sources = BTreeSet::new();
        for &hint in hints {
            let (a, b) = match hint {
                PlacementHint::Texture(a, b) => (key(Kind::Texture, a), key(Kind::Texture, b)),
                PlacementHint::Buffer(a, b) => (key(Kind::Buffer, a), key(Kind::Buffer, b)),
            };
            if a == b || !sources.insert(a) || edges.insert(b, a).is_some() {
                return Err(invalid(0, "placement has duplicate or branching owners"));
            }
        }
        let mut result = Self::default();
        let mut owners = BTreeMap::new();
        let requested = |k: &Key| sources.contains(k) || edges.contains_key(k);
        for (index, c) in frame.commands.iter().enumerate() {
            let (id, desc) = match c {
                CreateTexture(h, d) | CreateMipTexture(h, d, _)
                    if requested(&key(Kind::Texture, *h)) =>
                {
                    if d.usage.contains(TextureUsage::TRANSIENT) || external(h.index) {
                        return Err(invalid(
                            index,
                            "external or transient attachment cannot share a slot",
                        ));
                    }
                    let levels = match c {
                        CreateMipTexture(_, _, n) => *n,
                        _ => 1,
                    };
                    (key(Kind::Texture, *h), Desc::Texture(d, levels))
                }
                CreateBuffer(h, d) if requested(&key(Kind::Buffer, *h)) => {
                    (key(Kind::Buffer, *h), Desc::Buffer(d))
                }
                Destroy(kind, h) => {
                    if let Some((_, released)) = owners.get_mut(&key(*kind, *h)) {
                        *released = true;
                    }
                    continue;
                }
                Present { target } if requested(&key(Kind::Texture, *target.texture())) => {
                    return Err(invalid(index, "presented texture cannot share a slot"));
                }
                _ => continue,
            };
            if let Some(&previous) = edges.get(&id) {
                match owners.get(&previous) {
                    Some((old, true)) if old == &desc => {}
                    Some((_, true)) => return Err(invalid(index, "placement descriptors differ")),
                    _ => {
                        return Err(invalid(
                            index,
                            "placement lifetimes overlap or the predecessor is missing",
                        ));
                    }
                }
                match desc {
                    Desc::Texture(..) => {
                        let root = *result.textures.0.entry(previous.1).or_insert(previous.1);
                        result.textures.0.insert(id.1, root);
                    }
                    Desc::Buffer(_) => {
                        result.buffers.insert(id.1, previous.1);
                    }
                }
            }
            owners.insert(id, (desc, false));
        }
        if sources
            .iter()
            .chain(edges.keys())
            .any(|k| !matches!(owners.get(k), Some((_, true))))
        {
            return Err(invalid(
                0,
                "placement needs current handles destroyed in this frame",
            ));
        }
        Ok(result)
    }

    pub fn textures(&self) -> &TexturePlacements {
        &self.textures
    }
    pub fn previous_buffer(&self, index: u32) -> Option<u32> {
        self.buffers.get(&index).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Command::*;

    #[test]
    fn hints_require_complete_private_lifetimes_and_linear_chains() {
        let h = |i| Handle::new(i, 1);
        let release = |i| Destroy(Kind::Texture, Handle::new(i, 1));
        let create = |i| {
            CreateTexture(
                h(i),
                atlas_texture(Size {
                    width: 8,
                    height: 8,
                }),
            )
        };
        let mut f = Frame {
            bytes: vec![],
            commands: vec![
                create(1),
                release(1),
                create(2),
                release(2),
                create(3),
                release(3),
            ],
        };
        let pair = |a, b| PlacementHint::Texture(h(a), h(b));
        let hints = TexturePlacements::hints(&f);
        assert_eq!(hints, [pair(1, 2), pair(2, 3)]);
        let check = |frame: &Frame, hints: &[PlacementHint]| {
            PlacementPlan::checked(frame, hints, |_| false)
        };
        let p = check(&f, &[pair(2, 3), pair(1, 2)]).unwrap();
        assert_eq!(p.textures().root(3), Some(1));
        assert!(PlacementPlan::checked(&f, &hints, |i| i == 2).is_err());
        for bad in [
            vec![pair(1, 1)],
            vec![pair(3, 1)],
            vec![pair(1, 2), pair(1, 3)],
            vec![pair(1, 3), pair(2, 3)],
            vec![PlacementHint::Texture(h(1), Handle::new(2, 2))],
        ] {
            assert!(check(&f, &bad).is_err(), "{bad:?}");
        }
        f.commands.swap(1, 2);
        assert_eq!(check(&f, &hints).unwrap_err().command_index, 1);
        f.commands.swap(1, 2);
        f.commands.insert(
            1,
            Present {
                target: PresentTarget::SharedTexture(h(1)),
            },
        );
        assert!(check(&f, &hints).is_err());
        f.commands.remove(1);
        f.commands.pop();
        assert!(check(&f, &hints).is_err());
        assert_eq!(TexturePlacements::hints(&f), [pair(1, 2)]);
        f.commands[2] = CreateMipTexture(
            h(2),
            atlas_texture(Size {
                width: 8,
                height: 8,
            }),
            2,
        );
        assert_eq!(check(&f, &[pair(1, 2)]).unwrap_err().command_index, 2);
    }

    #[test]
    fn explicit_slots_leave_unrelated_textures_available() {
        let texture = |id| Handle::new(id, 1);
        let mut frame = Frame {
            bytes: vec![],
            commands: vec![],
        };
        for id in 0..5 {
            frame.commands.push(CreateTexture(
                texture(id),
                atlas_texture(Size {
                    width: 8,
                    height: 8,
                }),
            ));
            frame
                .commands
                .push(Destroy(Kind::Texture, Handle::new(id, 1)));
        }
        let external = |id| id == 3;
        let hint = PlacementHint::Texture(texture(1), texture(4));
        let checked = PlacementPlan::checked(&frame, &[hint], external).unwrap();
        let slots = TexturePlacements::plan_with_hints(&frame, Some(&checked), external);
        assert_eq!(slots.0, BTreeMap::from([(0, 0), (1, 1), (2, 0), (4, 1)]));
        assert_eq!(checked.textures().0, BTreeMap::from([(1, 1), (4, 1)]));
    }

    #[test]
    fn buffer_slots_preserve_predecessors_for_range_barriers() {
        let h = |i| Handle::new(i, 1);
        let mut f = Frame {
            bytes: vec![],
            commands: vec![],
        };
        for i in 0..3 {
            f.commands.push(CreateBuffer(
                h(i),
                BufferDesc {
                    size: 16,
                    usage: BufferUsage::STORAGE,
                },
            ));
            f.commands.push(Destroy(Kind::Buffer, Handle::new(i, 1)));
        }
        let hints = [
            PlacementHint::Buffer(h(0), h(1)),
            PlacementHint::Buffer(h(1), h(2)),
        ];
        let p = PlacementPlan::checked(&f, &hints, |_| false).unwrap();
        assert_eq!(p.previous_buffer(0), None);
        assert_eq!(p.previous_buffer(2), Some(1));
        f.commands[2] = CreateBuffer(
            h(1),
            BufferDesc {
                size: 32,
                usage: BufferUsage::STORAGE,
            },
        );
        assert!(PlacementPlan::checked(&f, &hints, |_| false).is_err());
    }
}
