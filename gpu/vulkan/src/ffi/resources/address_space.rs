//! The sparse address limit covers all live images and buffers, including
//! unbound probes and objects retired by a submission that has yet to finish.
use std::{cell::Cell, rc::Rc};

pub(in crate::ffi) struct AddressSpace(Rc<Cell<u64>>);

pub(super) struct Reservation {
    free: Rc<Cell<u64>>,
    bytes: u64,
}

/// Rust drops fields in order, including failed allocation and semaphore setup.
pub(super) struct Reserved<T> {
    pub handle: T,
    pub reservation: Reservation,
}

impl AddressSpace {
    pub(in crate::ffi) fn new(bytes: u64) -> Self {
        Self(Rc::new(Cell::new(bytes)))
    }

    pub(super) fn reserve(&self, bytes: u64) -> Option<Reservation> {
        let remaining = self.0.get().checked_sub(bytes)?;
        self.0.set(remaining);
        Some(Reservation {
            free: self.0.clone(),
            bytes,
        })
    }
}

impl Reservation {
    /// On older devices the size before creation is a conservative bound.
    pub(super) fn hold<T>(self, handle: T, actual: u64) -> Option<Reserved<T>> {
        let mut held = Reserved {
            handle,
            reservation: self,
        };
        let charge = &mut held.reservation;
        let surplus = charge.bytes.checked_sub(actual)?;
        charge.free.set(charge.free.get() + surplus);
        charge.bytes = actual;
        Some(held)
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.free.set(self.free.get() + self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_sparse_resources_share_the_limit_until_retirement() {
        let space = AddressSpace::new(10);
        struct Probe<'a>(&'a AddressSpace);
        impl Drop for Probe<'_> {
            fn drop(&mut self) {
                assert!(self.0.reserve(2).is_none());
            }
        }
        assert!(space.reserve(9).unwrap().hold(Probe(&space), 11).is_none());
        let image = space.reserve(9).unwrap().hold((), 6).unwrap();
        assert!(space.reserve(5).is_none());
        let probe = space.reserve(4).unwrap();
        assert!(space.reserve(1).is_none());
        drop(probe);
        let buffer = space.reserve(4).unwrap();
        drop(image);
        assert!(space.reserve(7).is_none());
        drop(buffer);
        assert!(space.reserve(10).is_some());
        assert!(space.reserve(u64::MAX).is_none());
    }
}
