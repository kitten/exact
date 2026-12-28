//! Only the immutable render state is shared. Each handle keeps its own
//! bindings, depth state and lazy indirect pipeline.
use super::*;

// The verified seal covers the vertex layout and every stage library. The
// archive key selects functions and attachment state within that variant.
pub(super) type Key = ([u8; 32], ShaderKey, archive::PipelineKey);
type State = Obj<dyn MTLRenderPipelineState>;
const LIMIT: usize = 128;

#[derive(Default)]
pub(super) struct PipelineCache(VecDeque<(Key, State)>);

impl PipelineCache {
    pub fn get(&self, key: &Key) -> Option<State> {
        self.0
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, state)| state.clone())
    }

    pub fn insert(&mut self, key: Key, state: State) {
        if let Some(index) = self.0.iter().rposition(|(k, _)| *k == key) {
            self.0.remove(index);
        } else if self.0.len() == LIMIT {
            self.0.pop_front();
        }
        self.0.push_back((key, state));
    }

    pub fn commit(&mut self, staged: Self) {
        for (key, state) in staged.0 {
            self.insert(key, state);
        }
    }
}
