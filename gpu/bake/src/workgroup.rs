//! A Workgroup variable without explicit layout must have no layout decorations
//! on its aggregate types (VUID-StandaloneSpirv-None-10684).
use spirv::{Decoration, Op, StorageClass};
use std::collections::BTreeSet;

/// Only receives fresh writer output. Its aggregate declarations follow
/// their components, so walking backwards reaches nested arrays and structs.
pub(super) fn implicit_layout(words: &mut Vec<u32>) {
    let mut scratch = BTreeSet::new();
    let mut buffers = BTreeSet::new();
    let mut aggregates = Vec::new();
    let mut decorations = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let end = at + (words[at] >> 16) as usize;
        let args = &words[at + 1..end];
        match (Op::from_u32(words[at] & 0xffff), args) {
            (Some(Op::Function), _) => break,
            (Some(Op::TypePointer), [_, space, ty]) => match StorageClass::from_u32(*space) {
                Some(StorageClass::Workgroup) => {
                    scratch.insert(*ty);
                }
                Some(
                    StorageClass::Uniform
                    | StorageClass::StorageBuffer
                    | StorageClass::PushConstant,
                ) => {
                    buffers.insert(*ty);
                }
                _ => {}
            },
            (Some(Op::TypeArray | Op::TypeRuntimeArray), [id, _, ..]) => {
                aggregates.push((*id, &args[1..2]));
            }
            (Some(Op::TypeStruct), [id, members @ ..]) => aggregates.push((*id, members)),
            (Some(Op::Decorate), [id, kind, _]) if *kind == Decoration::ArrayStride as u32 => {
                decorations.push((*id, at..end));
            }
            (Some(Op::MemberDecorate), [id, _, kind, ..])
                if matches!(
                    Decoration::from_u32(*kind),
                    Some(
                        Decoration::Offset
                            | Decoration::MatrixStride
                            | Decoration::ColMajor
                            | Decoration::RowMajor
                    )
                ) =>
            {
                decorations.push((*id, at..end))
            }
            _ => {}
        }
        at = end;
    }
    for (id, members) in aggregates.into_iter().rev() {
        for types in [&mut scratch, &mut buffers] {
            if types.contains(&id) {
                types.extend(members);
            }
        }
    }
    // Shared interface types retain their ABI. The validator still rejects
    // a module if the writer used an incompatible type in both spaces.
    for (id, range) in decorations.into_iter().rev() {
        if scratch.contains(&id) && !buffers.contains(&id) {
            words.drain(range);
        }
    }
}

#[test]
fn nested_scratch_preserves_shared_buffer_layouts() {
    let mut module = vec![0; 5];
    let mut emit = |op: Op, args: &[u32]| {
        module.push(((args.len() as u32 + 1) << 16) | op as u32);
        module.extend(args);
    };
    emit(Op::Decorate, &[3, Decoration::ArrayStride as u32, 32]);
    emit(Op::MemberDecorate, &[2, 0, Decoration::Offset as u32, 0]);
    emit(Op::MemberDecorate, &[1, 0, Decoration::Offset as u32, 0]);
    emit(Op::TypeStruct, &[1, 9]);
    emit(Op::TypeStruct, &[2, 1]);
    emit(Op::TypeArray, &[3, 2, 8]);
    emit(Op::TypeRuntimeArray, &[4, 1]);
    emit(Op::TypePointer, &[5, StorageClass::StorageBuffer as u32, 4]);
    emit(Op::TypePointer, &[6, StorageClass::Workgroup as u32, 3]);
    let keep = module[5 + 4 + 5..].to_vec();
    implicit_layout(&mut module);
    assert_eq!(&module[5..], keep);
}
