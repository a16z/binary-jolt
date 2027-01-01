use super::*;
use crate::{node::tests::synthetic_image, tree::node_input, CpuNodeProver};
use binary_jolt_arith::TraceExponent;
use binary_jolt_verifier::{
    admission::descriptor::rows,
    advice::AdvicePolicy,
    join::{
        group::{ContextKeys, GroupContext, IntervalReceipt, Port},
        union::{
            decode_output, encode_output, ChildKind, NodeChild, NodeChildren, NodeContext,
            NodeProof as ChildProof,
        },
        ExecutionStatement, JoinError,
    },
    proof::inspect,
    statement::Statement,
};
use common::jolt_device::JoltDevice;
use rayon::ThreadPoolBuilder;
use std::fs::Permissions;
use std::os::unix::fs::PermissionsExt;
use std::{env, fs};
use tempfile::{Builder, TempDir};

fn fixture(prover: &mut GpuNodeProver) -> (HostNode, Vec<u8>, Vec<u8>) {
    let image = prover
        .load(
            synthetic_image(4, true),
            NodeKind::Upper,
            rows::node().unwrap(),
            None,
        )
        .unwrap();
    let node = image.prepared;
    let mut device = JoltDevice::new(&node.source.memory);
    // Extend the receipt copied by `synthetic_image` past 2^13 executed rows so
    // the node witness pads to 2^14 cycles and enters compact CUDA ingress.
    device.outputs.resize(11_000, 0x5a);
    let context = GroupContext {
        preprocessing: node.preprocessing.verifier(),
        execution: &ExecutionStatement {
            statement: Statement {
                continuation: None,
                device,
            },
            n_max: 2,
        },
        chunk_count: 2,
        genesis_log_T: TraceExponent::literal::<10>(),
        genesis_log_ram: 22,
        keys: ContextKeys::Node(&image.digest),
        policy: AdvicePolicy::Require,
        expected_halt_pc: None,
    }
    .canonical_context(node.row.fields().parameter_set as u8, None)
    .unwrap();
    let entry_pc = node.preprocessing.program().metadata().entry_pc;
    let advice = encode_output(&IntervalReceipt {
        context: context.clone(),
        start: 0,
        end: 2,
        kind: NodeKind::Upper,
        left: Port::Genesis { entry_pc },
        right: Port::Completion { final_pc: entry_pc },
    })
    .unwrap();
    let input = node_input(&context, 0..2, advice).unwrap();
    (node, input.public, input.advice)
}

fn cpu_fixture(node: &HostNode) -> HostNode {
    let cpu = HostNode::load(
        synthetic_image(4, true),
        NodeKind::Upper,
        node.row.clone(),
        Some(&node.key),
    )
    .unwrap();
    assert_eq!(cpu.key, node.key);
    assert_eq!(
        cpu.prepared.preprocessing.statics().rows,
        node.preprocessing.statics().rows
    );
    cpu.prepared
}

fn scout_tempdir() -> TempDir {
    Builder::new()
        .permissions(Permissions::from_mode(0o700))
        .tempdir()
        .unwrap()
}

fn build_fixture_scout(dir: &Path) {
    let guest = synthetic_image(4, true);
    let loaded =
        HostNode::load(guest.clone(), NodeKind::Upper, rows::node().unwrap(), None).unwrap();
    GpuNodeProver::build_node_scout(
        PrebuiltGuest {
            image: guest,
            key: loaded.key,
        },
        dir,
    )
    .unwrap();
}

fn fixture_prover(temp: &Path) -> GpuNodeProver {
    let dir = env::var_os("BINARY_JOLT_TEST_NODE_SCOUT").map_or_else(
        || {
            assert!(
                env::var_os("BINARY_JOLT_REQUIRE_GPU").is_none(),
                "set BINARY_JOLT_TEST_NODE_SCOUT to the prebuilt fixture directory"
            );
            build_fixture_scout(temp);
            temp.to_owned()
        },
        PathBuf::from,
    );
    GpuNodeProver::default().with_prebuilt_scout(dir)
}

// keep: (e) a supplied scout must match the node even after a successful cached load
#[test]
fn prebuilt_node_scout_binds_guest() {
    let tmp = scout_tempdir();
    let dir = env::var_os("BINARY_JOLT_TEST_NODE_SCOUT_OUT")
        .map_or_else(|| tmp.path().to_owned(), PathBuf::from);
    build_fixture_scout(&dir);
    let mut prover = GpuNodeProver::default().with_prebuilt_scout(dir.clone());
    let (node, public, advice) = fixture(&mut prover);
    let load_with_key = |prover: &mut GpuNodeProver, key: &[u8]| {
        prover.load(
            synthetic_image(4, true),
            NodeKind::Upper,
            node.row.clone(),
            Some(key),
        )
    };
    let cpu_image = |salt| {
        HostNode::load(
            synthetic_image(salt, true),
            NodeKind::Upper,
            node.row.clone(),
            None,
        )
        .unwrap()
    };
    assert_eq!(
        load_with_key(&mut prover, &cpu_image(4).key).unwrap().key,
        node.key
    );
    assert!(load_with_key(&mut prover, &cpu_image(5).key).is_err());
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let worker_key = pool.install(|| {
        let mut worker = GpuNodeProver::default().with_prebuilt_scout(dir.clone());
        load_with_key(&mut worker, &node.key).unwrap().key
    });
    assert_eq!(worker_key, node.key);
    let request = GpuNodeProver::prepare(&node, &public, &advice).unwrap();
    let cpu = CpuNodeProver::prepare(&cpu_fixture(&node), &public, &advice).unwrap();
    assert_eq!(request.statement, cpu.statement);
    assert_eq!(request.expanded_rows, cpu.expanded_rows);
    assert!(prover
        .load(
            synthetic_image(5, true),
            NodeKind::Upper,
            node.row.clone(),
            None
        )
        .is_err());
    let damaged = scout_tempdir();
    let _ = fs::copy(dir.join("manifest"), damaged.path().join("manifest")).unwrap();
    let key_name = format!("key-{}.bin", hex::encode(node.row.digest().0));
    let _ = fs::copy(dir.join(&key_name), damaged.path().join(&key_name)).unwrap();
    let object = damaged.path().join("scout.so");
    fs::write(&object, b"truncated").unwrap();
    fs::set_permissions(object, Permissions::from_mode(0o600)).unwrap();
    assert!(prover
        .with_prebuilt_scout(damaged.path().to_owned())
        .load(
            synthetic_image(4, true),
            NodeKind::Upper,
            node.row.clone(),
            Some(&node.key)
        )
        .is_err());
}

// keep: (e) the GPU route must reject a different ELF's key, changed context, bad proof and repeated interval
#[test]
fn gpu_node_authenticates_children() {
    let tmp = scout_tempdir();
    let mut prover = fixture_prover(tmp.path());
    let (node, public, advice) = fixture(&mut prover);
    assert!(prover
        .load(
            synthetic_image(5, true),
            NodeKind::Upper,
            node.row.clone(),
            Some(&node.key)
        )
        .is_err());
    let cpu_node = cpu_fixture(&node);
    let cpu_request = CpuNodeProver::prepare(&cpu_node, &public, &advice).unwrap();
    let request = GpuNodeProver::prepare(&node, &public, &advice).unwrap();
    assert_eq!(request.cycles, 1 << 14);
    assert_eq!(request.cycles, cpu_request.witness.cycle_count());
    assert_eq!(request.expanded_rows, cpu_request.expanded_rows);
    assert_eq!(request.final_pc, cpu_request.witness.final_pc());
    assert_eq!(request.statement, cpu_request.statement);
    assert_eq!(request.advice, cpu_request.advice);
    assert_eq!(request.initial_ram, cpu_request.witness.initial_ram());
    assert_eq!(
        request.final_ram.as_slice(),
        cpu_request.witness.final_ram()
    );
    assert_eq!(
        request.initial_registers,
        cpu_request.witness.initial_registers()
    );
    assert_eq!(
        request.final_registers,
        cpu_request.witness.final_registers()
    );
    assert_eq!(
        request.exec_input.admitted_rows() as usize,
        cpu_request.expanded_rows
    );
    assert_eq!(
        request.exec_input.cycles() as usize,
        cpu_request.witness.cycle_count()
    );
    let proof = CpuNodeProver.dispatch(&cpu_node, cpu_request).unwrap();
    let header = inspect(&proof.wire, node.preprocessing.verifier(), &proof.statement).unwrap();
    assert_eq!(header.records(), &request.records);
    assert_eq!(
        request.exec_input.admitted_rows() as usize,
        proof.expanded_rows
    );
    let copy = || SerializedNodeProof {
        statement: proof.statement.clone(),
        wire: proof.wire.clone(),
        expanded_rows: proof.expanded_rows,
    };
    let mut bad = copy();
    let mut receipt = decode_output(&bad.statement.device.outputs).unwrap();
    let digest = node.preprocessing.key().unwrap().digest();
    let offset = receipt
        .context
        .windows(digest.len())
        .rposition(|bytes| bytes == digest)
        .unwrap();
    receipt.context[offset] ^= 1;
    bad.statement.device.outputs = encode_output(&receipt).unwrap();
    assert!(matches!(
        GpuNodeProver::verify(&node, bad)
            .err()
            .unwrap()
            .downcast_ref(),
        Some(JoinError::NodeKey)
    ));
    let mut bad = copy();
    *bad.statement.device.inputs.last_mut().unwrap() ^= 1;
    assert!(matches!(
        GpuNodeProver::verify(&node, bad)
            .err()
            .unwrap()
            .downcast_ref(),
        Some(JoinError::NodeContext)
    ));
    let mut bad = copy();
    let _ = bad.wire.pop();
    assert!(GpuNodeProver::verify(&node, bad).is_err());
    let verified = GpuNodeProver::verify(&node, copy()).unwrap();
    assert_eq!(verified.interval, 0..2);
    let context = NodeContext::from_bytes(&verified.context).unwrap();
    let mut join = context.join(NodeChildren::new(ChildKind::Recursive, 2).unwrap());
    let child = || NodeChild::Recursive {
        proof: ChildProof {
            preprocessing: node.preprocessing.verifier(),
            statement: &proof.statement,
            proof: &proof.wire,
        },
        on_decoded: || {},
    };
    join.push(child()).unwrap();
    assert!(matches!(join.push(child()), Err(JoinError::Shape)));
}

// keep: (d) two dispatches must reproduce the CPU proof and authenticated frame on one CUDA arena
#[test]
fn gpu_node_matches_cpu() {
    let tmp = scout_tempdir();
    let mut prover = fixture_prover(tmp.path());
    let (node, public, advice) = fixture(&mut prover);
    let cpu_node = cpu_fixture(&node);
    let request = CpuNodeProver::prepare(&cpu_node, &public, &advice).unwrap();
    let proof = CpuNodeProver.dispatch(&cpu_node, request).unwrap();
    let wire = proof.wire.clone();
    let cpu = CpuNodeProver::verify(&cpu_node, proof).unwrap();
    assert_eq!(cpu.expanded_rows.next_power_of_two(), 1 << 14);
    for _ in 0..2 {
        let request = GpuNodeProver::prepare(&node, &public, &advice).unwrap();
        let proof = match prover.dispatch(&node, request) {
            Ok(proof) => proof,
            Err(error)
                if env::var_os("BINARY_JOLT_REQUIRE_GPU").is_none()
                    && error
                        .downcast_ref::<BinaryJoltProverError>()
                        .and_then(|err| match err {
                            BinaryJoltProverError::Device(inner) => {
                                inner.downcast_ref::<GpuError>()
                            }
                            _ => None,
                        })
                        .is_some_and(|err| matches!(err, GpuError::NoDevice(_))) =>
            {
                return;
            }
            other => other.unwrap(),
        };
        assert_eq!(proof.wire, wire);
        let gpu = GpuNodeProver::verify(&node, proof).unwrap();
        assert_eq!(gpu.frame, cpu.frame);
        assert_eq!(gpu.interval, cpu.interval);
        assert_eq!(gpu.expanded_rows, cpu.expanded_rows);
    }
    assert!(prover.arena.is_some());
    assert!(prover.idle.is_none());
    let _ = prover
        .load(
            synthetic_image(4, true),
            NodeKind::Upper,
            rows::node().unwrap(),
            None,
        )
        .unwrap();
    assert!(prover.arena.is_none());
    assert!(prover.idle.is_none());
}
