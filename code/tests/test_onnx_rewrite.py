"""Tests for the TensorRT work-around graph rewrites (pure onnx, no GPU)."""
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from realtime.onnx_rewrite import PIN_PREFIX, pin_small_head_attention


def _attention(head: int) -> onnx.ModelProto:
    """q, k, v [B, T, head] -> softmax(q @ k^T) @ v -> reshape to [B*T*head] -> MatMul proj."""
    b, t = 4, 3
    nodes = [
        helper.make_node("Transpose", ["k"], ["kt"], perm=[0, 2, 1]),
        helper.make_node("MatMul", ["q", "kt"], ["scores"]),
        helper.make_node("Softmax", ["scores"], ["probs"], axis=-1),
        helper.make_node("MatMul", ["probs", "v"], ["att"]),
        helper.make_node("Reshape", ["att", "shape"], ["merged"]),
        helper.make_node("MatMul", ["merged", "w"], ["y"]),
    ]
    inits = [numpy_helper.from_array(np.array([b * t, head], np.int64), "shape"),
             numpy_helper.from_array(np.eye(head, dtype=np.float32), "w")]
    ins = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [b, t, head]) for n in "qkv"]
    out = [helper.make_tensor_value_info("y", TensorProto.FLOAT, [b * t, head])]
    graph = helper.make_graph(nodes, "att", ins, out, inits)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_small_head_gets_pinned_output():
    m = _attention(8)
    added = pin_small_head_attention(m)
    assert added == [f"{PIN_PREFIX}0"]
    onnx.checker.check_model(m)
    ident = [n for n in m.graph.node if n.op_type == "Identity"]
    assert ident[0].input[0] == "merged"            # end of the head-merge chain
    assert [o.name for o in m.graph.output] == ["y", f"{PIN_PREFIX}0"]


def test_large_head_untouched():
    m = _attention(32)
    assert pin_small_head_attention(m) == []
    assert len(m.graph.output) == 1


def test_pinned_graph_computes_same_result():
    ref = pytest.importorskip("onnx.reference")
    m = _attention(8)
    rng = np.random.default_rng(0)
    feed = {n: rng.standard_normal((4, 3, 8)).astype(np.float32) for n in "qkv"}
    before = ref.ReferenceEvaluator(m).run(["y"], feed)[0]
    pin_small_head_attention(m)
    after = ref.ReferenceEvaluator(m).run(["y"], feed)[0]
    np.testing.assert_array_equal(before, after)


def test_fix_mixed_inputs_casts_fp32_side():
    bt = pytest.importorskip("realtime.build_engines")
    nodes = [helper.make_node("MatMul", ["a", "b"], ["c"])]
    ins = [helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 2]),
           helper.make_tensor_value_info("b", TensorProto.FLOAT16, [2, 2])]
    out = [helper.make_tensor_value_info("c", TensorProto.FLOAT16, [2, 2])]
    m = helper.make_model(helper.make_graph(nodes, "g", ins, out),
                          opset_imports=[helper.make_opsetid("", 17)])
    assert bt.fix_mixed_inputs(m) == 1
    cast = m.graph.node[0]
    assert cast.op_type == "Cast" and cast.input[0] == "a"
    assert m.graph.node[1].input[0] == cast.output[0]
    onnx.checker.check_model(m)
