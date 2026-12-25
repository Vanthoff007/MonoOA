"""Tests for the static-graph clean-up done before an SNPE conversion (pure onnx, no GPU)."""
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from realtime.fold_graph import fold_static_graph, keep_outputs, non_static_tensors

ref = pytest.importorskip("onnx.reference")


def _model(nodes, outputs, inits=(), in_shape=(1, 1, 2, 3)) -> onnx.ModelProto:
    ins = [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(in_shape))]
    outs = [helper.make_tensor_value_info(o, TensorProto.FLOAT, None) for o in outputs]
    graph = helper.make_graph(list(nodes), "g", ins, outs, list(inits))
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def _const(name: str, value, dtype=np.int64):
    return numpy_helper.from_array(np.array(value, dtype), name)


def _run(m, out, shape=(1, 1, 2, 3)):
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    return ref.ReferenceEvaluator(m).run([out], {"x": x})[0]


def _shape_math_model():
    """Reshape to a size computed from Shape -> Gather -> Mod -> Concat, as torch exports it."""
    nodes = [
        helper.make_node("Shape", ["x"], ["s"]),
        helper.make_node("Gather", ["s", "three"], ["w"], axis=0),
        helper.make_node("Mod", ["w", "two"], ["r"]),
        helper.make_node("Concat", ["minus", "r"], ["target"], axis=0),
        helper.make_node("Reshape", ["x", "target"], ["y"]),
    ]
    return _model(nodes, ["y"], [_const("three", [3]), _const("two", [2]), _const("minus", [-1])])


def _if_model(axis_len: int):
    """Squeeze axis 1 only if it has length 1: what torch exports for `x.squeeze(1)`."""
    then_g = helper.make_graph(
        [helper.make_node("Constant", [], ["ax"], value=_const("", [1])),
         helper.make_node("Squeeze", ["a", "ax"], ["t"])], "then", [],
        [helper.make_tensor_value_info("t", TensorProto.FLOAT, None)])
    else_g = helper.make_graph([helper.make_node("Identity", ["a"], ["e"])], "else", [],
                               [helper.make_tensor_value_info("e", TensorProto.FLOAT, None)])
    nodes = [
        helper.make_node("Relu", ["x"], ["a"]),
        helper.make_node("Shape", ["a"], ["s"]),
        helper.make_node("Gather", ["s", "one"], ["d"], axis=0),
        helper.make_node("Equal", ["d", "one"], ["c"]),
        helper.make_node("If", ["c"], ["y"], then_branch=then_g, else_branch=else_g),
    ]
    return _model(nodes, ["y"], [_const("one", [1])], (1, axis_len, 2, 3))


def test_shape_math_is_folded_and_result_unchanged():
    m = _shape_math_model()
    folded = fold_static_graph(m)
    assert [n.op_type for n in folded.graph.node] == ["Reshape"]
    np.testing.assert_array_equal(_run(folded, "y"), _run(m, "y"))
    onnx.checker.check_model(folded)


@pytest.mark.parametrize("axis_len, shape", [(1, (1, 2, 3)), (4, (1, 4, 2, 3))])
def test_if_is_replaced_by_the_branch_taken(axis_len, shape):
    m = _if_model(axis_len)
    folded = fold_static_graph(m)
    assert "If" not in {n.op_type for n in folded.graph.node}
    x_shape = (1, axis_len, 2, 3)
    out = _run(folded, "y", x_shape)
    assert out.shape == shape
    np.testing.assert_array_equal(out, _run(m, "y", x_shape))


def test_input_model_is_not_changed():
    m = _shape_math_model()
    before = m.SerializeToString()
    fold_static_graph(m)
    assert m.SerializeToString() == before


def test_all_shapes_static_after_folding():
    m = _shape_math_model()
    assert non_static_tensors(fold_static_graph(m)) == []


def test_keep_outputs_drops_unused_nodes_and_weights():
    nodes = [helper.make_node("Relu", ["x"], ["y"]), helper.make_node("Mul", ["x", "big"], ["z"])]
    m = _model(nodes, ["y", "z"], [_const("big", np.ones((1, 1, 2, 3)), np.float32)])
    kept = keep_outputs(m, ["y"])
    assert [n.op_type for n in kept.graph.node] == ["Relu"]
    assert not kept.graph.initializer
    assert [o.name for o in kept.graph.output] == ["y"]


def test_keep_outputs_rejects_unknown_name():
    with pytest.raises(ValueError, match="nope"):
        keep_outputs(_shape_math_model(), ["nope"])


def test_dynamic_input_is_rejected():
    m = _shape_math_model()
    m.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    with pytest.raises(ValueError, match="static"):
        fold_static_graph(m)


@pytest.mark.parametrize("to, left", [(TensorProto.FLOAT, ["Relu", "Sqrt"]),
                                      (TensorProto.FLOAT16, ["Relu", "Cast", "Sqrt"])])
def test_only_casts_that_change_nothing_are_removed(to, left):
    nodes = [helper.make_node("Relu", ["x"], ["a"]), helper.make_node("Cast", ["a"], ["b"], to=to),
             helper.make_node("Sqrt", ["b"], ["y"])]
    m = _model(nodes, ["y"])
    m.graph.output[0].type.tensor_type.elem_type = to
    folded = fold_static_graph(m)
    assert [n.op_type for n in folded.graph.node] == left
    np.testing.assert_array_equal(_run(folded, "y"), _run(m, "y"))
