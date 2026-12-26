"""Tests for rewriting fixed matrix multiplications as 1x1 convolutions."""
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from realtime.matmul_conv import MAX_IMAGE_WIDTH, image_size, matmul_to_conv


def _model(shape, bias=True, extra_output=False):
    rng = np.random.default_rng(1)
    w = rng.standard_normal((shape[-1], 5)).astype(np.float32)
    b = rng.standard_normal(5).astype(np.float32)
    nodes = [helper.make_node("MatMul", ["x", "w"], ["m"])]
    last = "m"
    if bias:
        nodes.append(helper.make_node("Add", ["b", "m"], ["y"]))
        last = "y"
    names = [last] + (["m"] if extra_output else [])
    outs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [*shape[:-1], 5]) for n in names]
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
                          outs, [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


@pytest.mark.parametrize("shape,bias,extra", [((1, 1037, 8), True, False), ((12, 1, 8), True, False),
                                               ((2, 3, 4, 8), False, False), ((1, 6, 8), True, True)])
def test_same_result_without_matmul(shape, bias, extra):
    model = _model(shape, bias, extra)
    before = model.SerializeToString()
    new = matmul_to_conv(model)
    onnx.checker.check_model(new, full_check=True)
    assert model.SerializeToString() == before
    assert "MatMul" not in {n.op_type for n in new.graph.node}
    x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    for a, b in zip(*(ReferenceEvaluator(m).run(None, {"x": x}) for m in (model, new))):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_product_of_two_inputs_is_kept():
    io = [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 3, 3]) for n in "xyz"]
    g = helper.make_graph([helper.make_node("MatMul", ["x", "y"], ["z"])], "g", io[:2], io[2:])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    assert [n.op_type for n in matmul_to_conv(model).graph.node] == ["MatMul"]


def test_image_size_covers_rows_and_fits_gpu():
    h, w = image_size(1037, 1536)
    assert h * w == 1037 and w * 1536 // 4 <= MAX_IMAGE_WIDTH and w > 1
