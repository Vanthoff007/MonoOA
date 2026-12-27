import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from realtime.prepare_dsp import channel_ranges, encoding, equalise, silu_blocks, split_outputs


def _conv_silu_conv() -> onnx.ModelProto:
    rng = np.random.default_rng(0)
    w1 = rng.standard_normal((4, 3, 1, 1)).astype(np.float32) * np.array([9, 1, .1, 3], np.float32)[:, None, None, None]
    init = [numpy_helper.from_array(a.astype(np.float32), n) for n, a in
            {"w1": w1, "b1": rng.standard_normal(4), "w2": rng.standard_normal((2, 4, 1, 1))}.items()]
    nodes = [helper.make_node("Conv", ["x", "w1", "b1"], ["y"], name="c1"),
             helper.make_node("Sigmoid", ["y"], ["s"], name="s1"),
             helper.make_node("Mul", ["y", "s"], ["z"], name="m1"),
             helper.make_node("Conv", ["z", "w2"], ["out"], name="c2")]
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
                          [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 2, 8, 8])], init)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def test_equalise_keeps_the_float_result_and_evens_out_channels():
    m = _conv_silu_conv()
    x = np.random.default_rng(1).standard_normal((1, 3, 8, 8)).astype(np.float32) * 5
    probe = onnx.ModelProto()
    probe.CopyFrom(m)
    probe.graph.output.append(helper.make_tensor_value_info("y", TensorProto.FLOAT, None))
    hi, lo = channel_ranges(lambda n, v: ReferenceEvaluator(probe).run(n, {"x": v}), ["y"], [x])
    out, ranges = equalise(m, hi, lo)
    a, b = (ReferenceEvaluator(k).run(["out"], {"x": x})[0] for k in (m, out))
    assert np.allclose(a, b, atol=1e-4)
    assert set(ranges) == {"y", "y_full"}
    assert len(silu_blocks(m)) == 1 and len(m.graph.node) == 4       # the input model is not changed


def test_encoding_covers_zero_exactly():
    e = encoding(-1.0, 3.0)[0]
    assert abs(e["offset"] * e["scale"] - e["min"]) < 1e-9 and e["min"] < 0 < e["max"]


def test_no_calibration_images_is_an_error():
    with pytest.raises(ValueError):
        channel_ranges(lambda n, v: [], ["y"], [])


def test_split_outputs_refuses_other_models():
    with pytest.raises(RuntimeError):
        split_outputs(_conv_silu_conv())
