"""Rewrite matrix multiplications by fixed weights as 1x1 convolutions (onnx only).

The two are the same arithmetic, but the RB5's GPU runs SNPE's fully connected layers far slower
than its convolutions. The rows of the input are laid out as an H x W image, because GPU images
have a limited width (MAX_IMAGE_WIDTH pixels, four channels per pixel).
"""
import math
from collections import Counter

import numpy as np
import onnx
from onnx import helper, numpy_helper

from realtime.fold_graph import tensor_shapes

MAX_IMAGE_WIDTH = 16384


def image_size(rows: int, channels: int) -> tuple[int, int]:
    """(height, width) with height x width == rows, as square as the GPU's image width allows."""
    widest = MAX_IMAGE_WIDTH // math.ceil(channels / 4)
    width = max((w for w in range(1, math.isqrt(rows) + 1) if rows % w == 0 and w <= widest), default=0)
    if width == 0:
        raise ValueError(f"{channels} channels do not fit in one GPU image")
    return rows // width, width


def _bias_add(node, users: dict, consts: dict, channels: int):
    """The Add that applies this layer's bias, and the bias, if that is all its output is used for."""
    nexts = users.get(node.output[0], [])
    if len(nexts) != 1 or nexts[0].op_type != "Add":
        return None, None
    for name in nexts[0].input:
        if name in consts and consts[name].shape == (channels,):
            return nexts[0], consts[name]
    return None, None


def matmul_to_conv(model: onnx.ModelProto) -> onnx.ModelProto:
    """Copy of a static model with every MatMul by a fixed 2-D weight as a 1x1 convolution."""
    out = onnx.ModelProto()
    out.CopyFrom(model)
    graph, shapes = out.graph, tensor_shapes(out)
    consts = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    outputs = {o.name for o in graph.output}
    users: dict[str, list] = {}
    for n in graph.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    nodes, dropped = [], set()
    for n in graph.node:
        if n.output[0] in dropped:
            continue
        weight = consts.get(n.input[1]) if n.op_type == "MatMul" else None
        shape = shapes.get(n.input[0])
        if weight is None or weight.ndim != 2 or shape is None or len(shape) < 2:
            nodes.append(n)
            continue
        c_in, c_out = weight.shape
        h, w = image_size(int(np.prod(shape[:-1])), max(c_in, c_out))
        add, bias = (None, None) if n.output[0] in outputs else _bias_add(n, users, consts, c_out)
        final = add.output[0] if add is not None else n.output[0]
        if add is not None:
            dropped.add(final)
        p = f"{n.output[0]}_conv"
        new = {f"{p}_w": np.ascontiguousarray(weight.T.reshape(c_out, c_in, 1, 1)),
               f"{p}_in": np.array([1, h, w, c_in], np.int64),
               f"{p}_out": np.array([*shape[:-1], c_out], np.int64)}
        if bias is not None:
            new[f"{p}_b"] = bias
        graph.initializer.extend(numpy_helper.from_array(v, k) for k, v in new.items())
        conv_in = [f"{p}_1", f"{p}_w"] + ([f"{p}_b"] if bias is not None else [])
        nodes += [helper.make_node("Reshape", [n.input[0], f"{p}_in"], [f"{p}_0"], f"{p}_reshape_in"),
                  helper.make_node("Transpose", [f"{p}_0"], [f"{p}_1"], f"{p}_to_nchw", perm=[0, 3, 1, 2]),
                  helper.make_node("Conv", conv_in, [f"{p}_2"], f"{p}_conv", kernel_shape=[1, 1]),
                  helper.make_node("Transpose", [f"{p}_2"], [f"{p}_3"], f"{p}_to_nhwc", perm=[0, 2, 3, 1]),
                  helper.make_node("Reshape", [f"{p}_3", f"{p}_out"], [final], f"{p}_reshape_out")]
    del graph.node[:]
    graph.node.extend(nodes)
    used = Counter(i for n in nodes for i in n.input)
    kept = [i for i in graph.initializer if used[i.name]]
    del graph.initializer[:], graph.value_info[:]
    graph.initializer.extend(kept)
    return onnx.shape_inference.infer_shapes(out)
