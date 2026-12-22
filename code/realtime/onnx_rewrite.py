"""Graph rewrites applied before a TensorRT build (onnx only, no model code is run).

Video Depth Anything's temporal attention uses 8 heads of size 8 in its last two layers. TensorRT
11.5 fuses the end of that attention (attention @ V, head merge, output projection) into one
kernel that returns NaN for the whole depth map in FP32; the FP16 build stops with an internal
assertion instead. Making the merged-heads tensor an extra engine output forces TensorRT to
write it out, which splits the fusion. The result then matches a CPU run of the same ONNX file
(median difference 0.02 %). Cost: one extra small buffer per layer, no extra copies to the host.
"""
import onnx
from onnx import helper

MIN_FUSED_HEAD = 16          # attention with head size below this gets its output pinned
PIN_PREFIX = "pinned_attention_"
_LAYOUT_OPS = ("Reshape", "Transpose")


def _head_size(softmax: onnx.NodeProto, producers: dict, shapes: dict) -> int | None:
    """Size of the contracted axis of the Q @ K^T MatMul feeding this Softmax, if found."""
    node = producers.get(softmax.input[0])
    while node is not None and node.op_type in ("Mul", "Div", "Add", "Cast", "Reshape"):
        node = producers.get(node.input[0])
    if node is None or node.op_type != "MatMul":
        return None
    shp = shapes.get(node.input[0])
    return shp[-1] if shp and shp[-1] > 0 else None


def _merged_heads(softmax: onnx.NodeProto, consumers: dict) -> str | None:
    """Follow Softmax -> MatMul (with V) -> Reshape/Transpose chain; return its last tensor."""
    users = consumers.get(softmax.output[0], [])
    while len(users) == 1 and users[0].op_type == "Cast":
        users = consumers.get(users[0].output[0], [])
    if len(users) != 1 or users[0].op_type != "MatMul":
        return None
    out = users[0].output[0]
    nxt = consumers.get(out, [])
    while len(nxt) == 1 and nxt[0].op_type in _LAYOUT_OPS:
        out = nxt[0].output[0]
        nxt = consumers.get(out, [])
    return out


def pin_small_head_attention(model: onnx.ModelProto) -> list[str]:
    """Add the merged-heads tensor of each small-head attention as an extra graph output.

    Returns the names of the added outputs (empty when the graph has no such attention).
    The graph is edited in place.
    """
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(inferred.graph.value_info) + list(inferred.graph.input)}
    types = {v.name: v.type.tensor_type.elem_type for v in inferred.graph.value_info}
    producers = {o: n for n in model.graph.node for o in n.output}
    consumers: dict[str, list] = {}
    for n in model.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    existing = {o.name for o in model.graph.output}
    added = []
    for node in list(model.graph.node):
        if node.op_type != "Softmax":
            continue
        head = _head_size(node, producers, shapes)
        if head is None or head >= MIN_FUSED_HEAD:
            continue
        tensor = _merged_heads(node, consumers)
        if tensor is None or tensor in existing:
            continue
        name = f"{PIN_PREFIX}{len(added)}"
        model.graph.node.append(helper.make_node("Identity", [tensor], [name], name=name))
        model.graph.output.append(helper.make_tensor_value_info(
            name, types.get(tensor, onnx.TensorProto.FLOAT), shapes.get(tensor)))
        existing.add(tensor)
        added.append(name)
    return added
