"""Make an exported ONNX graph fully static (onnx only, no model code is run).

Every input size is fixed, so everything the exporter computes from tensor shapes (Shape, Gather,
Mod, If, ...) has one possible value. Folding it to constants removes operations that the RB5's
GPU runtime lacks (If, Mod) and gives every tensor a known shape, without touching the network's
own arithmetic. None of these functions changes the model passed in.
"""
import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

_NOT_FOLDED = {"If", "Loop", "Scan", "RandomNormal", "RandomUniform",
               "RandomNormalLike", "RandomUniformLike"}


def _static_dims(value: onnx.ValueInfoProto) -> list[int] | None:
    t = value.type.tensor_type
    if not t.HasField("shape"):
        return None
    dims = [d.dim_value if d.HasField("dim_value") else -1 for d in t.shape.dim]
    return dims if all(d >= 0 for d in dims) else None


def tensor_shapes(model: onnx.ModelProto) -> dict[str, list[int]]:
    g = onnx.shape_inference.infer_shapes(model, data_prop=True).graph
    found = {v.name: _static_dims(v) for v in [*g.input, *g.value_info, *g.output]}
    return {k: v for k, v in found.items() if v is not None}


def _used_names(nodes) -> set[str]:
    """All tensor names read by these nodes, including inside If branches."""
    used = set()
    for n in nodes:
        used.update(i for i in n.input if i)
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                used |= _used_names(a.g.node) | {o.name for o in a.g.output}
    return used


def _prune(graph: onnx.GraphProto) -> None:
    """Drop nodes and weights that no graph output depends on."""
    needed = {o.name for o in graph.output}
    keep = []
    for n in reversed(graph.node):
        if needed.intersection(n.output):
            keep.append(n)
            needed |= _used_names([n])
    nodes = list(reversed(keep))
    inits = [i for i in graph.initializer if i.name in needed]
    del graph.node[:], graph.initializer[:], graph.value_info[:]
    graph.node.extend(nodes)
    graph.initializer.extend(inits)


def _evaluate(node: onnx.NodeProto, consts: dict, opsets) -> list[np.ndarray]:
    names = [i for i in dict.fromkeys(node.input) if i]
    ins = [helper.make_tensor_value_info(
        n, helper.np_dtype_to_tensor_dtype(consts[n].dtype), consts[n].shape) for n in names]
    outs = [helper.make_empty_tensor_value_info(o) for o in node.output]
    model = helper.make_model(helper.make_graph([node], "fold", ins, outs), opset_imports=opsets)
    return [np.asarray(v) for v in
            ReferenceEvaluator(model).run(None, {n: consts[n] for n in names})]


def _inline_branch(node: onnx.NodeProto, taken: bool) -> tuple[list, list]:
    """Nodes and weights of the If branch taken, writing straight to the If's outputs."""
    want = "then_branch" if taken else "else_branch"
    branch = next(a.g for a in node.attribute if a.name == want)
    prefix = f"{node.name or node.output[0]}/{want}/"
    local = {o for n in branch.node for o in n.output} | {i.name for i in branch.initializer}
    rename = {name: prefix + name for name in local}
    nodes = []
    for n in branch.node:
        if any(a.type == onnx.AttributeProto.GRAPH for a in n.attribute):
            raise ValueError(f"nested branches are not supported (in {node.name or node.output[0]})")
        c = _copy(n)
        c.input[:] = [rename.get(i, i) for i in n.input]
        c.output[:] = [rename.get(o, o) for o in n.output]
        nodes.append(c)
    for src, dst in zip(branch.output, node.output):
        nodes.append(helper.make_node("Identity", [rename.get(src.name, src.name)], [dst]))
    inits = []
    for i in branch.initializer:
        c = onnx.TensorProto()
        c.CopyFrom(i)
        c.name = rename[i.name]
        inits.append(c)
    return nodes, inits


def _fold_pass(model: onnx.ModelProto) -> bool:
    """One sweep over the graph; returns True if anything was folded."""
    graph, shapes = model.graph, tensor_shapes(model)
    consts = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    outputs = {o.name for o in graph.output}
    nodes, changed = [], False
    for n in graph.node:
        values = None
        if n.op_type == "Shape" and n.input[0] in shapes and not n.attribute:
            values = [np.array(shapes[n.input[0]], np.int64)]
        elif n.op_type == "If" and n.input[0] in consts:
            new, inits = _inline_branch(n, bool(consts[n.input[0]].item()))
            nodes.extend(new)
            graph.initializer.extend(inits)
            changed = True
            continue
        elif (n.op_type not in _NOT_FOLDED and not outputs.intersection(n.output)
              and all(i in consts for i in n.input if i)):
            values = _evaluate(n, consts, model.opset_import)
        if values is None:
            nodes.append(n)
            continue
        changed = True
        for name, value in zip(n.output, values):
            consts[name] = value
            graph.initializer.append(numpy_helper.from_array(value, name))
    nodes = [_copy(n) for n in nodes]
    del graph.node[:]
    graph.node.extend(nodes)
    return changed


def _copy(node: onnx.NodeProto) -> onnx.NodeProto:
    c = onnx.NodeProto()
    c.CopyFrom(node)
    return c


def _bypass_no_ops(model: onnx.ModelProto) -> None:
    """Remove Identity nodes and Casts to the type a tensor already has, except at graph outputs."""
    g = onnx.shape_inference.infer_shapes(model).graph
    types = {v.name: v.type.tensor_type.elem_type for v in [*g.input, *g.value_info]}
    types.update({i.name: i.data_type for i in g.initializer})
    outputs = {o.name for o in model.graph.output}
    source, nodes = {}, []
    for n in model.graph.node:
        c = _copy(n)
        c.input[:] = [source.get(i, i) for i in c.input]
        no_op = c.op_type == "Identity" or (
            c.op_type == "Cast"
            and types.get(n.input[0]) == next(a.i for a in c.attribute if a.name == "to"))
        if no_op and c.output[0] not in outputs:
            source[c.output[0]] = c.input[0]
        else:
            nodes.append(c)
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def fold_static_graph(model: onnx.ModelProto) -> onnx.ModelProto:
    """Copy of the model with all shape arithmetic and constant branches folded away."""
    weights = {i.name for i in model.graph.initializer}
    loose = [i.name for i in model.graph.input if i.name not in weights and _static_dims(i) is None]
    if loose:
        raise ValueError(f"inputs must have static shapes, these do not: {loose}")
    out = onnx.ModelProto()
    out.CopyFrom(model)
    while _fold_pass(out):
        _prune(out.graph)
    _bypass_no_ops(out)
    _prune(out.graph)
    shapes = tensor_shapes(out)
    for o in out.graph.output:
        if o.name in shapes:
            o.CopyFrom(helper.make_tensor_value_info(
                o.name, o.type.tensor_type.elem_type, shapes[o.name]))
    return out


def keep_outputs(model: onnx.ModelProto, names: list[str]) -> onnx.ModelProto:
    """Copy of the model with only these outputs, and only the nodes and weights they need."""
    by_name = {o.name: o for o in model.graph.output}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise ValueError(f"no such outputs: {missing}; the model has {sorted(by_name)}")
    out = onnx.ModelProto()
    out.CopyFrom(model)
    del out.graph.output[:]
    out.graph.output.extend(by_name[n] for n in names)
    _prune(out.graph)
    return out


def non_static_tensors(model: onnx.ModelProto) -> list[str]:
    """Names of node outputs whose shape cannot be worked out ahead of time."""
    shapes = tensor_shapes(model)
    return [o for n in model.graph.node for o in n.output if o and o not in shapes]
