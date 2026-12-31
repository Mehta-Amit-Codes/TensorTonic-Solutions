import math
import numpy as np

def shared_path_gradient_accumulation(leaves: list, operations: list, output_id: str) -> dict:
    """
    Returns a dictionary of reachable leaf IDs and their float gradients.
    """
    val = {l["id"]: float(l["value"]) for l in leaves}
    if output_id in val:                                  # output is a leaf: d out / d out = 1
        return {output_id: 1.0}
    ops = {o["id"]: o for o in operations}

    # iterative post-order DFS from the output: parents come before the operations that use them
    order = []
    seen = set()
    stack = [(output_id, False)]
    while stack:
        node, done = stack.pop()
        if done:
            order.append(node)
            continue
        if node in seen:
            continue
        seen.add(node)
        o = ops.get(node)
        if o is not None:
            stack.append((node, True))
            for p in o["parents"]:
                if p not in seen:
                    stack.append((p, False))

    # forward pass (reachable operations only)
    for nid in order:
        o = ops[nid]
        par = o["parents"]
        kind = o["op"]
        if kind == "add":
            val[nid] = val[par[0]] + val[par[1]]
        elif kind == "mul":
            val[nid] = val[par[0]] * val[par[1]]
        else:                                             # tanh
            val[nid] = math.tanh(val[par[0]])

    # backward pass: consumers are processed before their parents (reverse of the post-order)
    grad = {output_id: 1.0}
    get = grad.get
    for nid in reversed(order):
        g = get(nid, 0.0)
        o = ops[nid]
        par = o["parents"]
        kind = o["op"]
        if kind == "add":
            for p in par:                                 # each use adds g, so a repeated parent gets it once per use
                grad[p] = get(p, 0.0) + g
        elif kind == "mul":
            a, b = par[0], par[1]
            grad[a] = get(a, 0.0) + g * val[b]            # if a == b both lines hit the same key: 2 * g * a
            grad[b] = get(b, 0.0) + g * val[a]
        else:
            p = par[0]
            y = val[nid]
            grad[p] = get(p, 0.0) + g * (1.0 - y * y)     # tanh'(a) = 1 - y^2

    return {l["id"]: float(grad.get(l["id"], 0.0)) for l in leaves if l["id"] in seen}