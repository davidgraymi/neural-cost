"""JAX adapter: dense, conv, elementwise, indexing and control-flow jaxpr primitives."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from statistics import median
from time import perf_counter_ns
from typing import Any

from ..coverage import Coverage
from ..operations import Operation, OperationKind, numel
from ..profiler import Measurement
from ..xspace import warn_no_device_time as _warn_no_device_time
from ._errors import annotate_trace_error
from .base import FrameworkAdapter

# Primitives that only change layout or precision: a parameter stays a parameter.
_PASSTHROUGH_PRIMITIVES = frozenset(
    {
        "transpose",
        "reshape",
        "convert_element_type",
        "squeeze",
        "expand_dims",
        "copy",
        "broadcast_in_dim",
        "stop_gradient",
    }
)

_ELEMENTWISE_PRIMITIVES = frozenset(
    {
        "add",
        "mul",
        "max",
        "exp",
        "tanh",
        "logistic",
        "sub",
        "neg",
        "sin",
        "cos",
        "rsqrt",
        "integer_pow",
        "abs",
        "log",
        "sqrt",
        "reduce_sum",
        "reduce_max",
        "div",
        "erf",
        "erfc",
        "min",
        "pow",
        "square",
        # Comparisons, selection and integer/bit ops common in RL environments.
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "and",
        "or",
        "not",
        "xor",
        "select_n",
        "clamp",
        "sign",
        "floor",
        "ceil",
        "round",
        "rem",
        "exp2",
        "log1p",
        "expm1",
        "is_finite",
        "atan2",
        "shift_left",
        "shift_right_logical",
        "shift_right_arithmetic",
        "population_count",
        "reduce_min",
        "reduce_prod",
        "reduce_and",
        "reduce_or",
        "argmax",
        "argmin",
        "cumsum",
        "cumprod",
        "cummax",
        "cummin",
        "iota",
    }
)

_REDUCTION_PRIMITIVES = frozenset(
    {
        "reduce_sum",
        "reduce_max",
        "reduce_min",
        "reduce_prod",
        "reduce_and",
        "reduce_or",
        "argmax",
        "argmin",
    }
)

# Fused scaled-dot-product attention primitives that backends substitute for
# jax.nn.dot_product_attention; inputs are (q, k, v, ...) in (B, H, T, D).
_FUSED_ATTENTION_PRIMITIVES = frozenset({"mps.sdpa"})

# Pure data movement: read the inputs, write the output, no arithmetic.
_DATA_MOVEMENT_PRIMITIVES = frozenset({"concatenate", "pad", "rev"})

# In-place indexed updates whose ``update_jaxpr`` combines old and new values.
_COMBINING_SCATTERS = frozenset(
    {
        "scatter-add",
        "scatter_add",
        "scatter-mul",
        "scatter_mul",
        "scatter-min",
        "scatter_min",
        "scatter-max",
        "scatter_max",
    }
)


def _dot_general_flops(lhs: tuple[int, ...], rhs: tuple[int, ...], dimension_numbers: Any) -> int:
    """Exact FLOPs of a general tensor contraction.

    MACs = batch × lhs_free × rhs_free × contract = |lhs| · |rhs| / (batch · contract).
    """
    (lhs_contract, _rhs_contract), (lhs_batch, _rhs_batch) = dimension_numbers
    shared = 1
    for axis in (*lhs_contract, *lhs_batch):
        shared *= lhs[axis]
    return 2 * (numel(lhs) * numel(rhs)) // shared if shared else 0


def _contraction(
    lhs: tuple[int, ...], rhs: tuple[int, ...], dimension_numbers: Any
) -> tuple[int, int, int, int]:
    """``(batch, lhs free, rhs free, contracted)`` element counts of a ``dot_general``."""
    (lhs_contract, _), (lhs_batch, _) = dimension_numbers
    batch = math.prod(lhs[axis] for axis in lhs_batch)
    contract = math.prod(lhs[axis] for axis in lhs_contract)
    shared = batch * contract or 1
    return batch, numel(lhs) // shared, numel(rhs) // shared, contract


def _sub_jaxprs(equation: Any) -> list[tuple[Any, int]]:
    """Return ``(jaxpr, outer_invar_offset)`` pairs for higher-order primitives."""
    params = equation.params
    name = equation.primitive.name
    if name == "while":
        body = params["body_jaxpr"]
        return [(body, int(params.get("cond_nconsts", 0)))]
    if name == "cond":
        return [(branch, 1) for branch in params["branches"]]
    found = []
    for key in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        if key in params and params[key] is not None:
            found.append((params[key], 0))
            break
    return found


def _join_scope(prefix: str, name: str) -> str:
    """Join name-scope paths, skipping empty parts (``jax.named_scope``, Flax module names)."""
    return "/".join(part for part in (prefix, name) if part)


def _is_literal(var: Any) -> bool:
    return type(var).__name__ == "Literal" and hasattr(var, "val")


def _literal_int(var: Any) -> int | None:
    if not _is_literal(var):
        return None
    try:
        return int(var.val)
    except (TypeError, ValueError):
        return None


def _infer_while_trip_count(equation: Any) -> int | None:
    """Infer the trip count of ``while i < N: i += step`` with literal ``i0``, ``N``, ``step``.

    Matches the pattern ``lax.while_loop`` produces for counted loops: the
    condition is a single ``lt`` of a carry against a literal bound, the
    carry starts from a literal, and the body adds a literal step to it.
    Returns ``None`` for anything else (data-dependent loops).
    """
    params = equation.params
    cond = _as_jaxpr(params["cond_jaxpr"])
    body = _as_jaxpr(params["body_jaxpr"])
    cond_nconsts = int(params.get("cond_nconsts", 0))
    body_nconsts = int(params.get("body_nconsts", 0))
    if len(cond.eqns) != 1 or cond.eqns[0].primitive.name != "lt":
        return None
    counter, bound_var = cond.eqns[0].invars
    bound = _literal_int(bound_var)
    carry = list(cond.invars)[cond_nconsts:]
    if bound is None or counter not in carry:
        return None
    position = carry.index(counter)
    init = list(equation.invars)[cond_nconsts + body_nconsts :]
    start = _literal_int(init[position]) if position < len(init) else None
    if start is None:
        return None
    body_counter = list(body.invars)[body_nconsts + position]
    body_out = list(body.outvars)[position]
    for body_eqn in body.eqns:
        if body_eqn.outvars and body_eqn.outvars[0] is body_out:
            if body_eqn.primitive.name != "add" or len(body_eqn.invars) != 2:
                return None
            left, right = body_eqn.invars
            other = right if left is body_counter else left if right is body_counter else None
            step = _literal_int(other) if other is not None else None
            if step is None or step <= 0:
                return None
            return max(0, math.ceil((bound - start) / step))
    return None


def _aval_bytes(var: Any) -> int:
    aval = getattr(var, "aval", None)
    if aval is None or not hasattr(aval, "shape"):
        return 0
    return numel(tuple(int(d) for d in aval.shape)) * int(aval.dtype.itemsize)


def _as_jaxpr(value: Any) -> Any:
    return getattr(value, "jaxpr", value)


# Higher-order primitives whose bodies repeat or branch: fusion never crosses them.
# Other calls (``jit``, ``custom_jvp_call``, ``remat``) are inlined.
_LOOPS_AND_BRANCHES = frozenset({"scan", "while", "cond"})

_BIAS_PRODUCERS = frozenset({"matmul", "conv", "conv2d"})


@dataclass(slots=True)
class _Leaf:
    """One translated equation, with the dataflow needed to fuse it with its neighbours.

    ``inputs`` and ``output`` are value keys: layout-only primitives and inlined
    ``jit`` calls map their outputs to the key of the value they forward.
    """

    op: Operation
    primitive: str
    inputs: tuple[int, ...]
    params: frozenset[int]
    output: int
    scope: str
    # ``dot_general`` only: (batch, lhs free, rhs free, contracted) element counts.
    contraction: tuple[int, int, int, int] | None = None


def _shape_bytes(entry: tuple[tuple[int, ...], int]) -> int:
    shape, itemsize = entry
    return numel(shape) * itemsize


def _repeat(op: Operation) -> int:
    value = op.attrs.get("repeat", 1)
    return int(value) if isinstance(value, int | float) else 1


def _common_scope(left: str, right: str) -> str | None:
    """The enclosing scope of two related scopes, or ``None`` for sibling scopes."""
    if left == right or right.startswith(left + "/") or not left:
        return left
    if left.startswith(right + "/") or not right:
        return right
    return None


def _fuse(
    records: list[_Leaf | None],
    shapes: dict[int, tuple[tuple[int, ...], int]],
    escaped: set[int],
) -> list[Operation]:
    """Merge elementwise chains into one operation each, as XLA's loop fusion does.

    A jaxpr spells LayerNorm, GELU or softmax as a dozen elementwise
    primitives.  Costing each one separately counts a full read and write of
    the tensor per primitive, where XLA (and the PyTorch and TensorFlow
    adapters, which see one module or layer) count one.  So:

    * A bias ``add`` straight after a matmul or convolution with a parameter
      weight is folded into that operation, as ``nn.Linear`` counts its bias.
    * Consecutive elementwise primitives connected by dataflow, with the same
      repeat count and in related name scopes, become one ``elementwise``
      operation that reads each outside input once and writes its result.
      A chain is cut after any value that is also used outside it, so every
      fused operation writes exactly one tensor.

    ``None`` entries in ``records`` mark loop and branch boundaries.
    """
    uses: dict[int, list[int]] = {}
    for position, leaf in enumerate(records):
        if leaf is not None:
            for key in dict.fromkeys(leaf.inputs):
                uses.setdefault(key, []).append(position)

    def fusible(leaf: _Leaf | None) -> bool:
        return (
            leaf is not None
            and leaf.op.kind == "elementwise"
            and leaf.primitive in _ELEMENTWISE_PRIMITIVES
        )

    ops: list[Operation | None] = [leaf.op if leaf else None for leaf in records]

    # 1. Fold ``matmul + bias`` into the matmul.
    for position, leaf in enumerate(records[:-1]):
        bias = records[position + 1]
        if (
            leaf is None
            or bias is None
            or leaf.op.kind not in _BIAS_PRODUCERS
            or "parameter_id" not in leaf.op.attrs
            or bias.primitive != "add"
            or bias.op.output != leaf.op.output
            or _repeat(bias.op) != _repeat(leaf.op)
            or leaf.output in escaped
            or uses.get(leaf.output) != [position + 1]
        ):
            continue
        others = [key for key in bias.inputs if key != leaf.output]
        if len(others) != 1 or others[0] not in bias.params or others[0] not in shapes:
            continue
        attrs = dict(leaf.op.attrs)
        weight_bytes = numel(leaf.op.inputs[1]) * leaf.op.dtype_bytes
        declared = attrs.get("parameter_bytes", weight_bytes)
        declared = int(declared) if isinstance(declared, int | float) else weight_bytes
        attrs["parameter_bytes"] = max(declared, weight_bytes) + _shape_bytes(shapes[others[0]])
        ops[position] = replace(leaf.op, attrs=attrs)
        ops[position + 1] = None
        records[position + 1] = None  # its output is now an outside input
        escaped.add(bias.output)

    # 2. Group connected elementwise chains.
    runs: list[list[int]] = []
    run: list[int] = []
    touched: set[int] = set()  # values the run computes or reads, except parameters
    scope = ""
    for position, leaf in enumerate(records):
        if leaf is None or not fusible(leaf):
            run = []
            continue
        joined = None
        if run:
            first = records[run[0]]
            assert first is not None
            if _repeat(first.op) == _repeat(leaf.op) and touched.intersection(leaf.inputs):
                joined = _common_scope(scope, leaf.scope)
        if joined is None:
            run = [position]
            runs.append(run)
            touched = set()
            scope = leaf.scope
        else:
            run.append(position)
            scope = joined
        touched.add(leaf.output)
        touched.update(key for key in leaf.inputs if key not in leaf.params)

    members: dict[int, list[int]] = {}
    for run in runs:
        if len(run) < 2:
            continue
        index_in_run = {position: i for i, position in enumerate(run)}
        last_use: list[int | None] = []
        for position in run:
            leaf = records[position]
            assert leaf is not None
            users = uses.get(leaf.output, [])
            if leaf.output in escaped or any(user not in index_in_run for user in users):
                last_use.append(None)  # also read outside the run
            else:
                last_use.append(max((index_in_run[user] for user in users), default=0))
        start = 0
        while start < len(run):
            end = start
            cursor = start
            valid = True
            while cursor <= end:
                reach = last_use[cursor]
                if reach is None:
                    if cursor != end:
                        valid = False  # an inner value escapes: leave this piece unfused
                    break
                end = max(end, reach)
                cursor += 1
            piece = run[start : end + 1]
            if valid and len(piece) > 1:
                leaves = [leaf for p in piece if (leaf := records[p]) is not None]
                ops[piece[0]] = _fused_operation(leaves, shapes)
                for p in piece[1:]:
                    ops[p] = None
                members[piece[0]] = piece
            start = end + 1

    _collapse_attention(records, ops, members, uses, escaped, shapes)
    return [op for op in ops if op is not None]


def _collapse_attention(
    records: list[_Leaf | None],
    ops: list[Operation | None],
    members: dict[int, list[int]],
    uses: dict[int, list[int]],
    escaped: set[int],
    shapes: dict[int, tuple[tuple[int, ...], int]],
) -> None:
    """Replace ``scores = q·kᵀ; p = softmax(scores); p·v`` with one ``attention`` op.

    ``jax.nn.dot_product_attention`` (with the XLA implementation) and
    hand-written attention spell the score matrix out, so it would be counted
    as written and read twice, where the PyTorch and TensorFlow adapters
    count one fused attention kernel.  The score and probability tensors must
    feed only the softmax and the second product, neither product may have a
    parameter operand, and the softmax must contain an ``exp``.
    """
    producers = {leaf.output: p for p, leaf in enumerate(records) if leaf is not None}
    piece_of = {p: first for first, piece in members.items() for p in piece}

    def matmul_at(position: int) -> _Leaf | None:
        leaf = records[position]
        op = ops[position]
        if (
            leaf is None
            or op is None
            or leaf.contraction is None
            or "parameter_id" in op.attrs
            or op.kind != "matmul"
        ):
            return None
        return leaf

    for first, piece in members.items():
        # Fused pieces hold translated leaves only (``_fuse`` builds them from runs).
        softmax = [leaf for p in piece if (leaf := records[p]) is not None]
        if not any(leaf.primitive == "exp" for leaf in softmax):
            continue
        result = softmax[-1].output
        consumers = uses.get(result, [])
        if result in escaped or len(consumers) != 1:
            continue
        produced = {leaf.output for leaf in softmax}
        outside = [
            key
            for key in dict.fromkeys(key for leaf in softmax for key in leaf.inputs)
            if key not in produced and not any(key in leaf.params for leaf in softmax)
        ]
        score_sources = [producers[key] for key in outside if key in producers]
        candidates = [p for p in score_sources if matmul_at(p) is not None]
        if len(candidates) != 1:
            continue
        a_pos, b_pos = candidates[0], consumers[0]
        scores_leaf, values_leaf = matmul_at(a_pos), matmul_at(b_pos)
        if values_leaf is None:  # e.g. the probabilities multiply a weight
            continue
        assert scores_leaf is not None  # a candidate
        scores = scores_leaf.output
        if scores in escaped or any(piece_of.get(user) != first for user in uses.get(scores, [])):
            continue
        assert scores_leaf.contraction is not None and values_leaf.contraction is not None
        batch, q_len, kv_len, head_dim = scores_leaf.contraction
        v_batch, _, _, v_contract = values_leaf.contraction
        repeat = _repeat(scores_leaf.op)
        if (
            v_contract != kv_len
            or v_batch != batch
            or _repeat(values_leaf.op) != repeat
            or len(values_leaf.inputs) != 2
        ):
            continue
        value_key = next(key for key in values_leaf.inputs if key != result)
        value_dim = numel(values_leaf.op.output) // (batch * q_len) if batch * q_len else 0
        q_shape, k_shape = scores_leaf.op.inputs
        lead = q_shape[0] if q_shape and batch % q_shape[0] == 0 else 1
        if value_dim <= 0 or value_dim * batch * q_len != numel(values_leaf.op.output):
            continue  # pragma: no cover - p·v has (batch, q_len) leading by construction
        heads = batch // lead
        attrs: dict[str, Any] = {
            "num_heads": heads,
            "seq_len": q_len,
            "kv_len": kv_len,
            "head_dim": head_dim,
            "include_projections": 0,
        }
        if repeat > 1:
            attrs["repeat"] = repeat
        # dot_general operands are never literals, so the shapes align with the keys.
        value_shape = values_leaf.op.inputs[values_leaf.inputs.index(value_key)]
        extra = [shapes[key][0] for key in outside if key != scores]  # e.g. a mask
        scope = _common_scope(scores_leaf.scope, values_leaf.scope) or ""
        for leaf in softmax:
            scope = _common_scope(scope, leaf.scope) or ""
        index = scores_leaf.op.name.rpartition("_")[2]
        ops[b_pos] = Operation(
            _join_scope(scope, f"attention_{index}"),
            "attention",
            (q_shape, k_shape, value_shape, *extra),
            (lead, heads, q_len, value_dim),
            values_leaf.op.dtype_bytes,
            attrs,
        )
        ops[a_pos] = ops[first] = None


def _fused_operation(
    leaves: list[_Leaf], shapes: dict[int, tuple[tuple[int, ...], int]]
) -> Operation:
    """One ``elementwise`` operation for a fused chain of elementwise primitives."""
    from ..estimate import estimate_operation

    produced = {leaf.output for leaf in leaves}
    outside = [
        key
        for key in dict.fromkeys(key for leaf in leaves for key in leaf.inputs)
        if key not in produced and key in shapes
    ]
    last = leaves[-1].op
    repeat = _repeat(last)
    flops = sum(estimate_operation(leaf.op).flops for leaf in leaves) // repeat
    attrs: dict[str, Any] = {
        "flops_per_element": flops / numel(last.output),
        "fused_ops": len(leaves),
    }
    if repeat > 1:
        attrs["repeat"] = repeat
    params = [key for key in outside if any(key in leaf.params for leaf in leaves)]
    if params:
        attrs["parameter_id"] = next(
            leaf.op.attrs["parameter_id"] for leaf in leaves if "parameter_id" in leaf.op.attrs
        )
        attrs["parameter_bytes"] = sum(_shape_bytes(shapes[key]) for key in params)
    # Inputs are expressed in the result's element size, so mixed-precision
    # inputs keep their byte count.
    inputs = []
    for key in outside:
        size = _shape_bytes(shapes[key])
        shape = (
            shapes[key][0]
            if shapes[key][1] == last.dtype_bytes
            else (max(1, -(-size // last.dtype_bytes)),)
        )
        inputs.append(shape)
    scope = leaves[0].scope
    for leaf in leaves[1:]:
        scope = _common_scope(scope, leaf.scope) or ""
    first_index = leaves[0].op.name.rpartition("_")[2]
    name = _join_scope(scope, f"fusion_{first_index}")
    return Operation(name, "elementwise", tuple(inputs), last.output, last.dtype_bytes, attrs)


def _import_jax() -> Any:
    try:
        import jax
    except ImportError as error:  # pragma: no cover - optional package
        raise ImportError("Install neural-cost[jax] to use JaxAdapter") from error
    return jax


# (platform, device string, quick) -> HardwareCalibration, filled by calibrate().
_CALIBRATION_CACHE: dict[tuple[Any, str, bool], Any] = {}


def _measure_calibration(jax: Any, device: Any, quick: bool) -> Any:
    """Run the dispatch, matmul and streaming microbenchmarks on ``device``."""
    import jax.numpy as jnp

    from ..attribution import HardwareCalibration

    def on_device(value: Any) -> Any:
        return jax.device_put(value, device)

    key = jax.random.key(0)

    def materialized(shape: tuple[int, ...]) -> Any:
        # Random data, not jnp.ones: backends such as jax-mps (MLX) keep
        # constant-filled arrays as broadcast scalars, so a streaming probe on
        # them reads 4 bytes and reports roughly twice the real bandwidth.
        return on_device(jax.random.uniform(key, shape, dtype=jnp.float32))

    def best_time(fn: Any, *args: Any, trials: int = 7) -> float:
        fn(*args).block_until_ready()
        best = float("inf")
        for _ in range(trials):
            start = perf_counter_ns()
            fn(*args).block_until_ready()
            best = min(best, (perf_counter_ns() - start) / 1e9)
        return best

    tiny = on_device(jnp.zeros(1))
    add_one = jax.jit(lambda x: x + 1)
    n_calls = 500
    add_one(tiny).block_until_ready()
    best_loop = float("inf")
    for _ in range(3):
        start = perf_counter_ns()
        value = tiny
        for _ in range(n_calls):
            value = add_one(value)
        value.block_until_ready()
        best_loop = min(best_loop, (perf_counter_ns() - start) / 1e9)
    dispatch = best_loop / n_calls
    sync_latency = max(0.0, best_time(add_one, tiny, trials=20) - dispatch)

    def kernel_time(seconds: float) -> float:
        # Each probe is one jitted call: remove the per-call cost the model adds.
        return max(seconds - dispatch - sync_latency, 0.01 * seconds)

    matmul = jax.jit(jnp.matmul)
    flops_curve = []
    for n in (64, 256, 1024) if quick else (32, 64, 128, 256, 512, 1024, 2048, 4096):
        a = materialized((n, n))
        flops_curve.append((2.0 * n**3, 2.0 * n**3 / kernel_time(best_time(matmul, a, a))))

    bump = jax.jit(lambda x: x + 1.0)
    mib = 1024 * 1024
    bandwidth_curve = []
    for size in (
        (mib // 16, 4 * mib, 64 * mib)
        if quick
        else (mib // 16, mib // 4, mib, 4 * mib, 16 * mib, 64 * mib, 256 * mib)
    ):
        x = materialized((size // 4,))
        bandwidth_curve.append((2.0 * size, 2.0 * size / kernel_time(best_time(bump, x))))

    platform = getattr(device, "platform", "unknown")
    return HardwareCalibration(
        achievable_flops=max(rate for _, rate in flops_curve),
        achievable_bandwidth=bandwidth_curve[-1][1],
        dispatch_seconds=dispatch,
        call_overhead_seconds=sync_latency,
        source=f"jax microbenchmarks ({platform}, jit)",
        flops_curve=tuple(flops_curve),
        bandwidth_curve=tuple(bandwidth_curve),
    )


class JaxAdapter(FrameworkAdapter):
    """Trace a JAX function and translate common primitives to operations.

    The tracer recurses into higher-order primitives (``jit``/``pjit``,
    ``scan``, ``while``, ``cond``, ``custom_jvp_call``, ``remat``) so models
    built from ``lax.scan`` or nested ``jax.jit`` calls are fully counted.
    ``scan`` bodies are multiplied by their static length.  ``while`` bodies
    use, in order of precedence: ``trip_counts[k]`` for the ``k``-th while
    loop in trace order (0-based), a trip count inferred from a counted
    ``i < N`` loop with literal bounds, ``default_trip_count``, or 1 with a
    warning.  The resolved counts are recorded in ``while_trip_counts``.
    For ``cond`` the most expensive branch is used as a conservative estimate.

    Indexing primitives are modeled by the elements they touch: ``gather``,
    ``dynamic_slice`` and ``slice`` become ``gather`` operations; ``scatter``
    (``-add``/``-mul``/``-min``/``-max``) and ``dynamic_update_slice`` become
    in-place ``scatter`` operations.

    ``parameter_argnums`` selects which positional arguments hold weights.
    By default every argument after the first is treated as a parameter,
    together with any arrays closed over by the traced function.

    By default (``fuse_elementwise=True``) traffic is counted at the
    granularity of the PyTorch and TensorFlow adapters: connected chains of
    elementwise primitives (LayerNorm, GELU, softmax) become one operation, a
    bias ``add`` is folded into the matmul or convolution before it (its FLOPs
    are dropped, as for ``nn.Linear``), and ``q·kᵀ → softmax → ·v`` becomes
    one ``attention`` operation.  ``fuse_elementwise=False`` keeps one
    operation per primitive.

    On accelerators ``benchmark`` runs a second, separate pass under
    ``jax.profiler`` to report device busy time; ``trace_device_time=False``
    skips it.

    Args:
        parameter_argnums: Positional arguments that hold weights. Defaults to
            every argument after the first.
        trip_counts: Trip counts for ``while`` loops, keyed by their 0-based
            position in trace order.
        default_trip_count: Trip count for ``while`` loops that have no entry
            in ``trip_counts`` and no inferable count.
        trace_device_time: Run the profiled pass for device busy time on
            accelerators.
        fuse_elementwise: Count traffic at the granularity of the other
            adapters, as described above.
    """

    name = "jax"

    def __init__(
        self,
        parameter_argnums: Sequence[int] | None = None,
        *,
        trip_counts: Mapping[int, int] | None = None,
        default_trip_count: int | None = None,
        trace_device_time: bool = True,
        fuse_elementwise: bool = True,
    ) -> None:
        self.trace_device_time = trace_device_time
        self.fuse_elementwise = fuse_elementwise
        self.parameter_argnums = tuple(parameter_argnums) if parameter_argnums is not None else None
        self.trip_counts = dict(trip_counts or {})
        if any(count < 0 for count in self.trip_counts.values()):
            raise ValueError(
                f"trip_counts must be non-negative iteration counts, got {dict(self.trip_counts)}"
            )
        if default_trip_count is not None and default_trip_count < 0:
            raise ValueError(
                f"default_trip_count must be a non-negative iteration count, got {default_trip_count}"
            )
        self.default_trip_count = default_trip_count
        self.warnings: list[str] = []
        self.while_trip_counts: list[tuple[int, str]] = []
        self.coverage: Coverage | None = None

    def operations(self, model: Any, example_inputs: Sequence[Any]) -> Sequence[Operation]:
        """Trace ``model`` on ``example_inputs`` and return its portable operations."""
        try:
            import jax
        except ImportError as error:  # pragma: no cover - optional package
            raise ImportError("Install neural-cost[jax] to use JaxAdapter") from error
        try:
            closed = jax.make_jaxpr(model)(*example_inputs)
        except Exception as error:
            hint = None
            if "Concretization" in type(error).__name__ or "Tracer" in type(error).__name__:
                hint = (
                    "Python control flow on a traced value cannot be traced: use "
                    "jax.lax.cond / jax.lax.while_loop, or bind configuration arguments "
                    "with functools.partial so only arrays are passed as inputs."
                )
            annotate_trace_error(error, "jax", model, example_inputs, hint=hint)
            raise
        jaxpr = closed.jaxpr
        self.warnings = []
        self.while_trip_counts = []
        self._modeled = self._free = self._unmodeled_bytes = 0
        self._unmodeled: list[str] = []

        # Flattened invars follow the pytree leaves of each positional argument.
        leaf_counts = [len(jax.tree.leaves(arg)) for arg in example_inputs]
        argnums = (
            self.parameter_argnums
            if self.parameter_argnums is not None
            else tuple(range(1, len(example_inputs)))
        )
        # id(var) -> (parameter_id, parameter_bytes of the original array).  Layout
        # ops propagate the entry so ``x @ w.T`` or a broadcast bias still resolves.
        param_vars: dict[int, tuple[int, int]] = {}
        cursor = 0
        for position, count in enumerate(leaf_counts):
            for var in jaxpr.invars[cursor : cursor + count]:
                if position in argnums:
                    param_vars[id(var)] = (id(var), _aval_bytes(var))
            cursor += count
        # Closed-over arrays are keyed by the array object itself, so a weight
        # captured by several nested ``jit`` functions is still counted once.
        for var, value in zip(jaxpr.constvars, closed.consts, strict=False):
            param_vars[id(var)] = (id(value), _aval_bytes(var))

        records: list[_Leaf | None] = []
        self._alias: dict[int, int] = {}
        self._shapes: dict[int, tuple[tuple[int, ...], int]] = {}
        self._escaped: set[int] = set()
        counter = [0]
        self._walk(jaxpr, param_vars, 1, records, counter)
        self._escape(jaxpr.outvars)
        self.coverage = Coverage.from_counts(
            self._modeled, self._free, self._unmodeled, self._unmodeled_bytes
        )
        if not self.fuse_elementwise:
            return [leaf.op for leaf in records if leaf is not None]
        return _fuse(records, self._shapes, self._escaped)

    def _key(self, var: Any) -> int:
        """The value ``var`` holds, following layout-only ops and inlined calls."""
        key = self._alias.get(id(var))
        if key is None:
            key = id(var)
            aval = getattr(var, "aval", None)
            if key not in self._shapes and aval is not None and hasattr(aval, "shape"):
                shape = tuple(int(d) for d in aval.shape)
                self._shapes[key] = (shape, int(aval.dtype.itemsize))
        return key

    def _keys(self, variables: Sequence[Any]) -> list[int]:
        return [self._key(var) for var in variables if not _is_literal(var)]

    def _escape(self, variables: Sequence[Any]) -> None:
        """Mark values read by something fusion cannot see into."""
        self._escaped.update(self._keys(variables))

    def _walk(
        self,
        jaxpr: Any,
        param_vars: dict[int, tuple[int, int]],
        repeat: int,
        records: list[_Leaf | None],
        counter: list[int],
        scope: str = "",
    ) -> None:
        for equation in jaxpr.eqns:
            counter[0] += 1
            index = counter[0]
            primitive = equation.primitive.name
            eqn_scope = _join_scope(scope, str(getattr(equation.source_info, "name_stack", "")))
            subs = _sub_jaxprs(equation)
            if subs:
                inline = primitive not in _LOOPS_AND_BRANCHES
                inner_repeat = repeat
                if primitive == "scan":
                    inner_repeat = repeat * int(equation.params.get("length", 1))
                elif primitive == "while":
                    inner_repeat = repeat * self._while_trip_count(equation, index)
                    if inner_repeat == 0:
                        continue
                if not inline:
                    self._escape(equation.invars)
                branch_results: list[list[_Leaf | None]] = []
                for sub, offset in subs:
                    inner = _as_jaxpr(sub)
                    inner_params: dict[int, tuple[int, int]] = {}
                    outer_vars = list(equation.invars)[offset:]
                    for inner_var, outer_var in zip(inner.invars, outer_vars, strict=False):
                        if id(outer_var) in param_vars:
                            inner_params[id(inner_var)] = param_vars[id(outer_var)]
                        if inline and not _is_literal(outer_var):
                            self._alias[id(inner_var)] = self._key(outer_var)
                    consts = getattr(sub, "consts", ())
                    for position, const in enumerate(getattr(inner, "constvars", ())):
                        key = id(consts[position]) if position < len(consts) else id(const)
                        inner_params[id(const)] = (key, _aval_bytes(const))
                    collected: list[_Leaf | None] = []
                    inner_scope = eqn_scope
                    if primitive in {"pjit", "jit", "closed_call", "core_call"}:
                        inner_scope = _join_scope(eqn_scope, str(equation.params.get("name", "")))
                    self._walk(inner, inner_params, inner_repeat, collected, counter, inner_scope)
                    if inline:
                        for outer_out, inner_out in zip(
                            equation.outvars, inner.outvars, strict=False
                        ):
                            if not _is_literal(inner_out):
                                self._alias[id(outer_out)] = self._key(inner_out)
                    else:
                        self._escape(inner.outvars)
                    branch_results.append(collected)
                if primitive == "cond" and branch_results:
                    from ..estimate import estimate_operations

                    def cost(leaves: list[_Leaf | None]) -> tuple[int, int]:
                        total = estimate_operations(leaf.op for leaf in leaves if leaf)
                        return total.flops, total.total_bytes

                    branch_results = [max(branch_results, key=cost)]
                for collected in branch_results:
                    if not inline:
                        records.append(None)
                    records.extend(collected)
                    if not inline:
                        records.append(None)
                continue

            created: list[Operation] = []
            outcome = self._translate(equation, index, param_vars, repeat, created)
            if outcome == "free":
                self._free += 1
                if primitive not in _PASSTHROUGH_PRIMITIVES:
                    self._escape(equation.invars)
            elif created:
                self._modeled += 1
                inputs = [var for var in equation.invars if not _is_literal(var)]
                contraction = None
                if primitive == "dot_general" and len(created[0].inputs) == 2:
                    contraction = _contraction(
                        *created[0].inputs, equation.params["dimension_numbers"]
                    )
                for op in created:
                    if eqn_scope:
                        op = replace(op, name=f"{eqn_scope}/{op.name}")
                    records.append(
                        _Leaf(
                            op,
                            primitive,
                            tuple(self._key(var) for var in inputs),
                            frozenset(self._key(var) for var in inputs if id(var) in param_vars),
                            self._key(equation.outvars[0]),
                            eqn_scope,
                            contraction,
                        )
                    )
                for extra in equation.outvars[1:]:
                    self._escape([extra])  # only the first result is modeled
            else:
                self._escape(equation.invars)
                self._unmodeled.append(primitive)
                self._unmodeled_bytes += repeat * sum(_aval_bytes(v) for v in equation.outvars)

    def _translate(
        self,
        equation: Any,
        index: int,
        param_vars: dict[int, tuple[int, int]],
        repeat: int,
        operations: list[Operation],
    ) -> str | None:
        """Append operations for one leaf equation; return ``"free"`` for zero-cost ones."""
        primitive = equation.primitive.name
        if primitive in _PASSTHROUGH_PRIMITIVES and equation.invars:
            source = equation.invars[0]
            if id(source) in param_vars:
                for out in equation.outvars:
                    param_vars[id(out)] = param_vars[id(source)]
            if not _is_literal(source):
                for out in equation.outvars:
                    self._alias[id(out)] = self._key(source)
            return "free"

        in_avals = [value.aval for value in equation.invars if hasattr(value, "aval")]
        out_avals = [value.aval for value in equation.outvars if hasattr(value, "aval")]
        if not out_avals or not hasattr(out_avals[0], "shape"):
            return "free"
        input_shapes = tuple(
            tuple(int(d) for d in aval.shape) for aval in in_avals if hasattr(aval, "shape")
        )
        output_shape = tuple(int(d) for d in out_avals[0].shape)
        if any(d <= 0 for shape in (*input_shapes, output_shape) for d in shape):
            return "free"
        dtype_bytes = int(out_avals[0].dtype.itemsize)
        base_attrs: dict[str, Any] = {"repeat": repeat} if repeat > 1 else {}

        if primitive == "dot_general" and len(input_shapes) == 2:
            attrs = dict(base_attrs)
            attrs["flops"] = _dot_general_flops(
                input_shapes[0], input_shapes[1], equation.params["dimension_numbers"]
            )
            for position in (1, 0):
                entry = param_vars.get(id(equation.invars[position]))
                if entry is not None:
                    attrs["parameter_id"], attrs["parameter_bytes"] = entry
                    break
            operations.append(
                Operation(f"dot_{index}", "matmul", input_shapes, output_shape, dtype_bytes, attrs)
            )
        elif primitive == "conv_general_dilated" and len(input_shapes) == 2:
            lhs, rhs = input_shapes
            if not 3 <= len(lhs) <= 5 or len(rhs) != len(lhs) or len(output_shape) != len(lhs):
                return None
            # ``lax.conv_general_dilated`` always records explicit dimension numbers.
            numbers = equation.params["dimension_numbers"]
            lhs = tuple(lhs[i] for i in numbers.lhs_spec)
            rhs = tuple(rhs[i] for i in numbers.rhs_spec)
            out = tuple(output_shape[i] for i in numbers.out_spec)
            attrs = dict(base_attrs)
            attrs["groups"] = int(equation.params.get("feature_group_count", 1))
            # ``lax.conv_transpose`` dilates the input with zeros; multiplying
            # those zeros is not useful work, so model it as a transposed conv.
            lhs_dilation = equation.params.get("lhs_dilation") or ()
            transposed = any(int(step) > 1 for step in lhs_dilation)
            if transposed:
                attrs["transposed"] = True
            entry = param_vars.get(id(equation.invars[1]))
            if entry is not None:
                attrs["parameter_id"], attrs["parameter_bytes"] = entry
            kind: OperationKind = "conv2d" if len(lhs) == 4 and not transposed else "conv"
            operations.append(Operation(f"conv_{index}", kind, (lhs, rhs), out, dtype_bytes, attrs))
        elif primitive in {"gather", "dynamic_slice", "slice"}:
            operand = input_shapes[0] if input_shapes else output_shape
            indices = input_shapes[1] if primitive == "gather" and len(input_shapes) > 1 else ()
            attrs = dict(base_attrs)
            attrs["index_bytes"] = sum(_aval_bytes(var) for var in equation.invars[1:])
            operations.append(
                Operation(
                    f"{primitive}_{index}",
                    "gather",
                    (operand, indices or (1,)),
                    output_shape,
                    dtype_bytes,
                    attrs,
                )
            )
        elif primitive == "dynamic_update_slice" or primitive.startswith("scatter"):
            # Operands: (operand, update, *indices) and (operand, indices, updates).
            if primitive == "dynamic_update_slice":
                operand, updates = input_shapes[0], input_shapes[1] or (1,)
                index_vars = equation.invars[2:]
            else:
                operand, updates = input_shapes[0], input_shapes[2] or (1,)
                index_vars = equation.invars[1:2]
            attrs = dict(base_attrs)
            attrs["index_bytes"] = sum(_aval_bytes(var) for var in index_vars)
            if primitive in _COMBINING_SCATTERS:
                attrs["combine"] = 1
            operations.append(
                Operation(
                    f"{primitive}_{index}",
                    "scatter",
                    (operand, (1,), updates),
                    output_shape,
                    dtype_bytes,
                    attrs,
                )
            )
        elif primitive in _FUSED_ATTENTION_PRIMITIVES and len(input_shapes) >= 3:
            # Backend-substituted fused attention, e.g. jax-mps replaces
            # jax.nn.dot_product_attention with ``mps.sdpa`` on (B, H, T, D).
            q, k = input_shapes[0], input_shapes[1]
            if len(q) != 4 or len(k) != 4:
                return None
            _, heads, q_len, head_dim = q
            kv_len = k[2]
            attrs = dict(base_attrs)
            attrs.update(
                num_heads=heads,
                seq_len=q_len,
                kv_len=kv_len,
                head_dim=head_dim,
                include_projections=0,
            )
            params = equation.params
            if any(bool(params.get(flag)) for flag in ("is_causal", "causal")):
                attrs["causal"] = True
                window = params.get("sliding_window_length") or params.get("window")
                if isinstance(window, int) and window > 0:
                    attrs["window"] = window
            operations.append(
                Operation(
                    f"{primitive}_{index}",
                    "attention",
                    input_shapes[:3],
                    output_shape,
                    dtype_bytes,
                    attrs,
                )
            )
        elif primitive in _DATA_MOVEMENT_PRIMITIVES:
            attrs = dict(base_attrs)
            attrs["flops_per_element"] = 0
            operations.append(
                Operation(
                    f"{primitive}_{index}",
                    "elementwise",
                    input_shapes,
                    output_shape,
                    dtype_bytes,
                    attrs,
                )
            )
        elif primitive in _ELEMENTWISE_PRIMITIVES:
            attrs = dict(base_attrs)
            if primitive in _REDUCTION_PRIMITIVES and input_shapes:
                # A reduction does one operation per *input* element.
                attrs["flops_per_element"] = numel(input_shapes[0]) / numel(output_shape)
            for var in equation.invars:  # e.g. a bias add or norm scale
                entry = param_vars.get(id(var))
                if entry is not None:
                    attrs["parameter_id"], attrs["parameter_bytes"] = entry
                    break
            operations.append(
                Operation(
                    f"{primitive}_{index}",
                    "elementwise",
                    input_shapes,
                    output_shape,
                    dtype_bytes,
                    attrs,
                )
            )
        return None

    def _while_trip_count(self, equation: Any, index: int) -> int:
        ordinal = len(self.while_trip_counts)
        if ordinal in self.trip_counts:
            count, source = int(self.trip_counts[ordinal]), "user"
        elif (inferred := _infer_while_trip_count(equation)) is not None:
            count, source = inferred, "inferred"
        elif self.default_trip_count is not None:
            count, source = int(self.default_trip_count), "default"
        else:
            count, source = 1, "assumed"
            self.warnings.append(
                f"while_loop #{ordinal} at equation {index}: trip count is data dependent, so "
                f"its body was counted once. Pass the real iteration count n as "
                f"JaxAdapter(trip_counts={{{ordinal}: n}}), or default_trip_count=n for every "
                f"such loop."
            )
        self.while_trip_counts.append((count, source))
        return count

    def hardware(
        self, device: Any = None, *, measure: str = "auto", quick: bool = False, **kwargs: Any
    ):
        """Return a ``(HardwareSpec, detection)`` pair for the JAX device in use.

        ``device`` defaults to ``jax.devices()[0]``, i.e. the platform selected
        by ``JAX_PLATFORMS``, so a CPU run on a machine with a GPU is scored
        against the CPU rather than the GPU.  Extra keyword arguments are
        forwarded to ``neural_cost.detect_hardware``.

        ``measure`` chooses where the peaks come from:

        * ``"auto"`` (default): published-spec tables, falling back to
          on-device measurement (``calibrate``, a short sweep with
          ``quick=True``) for devices without a table entry such as TPUs or
          unknown GPUs.
        * ``"always"``: measured achievable peaks on the device.  The
          detection is ``None``.
        * ``"never"``: tables only; raise ``ValueError`` when none applies.

        With ``"auto"``, ``neural_cost.detect_hardware`` also measures the
        device unless ``benchmark_memory=False`` is passed, and reports the
        measurement next to the table values.
        """
        if measure not in {"auto", "always", "never"}:
            raise ValueError("measure must be 'auto', 'always' or 'never'")
        jax = _import_jax()
        from ..hardware_detect import detect_hardware, normalize_device_type

        device = device if device is not None else jax.devices()[0]
        if measure != "always":
            if measure == "never":
                kwargs.setdefault("benchmark_memory", False)
            try:
                return detect_hardware(device=device, **kwargs)
            except ValueError:
                if measure == "never":
                    raise
        calibration = self.calibrate(device=device, quick=quick)
        name = f"{getattr(device, 'device_kind', None) or device} (measured)"
        return calibration.to_hardware_spec(name, normalize_device_type(device)), None

    def calibrate(self, *, quick: bool = False, device: Any = None, refresh: bool = False):
        """Measure size-dependent FLOP/s, bandwidth and per-call dispatch for jitted JAX.

        Runs a matmul sweep (FLOP/s) and an ``x + 1`` streaming sweep
        (bandwidth: one read plus one write per element) through JAX itself
        on ``device`` (default: ``jax.devices()[0]``).  This works for any
        backend, including ones with no published-spec table, and shows how
        far the achievable peak sits below the datasheet figure.

        Returns a ``neural_cost.attribution.HardwareCalibration`` with
        matmul and elementwise throughput curves.  Results are cached per
        device and mode for the process; pass ``refresh=True`` to re-measure.
        Turn the result into a spec with ``calibration.to_hardware_spec()``.
        Under ``jax.jit`` a whole model is one dispatch, so pass
        ``kernel_count=1`` to ``neural_cost.attribute_gap`` for jitted
        functions.
        """
        jax = _import_jax()
        device = device if device is not None else jax.devices()[0]
        key = (getattr(device, "platform", None), str(device), quick)
        if not refresh and key in _CALIBRATION_CACHE:
            return _CALIBRATION_CACHE[key]
        result = _measure_calibration(jax, device, quick)
        _CALIBRATION_CACHE[key] = result
        return result

    def benchmark(
        self,
        function: Any,
        *args: Any,
        warmup: int = 3,
        repeats: int = 10,
        min_sample_seconds: float | None = None,
        **kwargs: Any,
    ) -> Measurement:
        """Benchmark a JAX function while waiting for dispatched device work.

        ``min_sample_seconds`` batches short calls into longer samples (see
        ``neural_cost.profiler.timed_samples``).

        Every sample blocks on all output leaves, so asynchronous dispatch
        cannot end the clock early.  Memory comes from the device allocator
        when it exposes statistics (GPU, TPU, jax-mps).  Its peak counter
        cannot be reset, so it is reported only when this function's warmup or
        timed calls raised it; otherwise, and on backends without statistics
        (CPU), the peak of a jitted function is taken from XLA's compiled
        memory plan.  Counters a backend reports as negative are unknown.
        """
        try:
            import jax
        except ImportError as error:  # pragma: no cover - optional package
            raise ImportError("Install neural-cost[jax] to use JaxAdapter") from error

        if warmup < 0 or repeats < 1:
            raise ValueError(
                f"warmup must be non-negative and repeats must be at least one, got "
                f"warmup={warmup}, repeats={repeats}; the defaults are warmup=3, repeats=10"
            )
        output = None
        dev = _first_device(jax, (args, kwargs))
        # Taken before warmup: the warmup calls reach the same peak as the timed ones.
        before = _allocator_stats(dev)
        for _ in range(warmup):
            output = _block(jax, function(*args, **kwargs))
        if dev is None:
            dev = _first_device(jax, output)
            before = _allocator_stats(dev)
        from ..profiler import timed_samples

        last: list[Any] = [output]

        def call() -> Any:
            last[0] = function(*args, **kwargs)
            return last[0]

        samples, calls, overhead = timed_samples(
            call,
            lambda value: _block(jax, value),
            warmup=0,
            repeats=repeats,
            min_sample_seconds=min_sample_seconds,
        )
        output = last[0]
        if dev is None:
            dev = _first_device(jax, output)
        after = _allocator_stats(dev)
        peak = allocated = reserved = None
        if after:
            allocated = _first_stat(after, "bytes_in_use")
            # Memory the allocator holds from the device, not its capacity limit.
            reserved = _first_stat(after, "pool_bytes", "bytes_reserved")
            high = _first_stat(after, "peak_bytes_in_use")
            previous = _first_stat(before or {}, "peak_bytes_in_use")
            if high is not None and (previous is None or previous < high):
                peak = high
        if peak is None:
            peak = compiled_peak_bytes(function, *args, **kwargs)
        traced = None
        platform = str(getattr(dev, "platform", "cpu")).lower()
        if getattr(self, "trace_device_time", True) and platform != "cpu":
            traced = _profile_device_time(jax, function, args, kwargs, repeats)
        return Measurement(
            median(samples),
            tuple(samples),
            peak_memory_bytes=peak,
            device=str(dev) if dev is not None else None,
            allocated_memory_bytes=allocated,
            reserved_memory_bytes=reserved,
            trace_event_count=traced.event_count if traced else None,
            trace_device_time_seconds=traced.total_seconds if traced else None,
            calls_per_sample=calls,
            sync_overhead_seconds=overhead,
        )


def _block(jax: Any, value: Any) -> Any:
    """Wait for every array in ``value`` to finish computing."""
    for leaf in jax.tree.leaves(value):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return value


def _first_device(jax: Any, tree: Any) -> Any:
    """Device of the first single-device array in ``tree`` (e.g. inside a Flax dict)."""
    for leaf in jax.tree.leaves(tree):
        devices = getattr(leaf, "devices", None)
        if callable(devices):
            try:
                found = devices()
            except (AttributeError, RuntimeError, ValueError):
                continue
            if len(found) == 1:
                return next(iter(found))
    return None


def _allocator_stats(device: Any) -> dict[str, int] | None:
    """The device allocator's counters, or ``None`` where the backend has none."""
    stats_method = getattr(device, "memory_stats", None)
    if not callable(stats_method):
        return None
    try:
        return stats_method() or None
    except (AttributeError, RuntimeError, ValueError, NotImplementedError):
        return None


def _first_stat(stats: dict[str, int], *keys: str) -> int | None:
    """The first of ``keys`` with a known value; backends report unsupported counters as -1."""
    return next(
        (stats[key] for key in keys if stats.get(key) is not None and stats[key] >= 0), None
    )


def compiled_peak_bytes(function: Any, *args: Any, **kwargs: Any) -> int | None:
    """Peak device bytes XLA plans for one call of a jitted ``function``.

    Sums the compiled program's arguments, outputs and temporaries, minus
    outputs that alias (donate) an argument buffer.  Returns ``None`` when
    ``function`` is not jitted or the backend gives no memory analysis.
    """
    lower = getattr(function, "lower", None)
    if not callable(lower):
        return None
    try:
        stats = lower(*args, **kwargs).compile().memory_analysis()
    except Exception:  # noqa: BLE001 - any lowering/compile failure means "unknown"
        return None
    if stats is None:
        return None
    total = (
        stats.argument_size_in_bytes
        + stats.output_size_in_bytes
        + stats.temp_size_in_bytes
        - stats.alias_size_in_bytes
    )
    return int(total) if total > 0 else None


def _profile_device_time(
    jax: Any, function: Any, args: Sequence[Any], kwargs: dict[str, Any], repeats: int
) -> Any:
    """Device busy time over ``repeats`` calls, from a ``jax.profiler`` trace.

    Runs after the timed loop so profiler overhead never reaches the samples.
    Returns ``None`` when tracing fails (for example another trace is active)
    or the trace has no accelerator timeline.
    """
    import tempfile

    from ..xspace import read_trace_dir

    with tempfile.TemporaryDirectory() as log_dir:
        try:
            with jax.profiler.trace(log_dir):
                for _ in range(repeats):
                    _block(jax, function(*args, **kwargs))
        except (RuntimeError, ValueError) as error:
            _warn_no_device_time("JAX", f"jax.profiler.trace failed: {error}")
            return None
        traced = read_trace_dir(log_dir, parser="jax")
        if traced is None:
            _warn_no_device_time("JAX", "the profiler trace has no device timeline")
        return traced
