"""Validate the complete live NF4 state before reading it as counts or provenance.

This is the schema emitted by pinned bitsandbytes 0.50.2's quantize_4bit
(FP32 input, block64) and quantize_blockwise (optional scale compression,
block256). It never follows nested links recursively, so cycles are refused.
Runtime tensor imports stay inside the validator, after run admission.
"""
from ludus_core import policy


def _integer(value, wanted=None) -> bool:
    """A positive Python integer, optionally the one fixed by the schema."""
    return type(value) is int and value > 0 and (wanted is None or value == wanted)


def _tensor_problem(value, *, dtype, shape, device, nonnegative=False, expected=None) -> str | None:
    """Check tensor structure and placement before any arithmetic or comparisons."""
    import torch

    if not isinstance(value, torch.Tensor):
        return "has an absent or non-tensor value"
    if value.dtype != dtype or tuple(value.shape) != shape or value.device != device or not value.is_contiguous():
        return f"needs contiguous {dtype} shape {shape} on {device}"
    if dtype.is_floating_point and not bool(torch.isfinite(value).all()):
        return "contains non-finite values"
    if nonnegative and bool((value < 0).any()):
        return "contains negative scales"
    if expected is not None and not torch.equal(value, expected):
        return "differs from the pinned backend code table"
    return None


def _state_problem(state, *, bnb, nested: bool) -> str | None:
    """Validate scalar fields and nesting before dereferencing any tensor or child."""
    import torch

    if type(state) is not bnb.functional.QuantState:
        return "has no quantization state (not exactly a QuantState)"
    # getattr defaults make deleted fields an explicit schema refusal, never AttributeError.
    absent = object()
    fields = ("absmax", "shape", "code", "blocksize", "dtype", "quant_type", "offset", "state2", "nested")
    if any(getattr(state, key, absent) is absent for key in fields):
        return "is missing a required field"
    if state.dtype is not torch.float32:
        return f"was packed from {state.dtype} weights, not the fixed float32 load"
    if type(state.nested) is not bool or state.nested is not nested:
        return "has the wrong typed nested flag"
    if not nested and (state.state2 is not None or state.offset is not None):
        return "has unexpected nested state or offset"
    return None


def layer_problem(module, q, device, bnb) -> str | None:
    """Return the first state-schema problem for an exact Linear4bit/Params4bit pair."""
    import torch

    weight = module.weight
    state = getattr(weight, "quant_state", None)
    problem = _state_problem(state, bnb=bnb, nested=q.double_quant)
    if problem is not None:
        return problem
    shape = state.shape
    if (not isinstance(shape, (tuple, list, torch.Size)) or len(shape) != 2
            or not all(_integer(n) for n in shape)
            or tuple(shape) != (module.out_features, module.in_features)):
        return "has no exact positive two-integer projection shape"
    if (not _integer(state.blocksize, policy.QLORA_BLOCKSIZE) or type(state.quant_type) is not str
            or state.quant_type != policy.QLORA_QUANT_TYPE):
        return "has the wrong NF4 type or block size"
    if (type(getattr(weight, "quant_type", None)) is not str or weight.quant_type != state.quant_type
            or type(getattr(weight, "blocksize", None)) is not int or weight.blocksize != state.blocksize
            or type(getattr(weight, "compress_statistics", None)) is not bool
            or weight.compress_statistics is not q.double_quant):
        return "disagrees with the weight's quantization recipe"
    if module.compute_dtype is not getattr(torch, q.compute_dtype):
        return f"is computing in {module.compute_dtype}, not the recipe dtype {q.compute_dtype}"
    count = shape[0] * shape[1]
    payload = (count + 1) // 2
    if weight.device != device:
        return f"has packed data on {weight.device}, not the admitted {device}"
    if not weight.is_contiguous() or weight.numel() != payload:
        return "has the wrong packed payload count or contiguity"
    scales = (count + policy.QLORA_BLOCKSIZE - 1) // policy.QLORA_BLOCKSIZE
    # Exact backend-generated tables, no cached mutable QuantState tables reused as authority.
    checks = [("NF4 code", state.code, torch.float32, (policy.QLORA_NF4_CODE_ENTRIES,), False,
               bnb.functional.get_4bit_type(policy.QLORA_QUANT_TYPE, device=device)),
              ("parent scales", state.absmax, torch.uint8 if q.double_quant else torch.float32,
               (scales,), not q.double_quant, None)]
    if q.double_quant:
        child = state.state2
        problem = _state_problem(child, bnb=bnb, nested=False)
        if problem is not None:
            return f"nested state {problem}"
        if (child.shape is not None or child.quant_type is not None
                or not _integer(child.blocksize, policy.QLORA_NESTED_BLOCKSIZE)):
            return "has the wrong nested shape, type or block size"
        checks.extend([
            ("offset", state.offset, torch.float32, (), False, None),
            ("nested scales", child.absmax, torch.float32,
             ((scales + policy.QLORA_NESTED_BLOCKSIZE - 1) // policy.QLORA_NESTED_BLOCKSIZE,), True, None),
            ("nested code", child.code, torch.float32, (policy.QLORA_DYNAMIC_CODE_ENTRIES,), False,
             bnb.functional.create_dynamic_map().to(device)),
        ])
    for name, tensor, dtype, wanted_shape, nonnegative, expected in checks:
        problem = _tensor_problem(tensor, dtype=dtype, shape=wanted_shape, device=device,
                                  nonnegative=nonnegative, expected=expected)
        if problem is not None:
            return f"{name} {problem}"
    return None
