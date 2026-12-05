"""Metadata-only schema for QLoRA provenance, shared by artifact writers and readers.

These typed statistics describe a prior check; they do not cryptographically
attest a GPU execution. No tensor, quantization or adapter runtime is imported.
"""
from ludus_core import policy


def _same(value, wanted) -> bool:
    """Exact scalar JSON equality, including the distinction between false and 0."""
    return type(value) is type(wanted) and value == wanted


def proof_problem(found, q, *, backend_version=None, prepared=True) -> str | None:
    """A malformed quantization proof's reason, or None for the exact pinned schema."""
    if type(found) is not dict or set(found) != set(policy.QLORA_RECORD_KEYS + policy.QLORA_PROOF_STAT_KEYS):
        return "needs exactly the known contract and proof fields"
    if any(not _same(found[key], wanted) for key, wanted in q.record().items()):
        return "does not match the typed quantization contract"
    if not _same(found["backend_version"], policy.BITSANDBYTES_VERSION):
        return "does not name the pinned backend version"
    if backend_version is not None and not _same(backend_version, found["backend_version"]):
        return "disagrees with provenance.bitsandbytes_version"
    if not _same(found["device"], f"cuda:{policy.QLORA_DEVICE_INDEX}"):
        return "does not name the admitted CUDA device"
    for key in ("packed_layers", "packed_parameters", "packed_storage_bytes", "other_parameters"):
        if type(found[key]) is not int or found[key] < (0 if key == "other_parameters" else 1):
            return f"has an invalid integer count {key}"
    layers, parameters, storage = (found[key] for key in ("packed_layers", "packed_parameters", "packed_storage_bytes"))
    minimum = (parameters + 1) // 2
    if parameters < layers or not minimum <= storage <= min(parameters, minimum + layers - 1):
        return "has inconsistent packed counts"
    if (type(found["packed_from_dtypes"]) is not list or found["packed_from_dtypes"] != [policy.QLORA_LOAD_DTYPE]
            or not all(type(v) is str for v in found["packed_from_dtypes"])):
        return "does not record the fixed float32 load dtype"
    if (type(found["blocksize"]) is not list or len(found["blocksize"]) != 1
            or not _same(found["blocksize"][0], policy.QLORA_BLOCKSIZE)):
        return "does not record the fixed block size"
    dtypes = found["other_dtypes"]
    if (type(dtypes) is not list or not dtypes or any(type(v) is not str or v not in policy.QLORA_OTHER_DTYPES for v in dtypes)
            or dtypes != sorted(set(dtypes)) or (prepared and dtypes != [policy.QLORA_LOAD_DTYPE])):
        return "does not record the prepared policy's float32 nonpacked parameters"
    return None
