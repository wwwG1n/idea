import hashlib
import json
import math
from decimal import Decimal, ROUND_HALF_EVEN


CANONICAL_FLOAT_DECIMALS = 16
_FLOAT_QUANTIZER = Decimal("0." + ("0" * (CANONICAL_FLOAT_DECIMALS - 1)) + "1")


def _normalize_float(value):
    if math.isnan(value):
        raise ValueError("NaN is not allowed in canonical JSON")
    if math.isinf(value):
        raise ValueError("Inf is not allowed in canonical JSON")
    if value == 0.0:
        value = 0.0
    dec = Decimal(str(value)).quantize(_FLOAT_QUANTIZER, rounding=ROUND_HALF_EVEN)
    if dec == 0:
        dec = Decimal("0").quantize(_FLOAT_QUANTIZER, rounding=ROUND_HALF_EVEN)
    return format(dec, "f")


def _normalize_scalar(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return _normalize_float(value)
    if isinstance(value, str):
        return value
    return None


def _normalize_sequence(seq):
    return [normalize_for_canonical_json(item) for item in seq]


def normalize_for_canonical_json(obj):
    scalar = _normalize_scalar(obj)
    if scalar is not None or obj is None:
        return scalar

    if isinstance(obj, dict):
        normalized = {}
        for key in sorted(obj.keys()):
            if not isinstance(key, str):
                raise TypeError("Canonical JSON only supports string object keys")
            normalized[key] = normalize_for_canonical_json(obj[key])
        return normalized

    if isinstance(obj, (list, tuple)):
        return _normalize_sequence(obj)

    if hasattr(obj, "tolist"):
        converted = obj.tolist()
        return normalize_for_canonical_json(converted)

    if hasattr(obj, "item"):
        return normalize_for_canonical_json(obj.item())

    raise TypeError("Unsupported canonical JSON type: {}".format(type(obj).__name__))


def canonical_json_dumps(obj):
    normalized = normalize_for_canonical_json(obj)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def canonical_json_bytes(obj):
    return canonical_json_dumps(obj).encode("utf-8")


def canonical_json_hash(obj):
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()
