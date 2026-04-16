import pathlib
import sys

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.canonical_json import canonical_json_bytes, canonical_json_hash  # noqa: E402


def test_canonical_json_roundtrip_is_order_stable_and_tuple_normalized():
    obj_a = {
        "b": 2,
        "a": {"z": (1, 2), "y": -0.0},
        "c": [3, {"k": 1.25}],
    }
    obj_b = {
        "c": [3, {"k": 1.25}],
        "a": {"y": 0.0, "z": [1, 2]},
        "b": 2,
    }

    payload_a = canonical_json_bytes(obj_a)
    payload_b = canonical_json_bytes(obj_b)

    assert payload_a == payload_b
    assert b'"z":[1,2]' in payload_a
    assert b'"y":"0.0000000000000000"' in payload_a


def test_canonical_json_hash_rejects_nan_and_inf():
    with pytest.raises(ValueError, match="NaN"):
        canonical_json_hash({"x": float("nan")})

    with pytest.raises(ValueError, match="Inf"):
        canonical_json_hash({"x": float("inf")})
