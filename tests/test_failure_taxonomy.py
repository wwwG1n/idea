import pathlib
import sys

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.failure_taxonomy import ContractFailure, fail_contract  # noqa: E402


def test_contract_failure_carries_category_code_and_details():
    with pytest.raises(ContractFailure) as exc_info:
        fail_contract(
            category="resume_mismatch",
            code="RESUME_MISMATCH",
            message="resume fingerprint mismatch",
            details={"expected": "abc", "actual": "def"},
        )

    err = exc_info.value
    assert err.category == "resume_mismatch"
    assert err.code == "RESUME_MISMATCH"
    assert err.details == {"expected": "abc", "actual": "def"}
