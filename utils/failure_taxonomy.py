KNOWN_FAILURE_CATEGORIES = {
    "provenance_mismatch",
    "migration_mismatch",
    "resume_mismatch",
    "bank_hash_mismatch",
    "scoreboard_mismatch",
    "contract_mismatch",
    "canonicalization_mismatch",
    "comparison_key_mismatch",
    "invalid_gate_event",
}


class ContractFailure(RuntimeError):

    def __init__(self, category, code, message, details=None):
        if category not in KNOWN_FAILURE_CATEGORIES:
            raise ValueError("Unknown failure category: {}".format(category))
        self.category = category
        self.code = code
        self.details = details or {}
        super().__init__("[{}:{}] {}".format(category, code, message))


def fail_contract(category, code, message, details=None):
    raise ContractFailure(category=category, code=code, message=message, details=details)
