"""Initialization selection and archival provenance, without importing Torch."""

DEFAULT_INIT_PROFILE = "role_aware"
NEAR_IDENTITY_INIT_PROFILE = "near_identity_gates"
LEGACY_INIT_PROVENANCE = "legacy_overwrite"


def validate_init_profile(value: object) -> str:
    if not isinstance(value, str) or value not in (DEFAULT_INIT_PROFILE, NEAR_IDENTITY_INIT_PROFILE):
        raise ValueError("init_profile must be 'role_aware' or 'near_identity_gates'")
    return value


def model_init_profile(settings: dict, *, missing: str = DEFAULT_INIT_PROFILE) -> str:
    if "init_profile" not in settings:
        return missing
    return validate_init_profile(settings["init_profile"])
