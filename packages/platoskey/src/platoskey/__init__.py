"""platoskey: Key Card v0 tooling for cross-model linear representation maps."""

from .hub import (
    AttestSafetyError,
    DEFAULT_HUB_URL,
    HubError,
    attest_safety_check,
    load_token,
    pull_key,
    push_hf_link,
    push_key,
    save_token,
    submit_attestation,
)
from .io import KeyLoadError, KeyVerificationError, LoadedKey, load_key, save_key
from .math_ops import (
    FittedKey,
    apply_transform,
    clustered_bootstrap_ci,
    fit_orthogonal_procrustes,
    fit_random_orthogonal,
    fit_ridge,
    make_fixture,
    verify_fixture,
)
from .reproduce import ReproduceError, reproduce_key
from .schema import SCHEMA_VERSION, validate_card

__version__ = "0.1.0"
__all__ = [
    "AttestSafetyError", "DEFAULT_HUB_URL", "FittedKey", "HubError",
    "KeyLoadError", "KeyVerificationError", "LoadedKey", "ReproduceError", "SCHEMA_VERSION",
    "apply_transform", "attest_safety_check", "clustered_bootstrap_ci",
    "fit_orthogonal_procrustes", "fit_random_orthogonal", "fit_ridge",
    "load_key", "load_token", "make_fixture", "pull_key", "push_hf_link",
    "push_key", "reproduce_key", "save_key", "save_token", "submit_attestation",
    "validate_card", "verify_fixture",
]
