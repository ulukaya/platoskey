"""Closed-form solvers, declarative apply pipeline, I/O fixtures and bootstrap CIs.

Conventions
-----------
* Row vectors: ``X`` has shape ``(n, d_x)``, ``Y`` has shape ``(n, d_y)``.
* ``matrix_orientation="row_vector_xW"``: ``W`` has shape ``(d_x, d_y)``, output ``x @ W``.
* ``matrix_orientation="col_vector_Wx"``: ``W`` has shape ``(d_y, d_x)``, output ``W @ x``.
* Fitting runs in float64; :mod:`platoskey.io` casts tensors to float32 on save.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

APPLY_OPS = (
    "l2_normalize_src",
    "center_src",
    "matmul_W",
    "scale",
    "add_bias",
    "add_mu_tgt",
    "l2_normalize_out",
)
# Tensor each op reads (None = no tensor).
OP_TENSOR = {
    "l2_normalize_src": None,
    "center_src": "mu_src",
    "matmul_W": "W",
    "scale": "scale",
    "add_bias": "bias",
    "add_mu_tgt": "mu_tgt",
    "l2_normalize_out": None,
}
SCALE_MODES = ("least_squares", "norm_ratio")
_EPS = 1e-12


@dataclass
class FittedKey:
    """A fitted map: canonical tensors + the exact pipeline that applies them."""

    tensors: dict[str, np.ndarray]
    apply_order: list[str]
    method: str
    matrix_orientation: str = "row_vector_xW"
    rank: int | None = None
    ridge_lambda: float | None = None
    info: dict = field(default_factory=dict)

    def apply(self, X: np.ndarray) -> np.ndarray:
        return apply_transform(X, self.tensors, self.apply_order, self.matrix_orientation)

    @property
    def d_in(self) -> int:
        return input_dim(self.tensors, self.matrix_orientation)

    @property
    def d_out(self) -> int:
        W = self.tensors["W"]
        return int(W.shape[1] if self.matrix_orientation == "row_vector_xW" else W.shape[0])


def _f64(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)


def l2_normalize(X: np.ndarray, axis: int = -1) -> np.ndarray:
    X = _f64(X)
    n = np.linalg.norm(X, axis=axis, keepdims=True)
    return X / np.maximum(n, _EPS)


def _check_pair(X, Y) -> tuple[np.ndarray, np.ndarray]:
    X, Y = _f64(X), _f64(Y)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError(f"X and Y must be 2D (n, d); got {X.shape} and {Y.shape}")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"X and Y must have the same number of rows; got {X.shape[0]} vs {Y.shape[0]}")
    if X.shape[0] < 2:
        raise ValueError("need at least 2 paired samples")
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError("X or Y contains NaN/inf")
    return X, Y


def _affine_order(normalize_in: bool, center: bool, use_scale: bool, add_target_mean: bool, normalize_out: bool) -> list[str]:
    order: list[str] = []
    if normalize_in:
        order.append("l2_normalize_src")
    if center:
        order.append("center_src")
    order.append("matmul_W")
    if use_scale:
        order.append("scale")
    if center and add_target_mean:
        order.append("add_mu_tgt")
    if normalize_out:
        order.append("l2_normalize_out")
    return order


def fit_orthogonal_procrustes(
    X,
    Y,
    center: bool = True,
    normalize_in: bool = False,
    normalize_out: bool = False,
    scale: bool = True,
    add_target_mean: bool = True,
    rank: int | None = None,
    scale_mode: str = "least_squares",
) -> FittedKey:
    """(Scaled) orthogonal / semi-orthogonal Procrustes.

    Solves ``min_{W, s} || s * X_c W - Y_c ||_F`` with ``W`` (semi-)orthogonal:
    ``W = U V^T`` from the thin SVD ``X_c^T Y_c = U S V^T``. When ``d_x != d_y`` the
    thin SVD gives ``W`` of shape ``(d_x, d_y)`` with orthonormal columns (``d_x >= d_y``)
    or orthonormal rows (``d_x < d_y``). ``rank=k`` keeps the top-k singular directions.

    ``scale_mode`` picks the global scale ``s``:

    * ``"least_squares"``: ``s = trace(S_k) / ||X_c W||_F^2``. This equals
      ``trace(S) / ||X_c||_F^2`` whenever ``W W^T = I`` (``d_x <= d_y``, full rank); for
      ``d_x > d_y`` or truncated rank the projection drops energy, so the denominator must be
      ``||X_c W||_F^2`` to stay the least-squares optimum for the given ``W``.
    * ``"norm_ratio"``: ``s = ||Y_c||_F / ||X_c||_F``, the scale Plato's Key (Cheng et al., 2026)
      uses so that mapped states keep the recipient's overall spread. It is never smaller than
      the least-squares scale when ``d_x <= d_y``, and equal to it for an exact map.

    Note: for ``d_x > d_y`` the SVD solution maximises ``tr(W^T X_c^T Y_c)``, which is the
    least-squares optimum only when ``X_c^T X_c`` is isotropic (unbalanced Procrustes has no
    closed form); with ``d_x <= d_y`` it is exact.
    """
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"scale_mode must be one of {SCALE_MODES}, got {scale_mode!r}")
    X, Y = _check_pair(X, Y)
    if normalize_in:
        X = l2_normalize(X)
    if normalize_out:
        Y = l2_normalize(Y)
    d_x, d_y = X.shape[1], Y.shape[1]
    mu_x = X.mean(0) if center else np.zeros(d_x)
    mu_y = Y.mean(0) if center else np.zeros(d_y)
    Xc, Yc = X - mu_x, Y - mu_y
    M = Xc.T @ Yc
    try:
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        # LAPACK's divide-and-conquer driver can fail to converge on rank-deficient matrices
        # (fewer calibration samples than dimensions); the QR-iteration driver does not.
        from scipy.linalg import svd as robust_svd

        U, S, Vt = robust_svd(M, full_matrices=False, lapack_driver="gesvd")
    kmax = min(d_x, d_y)
    k = kmax if rank is None else int(rank)
    if not 1 <= k <= kmax:
        raise ValueError(f"rank must be in [1, {kmax}], got {rank}")
    W = U[:, :k] @ Vt[:k]
    s = _global_scale(Xc, Yc, W, scale_mode) if scale else 1.0

    tensors: dict[str, np.ndarray] = {"W": W}
    if center:
        tensors["mu_src"] = mu_x
        if add_target_mean:
            tensors["mu_tgt"] = mu_y
    if scale:
        tensors["scale"] = np.array([s])
    if rank is not None and k < kmax:
        method = "low_rank_svd"
    elif scale:
        method = "scaled_procrustes"
    elif d_x != d_y:
        method = "semi_orthogonal"
    else:
        method = "orthogonal_procrustes"
    order = _affine_order(normalize_in, center, scale, add_target_mean, normalize_out)
    return FittedKey(
        tensors=tensors,
        apply_order=order,
        method=method,
        rank=k if rank is not None else None,
        info={"singular_values_head": S[:8].tolist(), "scale": s, "scale_mode": scale_mode if scale else None,
              "d_x": d_x, "d_y": d_y, "n": X.shape[0]},
    )


def _global_scale(Xc: np.ndarray, Yc: np.ndarray, W: np.ndarray, scale_mode: str) -> float:
    """Global scale for centred ``Xc``, ``Yc`` and a fixed ``W`` (see :func:`fit_orthogonal_procrustes`)."""
    if scale_mode == "norm_ratio":
        nx = float(np.linalg.norm(Xc))
        return float(np.linalg.norm(Yc)) / nx if nx > 0 else 1.0
    P = Xc @ W
    denom = float(np.sum(P * P))
    return float(np.sum(P * Yc) / denom) if denom > 0 else 1.0


def fit_ridge(
    X,
    Y,
    alpha: float = 1.0,
    center: bool = True,
    normalize_in: bool = False,
    normalize_out: bool = False,
    add_target_mean: bool = True,
) -> FittedKey:
    """Closed-form ridge ``W = (X_c^T X_c + alpha I)^-1 X_c^T Y_c``.

    Uses the equivalent dual form ``X_c^T (X_c X_c^T + alpha I)^-1 Y_c`` when ``n < d_x``.
    """
    X, Y = _check_pair(X, Y)
    if alpha < 0:
        raise ValueError("alpha must be >= 0")
    if normalize_in:
        X = l2_normalize(X)
    if normalize_out:
        Y = l2_normalize(Y)
    n, d_x = X.shape
    d_y = Y.shape[1]
    mu_x = X.mean(0) if center else np.zeros(d_x)
    mu_y = Y.mean(0) if center else np.zeros(d_y)
    Xc, Yc = X - mu_x, Y - mu_y
    if n >= d_x:
        A = Xc.T @ Xc + alpha * np.eye(d_x)
        W = np.linalg.solve(A, Xc.T @ Yc) if alpha > 0 else np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    else:
        K = Xc @ Xc.T + alpha * np.eye(n)
        W = Xc.T @ (np.linalg.solve(K, Yc) if alpha > 0 else np.linalg.lstsq(K, Yc, rcond=None)[0])
    tensors: dict[str, np.ndarray] = {"W": W}
    if center:
        tensors["mu_src"] = mu_x
        if add_target_mean:
            tensors["mu_tgt"] = mu_y
    order = _affine_order(normalize_in, center, False, add_target_mean, normalize_out)
    return FittedKey(
        tensors=tensors,
        apply_order=order,
        method="ridge" if alpha > 0 else "lstsq",
        ridge_lambda=float(alpha),
        info={"d_x": d_x, "d_y": d_y, "n": n},
    )


def random_semi_orthogonal(d_x: int, d_y: int, seed: int = 42) -> np.ndarray:
    """Haar-random ``(d_x, d_y)`` matrix with orthonormal columns (d_x>=d_y) or rows (d_x<d_y)."""
    rng = np.random.default_rng(seed)
    big, small = max(d_x, d_y), min(d_x, d_y)
    A = rng.standard_normal((big, small))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))[None, :]
    return Q if d_x >= d_y else Q.T


def fit_random_orthogonal(d_x: int, d_y: int, seed: int = 42, X=None, Y=None, scale_mode: str = "least_squares") -> FittedKey:
    """Random (semi-)orthogonal baseline.

    Without data: a bare ``matmul_W`` map. With ``X, Y``: the same affine wrapper as scaled
    Procrustes (source/target means + the ``scale_mode`` scale for the random W), so the only
    difference from the fitted key is the rotation itself.
    """
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"scale_mode must be one of {SCALE_MODES}, got {scale_mode!r}")
    W = random_semi_orthogonal(d_x, d_y, seed)
    if X is None or Y is None:
        return FittedKey(tensors={"W": W}, apply_order=["matmul_W"], method="semi_orthogonal",
                         info={"control": "random_orthogonal", "seed": seed})
    X, Y = _check_pair(X, Y)
    if X.shape[1] != d_x or Y.shape[1] != d_y:
        raise ValueError("X/Y dims do not match d_x/d_y")
    mu_x, mu_y = X.mean(0), Y.mean(0)
    s = _global_scale(X - mu_x, Y - mu_y, W, scale_mode)
    return FittedKey(
        tensors={"W": W, "mu_src": mu_x, "mu_tgt": mu_y, "scale": np.array([s])},
        apply_order=["center_src", "matmul_W", "scale", "add_mu_tgt"],
        method="scaled_procrustes",
        info={"control": "random_orthogonal", "seed": seed, "scale": s, "scale_mode": scale_mode},
    )


def fit_mean_key(Y) -> np.ndarray:
    """The 'mean key' control: always emit the target calibration mean."""
    return _f64(Y).mean(0)


# ---------------------------------------------------------------------------
# Declarative apply
# ---------------------------------------------------------------------------

def input_dim(tensors: Mapping[str, np.ndarray], matrix_orientation: str = "row_vector_xW") -> int:
    if "W" in tensors:
        W = np.asarray(tensors["W"])
        return int(W.shape[0] if matrix_orientation == "row_vector_xW" else W.shape[1])
    if "mu_src" in tensors:
        return int(np.asarray(tensors["mu_src"]).shape[-1])
    raise ValueError("cannot infer input dim: no W or mu_src tensor")


def apply_transform(
    X,
    tensors: Mapping[str, np.ndarray],
    apply_order: Sequence[str],
    matrix_orientation: str = "row_vector_xW",
) -> np.ndarray:
    """Apply a key's ops in exactly the declared order. Accepts ``(d,)`` or ``(n, d)``; float64 out."""
    if matrix_orientation not in ("row_vector_xW", "col_vector_Wx"):
        raise ValueError(f"unknown matrix_orientation {matrix_orientation!r}")
    Z = _f64(X)
    squeeze = Z.ndim == 1
    if squeeze:
        Z = Z[None, :]
    if Z.ndim != 2:
        raise ValueError(f"input must be 1D or 2D, got shape {Z.shape}")
    for op in apply_order:
        if op not in OP_TENSOR:
            raise ValueError(f"unknown apply op {op!r}; allowed: {APPLY_OPS}")
        tname = OP_TENSOR[op]
        if tname is not None and tname not in tensors:
            raise KeyError(f"op {op!r} requires tensor {tname!r}, which the key does not provide")
        t = _f64(tensors[tname]) if tname else None
        if op in ("l2_normalize_src", "l2_normalize_out"):
            Z = l2_normalize(Z)
        elif op == "center_src":
            if t.shape != (Z.shape[1],):
                raise ValueError(f"mu_src shape {t.shape} does not match input dim {Z.shape[1]}")
            Z = Z - t
        elif op == "matmul_W":
            if t.ndim != 2:
                raise ValueError(f"W must be 2D, got {t.shape}")
            if matrix_orientation == "row_vector_xW":
                if t.shape[0] != Z.shape[1]:
                    raise ValueError(f"W shape {t.shape} incompatible with input dim {Z.shape[1]} (row_vector_xW expects (d_in, d_out))")
                Z = Z @ t
            else:
                if t.shape[1] != Z.shape[1]:
                    raise ValueError(f"W shape {t.shape} incompatible with input dim {Z.shape[1]} (col_vector_Wx expects (d_out, d_in))")
                Z = Z @ t.T
        elif op == "scale":
            t = t.reshape(-1)
            if t.size == 1:
                Z = Z * t[0]
            elif t.size == Z.shape[1]:
                Z = Z * t
            else:
                raise ValueError(f"scale must be scalar or per-dim; got {t.shape} for dim {Z.shape[1]}")
        elif op in ("add_bias", "add_mu_tgt"):
            if t.reshape(-1).shape != (Z.shape[1],):
                raise ValueError(f"{tname} shape {t.shape} does not match current dim {Z.shape[1]}")
            Z = Z + t.reshape(-1)
    return Z[0] if squeeze else Z


# ---------------------------------------------------------------------------
# Numerical I/O fixture
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1


def fixture_input(d_x: int, seed: int) -> np.ndarray:
    """Deterministic, language-portable fixture input in [-1, 1).

    splitmix64 stream seeded with ``seed``; element i = (z_i >> 11) * 2^-53 * 2 - 1.
    Reimplementable in any language without depending on numpy's RNG stream.
    """
    state = seed & _MASK64
    out = np.empty(d_x, dtype=np.float64)
    for i in range(d_x):
        state = (state + 0x9E3779B97F4A7C15) & _MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        z = z ^ (z >> 31)
        out[i] = (z >> 11) * (2.0 ** -53) * 2.0 - 1.0
    return out


def make_fixture(
    d_x: int,
    tensors: Mapping[str, np.ndarray],
    apply_order: Sequence[str],
    seed: int = 1337,
    matrix_orientation: str = "row_vector_xW",
    head: int = 8,
    atol: float = 1e-4,
) -> dict:
    x = fixture_input(d_x, seed)
    y = apply_transform(x, tensors, apply_order, matrix_orientation)
    return {
        "seed": int(seed),
        "input_head": [float(v) for v in x[:head]],
        "expected_output_head": [float(v) for v in y[:head]],
        "atol": float(atol),
    }


@dataclass
class FixtureCheck:
    ok: bool
    max_abs_err: float | None
    message: str

    def __bool__(self) -> bool:  # so `assert verify_fixture(...)` works
        return self.ok


def verify_fixture(
    tensors: Mapping[str, np.ndarray],
    apply_order: Sequence[str],
    fixture: Mapping,
    matrix_orientation: str = "row_vector_xW",
) -> FixtureCheck:
    """Regenerate the fixture input from its seed, apply the key, compare the output head."""
    try:
        d_x = input_dim(tensors, matrix_orientation)
        x = fixture_input(d_x, int(fixture["seed"]))
        in_head = np.asarray(fixture.get("input_head", []), dtype=np.float64)
        if in_head.size and not np.allclose(x[: in_head.size], in_head, atol=1e-12, rtol=0):
            return FixtureCheck(False, None, "fixture input_head does not match the seeded generator")
        y = apply_transform(x, tensors, apply_order, matrix_orientation)
    except (KeyError, ValueError) as e:
        return FixtureCheck(False, None, f"apply failed: {e}")
    exp = np.asarray(fixture["expected_output_head"], dtype=np.float64)
    if y.shape[0] < exp.size:
        return FixtureCheck(False, None, f"output dim {y.shape[0]} smaller than fixture head {exp.size}")
    got = y[: exp.size]
    err = float(np.max(np.abs(got - exp))) if exp.size else 0.0
    atol = float(fixture.get("atol", 1e-4))
    ok = bool(np.allclose(got, exp, atol=atol, rtol=1e-4))
    return FixtureCheck(ok, err, "ok" if ok else f"output head mismatch (max |err| = {err:.3g} > atol {atol})")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def clustered_bootstrap_ci(outcomes, cluster_ids, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """95% percentile CI for the mean of ``outcomes``, resampling whole clusters with replacement."""
    y = _f64(outcomes).reshape(-1)
    ids = np.asarray(cluster_ids)
    if y.size == 0:
        return (float("nan"), float("nan"))
    if ids.shape[0] != y.size:
        raise ValueError("outcomes and cluster_ids must have the same length")
    _, inv = np.unique(ids, return_inverse=True)
    sums = np.bincount(inv, weights=y)
    counts = np.bincount(inv).astype(np.float64)
    k = sums.size
    if k == 1:
        m = float(sums[0] / counts[0])
        return (m, m)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_boot, k))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def paired_bootstrap_ci(a, b, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of per-item ``a - b`` with a paired percentile bootstrap CI: ``(mean, low, high)``."""
    d = _f64(a) - _f64(b)
    if d.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(d.mean()), float(lo), float(hi))


def robust_outlier_mask(norms, ratio: float = 5.0, k_mad: float | None = None) -> tuple[np.ndarray, dict]:
    """Flag massive-activation outliers.

    Default rule: ``norm > ratio * median`` (ratio=5). Optional extra rule (``k_mad`` set):
    ``norm > median + k_mad * MAD`` (raw MAD, no 1.4826 factor). The MAD rule is opt-in because
    on real residual streams it flags ordinary tails (~3% of CounterFact facts at ~1.5x median on
    SmolLM2), while true massive activations (attention-sink positions) sit at 80-190x median.
    ``stats["n_flagged_mad5"]`` always reports what the 5*MAD rule would flag, for auditing.
    Returns ``(mask, stats)`` where ``mask[i]`` is True for outliers.
    """
    v = _f64(norms).reshape(-1)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    mask = v > ratio * med
    if k_mad is not None:
        mask |= v > med + k_mad * mad
    return mask, {"median": med, "mad": mad, "threshold_ratio": ratio * med,
                  "threshold_mad": (med + k_mad * mad) if k_mad is not None else None,
                  "n_flagged_mad5": int((v > med + 5.0 * mad).sum()),
                  "max_over_median": float(v.max() / med) if med > 0 else None,
                  "n_flagged": int(mask.sum()), "n": int(v.size)}
