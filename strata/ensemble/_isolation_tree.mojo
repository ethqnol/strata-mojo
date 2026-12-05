from std.math import exp2, isinf, isnan, log
from ..exceptions.errors import InvalidParameterError

# Euler-Mascheroni constant used by the harmonic-number approximation.
comptime EULER_GAMMA: Float64 = 0.5772156649015329


# =========================================================================
# Isolation-forest math
# =========================================================================


def average_path_length(n: Int) -> Float64:
    """Returns c(n), the mean unsuccessful-search path length in an n-node BST.

    $c(n) = 2 (\\ln(n - 1) + \\gamma) - 2 (n - 1) / n$ for $n > 2$, with
    $c(n) = 0$ for $n \\le 1$ and $c(2) = 1$. It normalises isolation depths
    and extends the depth of leaves that still hold more than one sample.
    """
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    var nf = Float64(n)
    return 2.0 * (log(nf - 1.0) + EULER_GAMMA) - 2.0 * (nf - 1.0) / nf


def depth_limit(n_samples: Int) -> Int:
    """Returns `ceil(log2(max(n_samples, 2)))` using integer bit length.

    The bit length of `n - 1` equals the ceiling of `log2(n)` for `n >= 2` and
    never overflows or suffers floating-point rounding.
    """
    var m = n_samples - 1 if n_samples > 2 else 1
    var depth = 0
    while m > 0:
        m >>= 1
        depth += 1
    return depth


def anomaly_score(mean_path: Float64, c_norm: Float64) -> Float64:
    """Returns the sklearn-style score $-2^{-\\bar{h}(x) / c(\\psi)}$.

    Lies in $[-1, 0)$; higher means more normal. Requires `c_norm > 0`.
    """
    return -exp2(-mean_path / c_norm)


def percentile(values: List[Float64], q: Float64) -> Float64:
    """Returns the q-th percentile of `values` by NumPy's linear interpolation.

    Uses the virtual index $(q / 100)(n - 1)$ and NumPy's monotone `_lerp`
    (interpolating from the upper neighbour when the fraction is at least 0.5).
    Requires a non-empty list and `q` in $[0, 100]$.
    """
    var sorted_vals = values.copy()
    sort(sorted_vals)
    var n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    var rank = (q / 100.0) * Float64(n - 1)
    var lo = Int(rank)
    if lo < 0:
        lo = 0
    if lo > n - 1:
        lo = n - 1
    var hi = lo + 1 if lo < n - 1 else n - 1
    var t = rank - Float64(lo)
    var a = sorted_vals[lo]
    var b = sorted_vals[hi]
    var diff = b - a
    if t >= 0.5:
        return b - diff * (1.0 - t)
    return a + diff * t


# =========================================================================
# Hyperparameter handling
# =========================================================================


def validate_iforest_params(
    n_estimators: Int,
    max_samples: Int,
    max_samples_ratio: Float64,
    contamination: Float64,
    max_features: Float64,
) raises:
    """Validates IsolationForest hyperparameters.

    Raises:
        InvalidParameterError: If any hyperparameter is out of range.
    """
    if n_estimators < 1:
        raise InvalidParameterError.error(
            "n_estimators",
            "n_estimators must be >= 1, got " + String(n_estimators),
        )
    if max_samples < 0:
        raise InvalidParameterError.error(
            "max_samples",
            "max_samples must be >= 0 (0 means auto), got "
            + String(max_samples),
        )
    if (
        isnan(max_samples_ratio)
        or isinf(max_samples_ratio)
        or max_samples_ratio < 0.0
        or max_samples_ratio > 1.0
    ):
        raise InvalidParameterError.error(
            "max_samples_ratio",
            "max_samples_ratio must be a finite value in [0.0, 1.0] (0.0 means"
            " unset), got "
            + String(max_samples_ratio),
        )
    if max_samples > 0 and max_samples_ratio > 0.0:
        raise InvalidParameterError.error(
            "max_samples",
            "set at most one of max_samples ("
            + String(max_samples)
            + ") and max_samples_ratio ("
            + String(max_samples_ratio)
            + ")",
        )
    if isnan(contamination) or contamination < 0.0 or contamination > 0.5:
        raise InvalidParameterError.error(
            "contamination",
            "contamination must be 0.0 (auto) or in (0.0, 0.5], got "
            + String(contamination),
        )
    if (
        isnan(max_features)
        or isinf(max_features)
        or max_features <= 0.0
        or max_features > 1.0
    ):
        raise InvalidParameterError.error(
            "max_features",
            "max_features must be a finite value in (0.0, 1.0], got "
            + String(max_features),
        )


def resolve_max_samples(
    n_samples: Int, max_samples: Int, max_samples_ratio: Float64
) raises -> Int:
    """Returns the number of rows each tree draws.

    Auto (`max_samples == 0` and `max_samples_ratio == 0.0`) gives
    `min(256, N)`; a positive count is clamped to `N`; a ratio gives
    `Int(ratio * N)`.

    Raises:
        InvalidParameterError: If fewer than 2 rows would be drawn, since
            $c(1) = 0$ cannot normalise path lengths.
    """
    var n_draw: Int
    if max_samples > 0:
        n_draw = max_samples if max_samples < n_samples else n_samples
    elif max_samples_ratio > 0.0:
        n_draw = Int(max_samples_ratio * Float64(n_samples))
    else:
        n_draw = 256 if n_samples > 256 else n_samples
    if n_draw < 2:
        raise InvalidParameterError.error(
            "max_samples",
            "IsolationForest needs at least 2 samples per tree, got "
            + String(n_draw)
            + " from "
            + String(n_samples)
            + " training rows",
        )
    return n_draw


def resolve_n_features(n_features: Int, max_features: Float64) -> Int:
    """Returns `max(1, Int(max_features * D))`, clamped to `D`."""
    var n_feat = Int(max_features * Float64(n_features))
    if n_feat < 1:
        n_feat = 1
    if n_feat > n_features:
        n_feat = n_features
    return n_feat
