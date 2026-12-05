from std.math import exp2, log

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
