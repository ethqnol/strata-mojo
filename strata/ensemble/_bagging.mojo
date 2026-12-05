from std.math import isnan, isinf, nan
from ..core.matrix import Matrix
from ..utils.random import PRNG
from ..exceptions.errors import InvalidParameterError, DimensionMismatchError


def validate_bagging_params(
    n_estimators: Int,
    max_samples: Float64,
    max_features: Float64,
    bootstrap: Bool,
    oob_score: Bool,
) raises:
    """Validates the hyperparameters shared by the bagging estimators."""
    if n_estimators < 1:
        raise InvalidParameterError.error(
            "n_estimators",
            "n_estimators must be >= 1, got " + String(n_estimators),
        )
    if (
        isnan(max_samples)
        or isinf(max_samples)
        or max_samples <= 0.0
        or max_samples > 1.0
    ):
        raise InvalidParameterError.error(
            "max_samples",
            "max_samples must be a finite value in (0.0, 1.0], got "
            + String(max_samples),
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
    if oob_score and not bootstrap:
        raise InvalidParameterError.error(
            "oob_score", "oob_score=True requires bootstrap=True"
        )


def resolve_draw_counts(
    n_samples: Int, n_features: Int, max_samples: Float64, max_features: Float64
) raises -> Tuple[Int, Int]:
    """Returns (rows drawn per member, columns drawn per member).

    Rows use truncation `Int(max_samples * N)` and must be at least 1; columns
    are clamped to at least 1.
    """
    var n_draw = Int(max_samples * Float64(n_samples))
    if n_draw < 1:
        raise InvalidParameterError.error(
            "max_samples",
            "max_samples="
            + String(max_samples)
            + " draws "
            + String(n_draw)
            + " samples from "
            + String(n_samples)
            + "; at least 1 sample is required",
        )
    if n_draw > n_samples:
        n_draw = n_samples
    var n_feat = Int(max_features * Float64(n_features))
    if n_feat < 1:
        n_feat = 1
    if n_feat > n_features:
        n_feat = n_features
    return (n_draw, n_feat)


def draw_indices(
    n_population: Int, n_draw: Int, replace: Bool, mut rng: PRNG
) -> List[Int]:
    """Draws `n_draw` indices from `[0, n_population)`.

    With replacement each draw is uniform and independent, kept in draw order.
    Without replacement selection sampling visits the population in order and
    keeps each index with probability needed / remaining, so the result is
    distinct and ascending; drawing the whole population returns `0..n-1`.
    Requires `0 <= n_draw` and, without replacement, `n_draw <= n_population`.
    """
    var out = List[Int](capacity=n_draw)
    if replace:
        for _ in range(n_draw):
            out.append(rng.next_int(n_population))
        return out^

    var needed = n_draw
    for t in range(n_population):
        if needed == 0:
            break
        var remaining = n_population - t
        if rng.next_int(remaining) < needed:
            out.append(t)
            needed -= 1
    return out^


def sorted_copy(indices: List[Int]) -> List[Int]:
    """Returns an ascending-sorted copy of `indices`."""
    var out = indices.copy()
    sort(out)
    return out^


def gather[
    dtype: DType
](X: Matrix[dtype], rows: List[Int], cols: List[Int]) -> Matrix[dtype]:
    """Builds the submatrix `X[rows][:, cols]` in a single pass.

    Indices must already be in range; they are taken in the given order.
    """
    var n_r = len(rows)
    var n_c = len(cols)
    var out = Matrix[dtype](n_r, n_c)
    for i in range(n_r):
        var src = rows[i] * X.cols
        var dst = i * n_c
        for j in range(n_c):
            out.data[dst + j] = X.data[src + cols[j]]
    return out^


def gather_cols[
    dtype: DType
](X: Matrix[dtype], cols: List[Int]) -> Matrix[dtype]:
    """Builds the submatrix `X[:, cols]` keeping every row."""
    var n_c = len(cols)
    var out = Matrix[dtype](X.rows, n_c)
    for i in range(X.rows):
        var src = i * X.cols
        var dst = i * n_c
        for j in range(n_c):
            out.data[dst + j] = X.data[src + cols[j]]
    return out^


def in_bag_mask(n_samples: Int, samples: List[Int]) -> List[Bool]:
    """Returns a length-`n_samples` mask that is True for every drawn row."""
    var mask = List[Bool](capacity=n_samples)
    for _ in range(n_samples):
        mask.append(False)
    for i in range(len(samples)):
        mask[samples[i]] = True
    return mask^


def present_classes(
    y_encoded: List[Int], samples: List[Int], n_classes: Int
) -> List[Int]:
    """Returns the ascending encoded classes that occur in `y_encoded[samples]`.
    """
    var seen = List[Bool](capacity=n_classes)
    for _ in range(n_classes):
        seen.append(False)
    for i in range(len(samples)):
        seen[y_encoded[samples[i]]] = True
    var out = List[Int]()
    for k in range(n_classes):
        if seen[k]:
            out.append(k)
    return out^


def add_aligned_proba[
    dtype: DType
](
    mut acc: Matrix[DType.float64],
    proba: Matrix[dtype],
    present: List[Int],
    target_rows: List[Int],
) raises:
    """Adds a member's probabilities into the full-width accumulator.

    Column `j` of `proba` belongs to encoded class `present[j]`; row `r` of
    `proba` is added to row `target_rows[r]` of `acc`. Classes the member never
    saw receive nothing.

    Raises:
        DimensionMismatchError: If the member's output shape does not match.
    """
    if proba.cols != len(present) or proba.rows != len(target_rows):
        raise DimensionMismatchError.error(
            "member predict_proba of shape ("
            + String(len(target_rows))
            + ", "
            + String(len(present))
            + ")",
            "(" + String(proba.rows) + ", " + String(proba.cols) + ")",
            "bagging probability alignment",
        )
    for r in range(proba.rows):
        var dst = target_rows[r]
        for j in range(proba.cols):
            acc[dst, present[j]] += Float64(proba[r, j])


def argmax_row(M: Matrix[DType.float64], r: Int) -> Int:
    """Returns the column of the largest entry in row `r`; ties pick the lowest.
    """
    var best = 0
    var best_v = M[r, 0]
    for c in range(1, M.cols):
        if M[r, c] > best_v:
            best_v = M[r, c]
            best = c
    return best


def r2_from_lists(y_true: List[Float64], y_pred: List[Float64]) -> Float64:
    """Returns the coefficient of determination for equal-length lists.

    Returns NaN when `len(y_true) < 2` or any input contains NaN. A constant
    `y_true` with at least two samples yields 1.0 for a perfect fit and 0.0
    otherwise.
    """
    var n = len(y_true)
    if n < 2:
        return nan[DType.float64]()
    var mean: Float64 = 0.0
    for i in range(n):
        mean += y_true[i]
    mean /= Float64(n)
    var ss_res: Float64 = 0.0
    var ss_tot: Float64 = 0.0
    for i in range(n):
        var res = y_true[i] - y_pred[i]
        ss_res += res * res
        var tot = y_true[i] - mean
        ss_tot += tot * tot
    if isnan(ss_res) or isnan(ss_tot):
        return nan[DType.float64]()
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot
