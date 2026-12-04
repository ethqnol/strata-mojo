from std.math import inf, isinf, isnan
from ..core.matrix import Matrix
from ..exceptions.errors import InvalidParameterError
from ..neighbors.kd_tree import KDTree
from ..neighbors.distance import (
    euclidean_distance,
    sqeuclidean_distance,
    manhattan_distance,
    chebyshev_distance,
    minkowski_distance,
    cosine_distance,
    _validate_metric_and_p,
)

comptime _EUCLIDEAN = 0
comptime _SQEUCLIDEAN = 1
comptime _MANHATTAN = 2
comptime _CHEBYSHEV = 3
comptime _MINKOWSKI = 4
comptime _COSINE = 5


def _validate_metric(metric: String, p: Float64) raises:
    """Check a metric name, and that a Minkowski order is finite and >= 1."""
    _validate_metric_and_p(metric, p)
    if metric == "minkowski" and (isnan(p) or isinf(p)):
        raise InvalidParameterError.error(
            "p", "minkowski distance requires a finite p, got " + String(p)
        )


def _check_finite_after_cast[
    dtype: DType
](X: Matrix[dtype], caller: String) raises:
    """Reject inputs whose values overflow the estimator's compute_dtype."""
    for i in range(X.rows * X.cols):
        if isinf(X.data[i]):
            raise InvalidParameterError.error(
                "X",
                caller
                + ": input values exceed the range of compute_dtype "
                + String(dtype),
            )


def _metric_id(metric: String, p: Float64) raises -> Int:
    """Validate a metric name and map it to an integer id for hot loops."""
    _validate_metric(metric, p)
    if metric == "euclidean" or metric == "l2":
        return _EUCLIDEAN
    if metric == "sqeuclidean":
        return _SQEUCLIDEAN
    if metric == "manhattan" or metric == "cityblock" or metric == "l1":
        return _MANHATTAN
    if metric == "chebyshev" or metric == "infinity" or metric == "max":
        return _CHEBYSHEV
    if metric == "minkowski":
        return _MINKOWSKI
    return _COSINE


def _distance[
    dtype: DType
](
    X: Matrix[dtype],
    i: Int,
    Y: Matrix[dtype],
    j: Int,
    metric_id: Int,
    p: Float64,
) raises -> Float64:
    """Distance between X[i] and Y[j] under a metric id from _metric_id."""
    if metric_id == _EUCLIDEAN:
        return euclidean_distance(X, i, Y, j)
    if metric_id == _SQEUCLIDEAN:
        return sqeuclidean_distance(X, i, Y, j)
    if metric_id == _MANHATTAN:
        return manhattan_distance(X, i, Y, j)
    if metric_id == _CHEBYSHEV:
        return chebyshev_distance(X, i, Y, j)
    if metric_id == _MINKOWSKI:
        return minkowski_distance(X, i, Y, j, p)
    return cosine_distance(X, i, Y, j)


def _is_kdtree_metric(metric: String) -> Bool:
    return (
        metric == "euclidean"
        or metric == "l2"
        or metric == "manhattan"
        or metric == "cityblock"
        or metric == "l1"
        or metric == "chebyshev"
    )


def _validate_algorithm(algorithm: String, metric: String) raises:
    """Check a neighbor-search algorithm name against the chosen metric."""
    if algorithm != "auto" and algorithm != "kd_tree" and algorithm != "brute":
        raise InvalidParameterError.error(
            "algorithm",
            "algorithm must be 'auto', 'kd_tree', or 'brute', got '"
            + algorithm
            + "'",
        )
    if algorithm == "kd_tree" and not _is_kdtree_metric(metric):
        raise InvalidParameterError.error(
            "metric",
            "metric '"
            + metric
            + "' is not supported by KDTree. Use algorithm='brute' or 'auto'.",
        )


def _core_distances[
    dtype: DType
](
    X: Matrix[dtype],
    k: Int,
    metric: String,
    p: Float64,
    algorithm: String,
) raises -> List[Float64]:
    """Distance from each sample to its k-th nearest neighbor, counting itself.

    Args:
        X: Samples of shape $(N, D)$.
        k: Neighbor rank, $1 \\le k \\le N$. k=1 gives 0 for every sample.
        metric: Distance metric name.
        p: Minkowski order when metric='minkowski'.
        algorithm: 'auto', 'kd_tree', or 'brute'.

    Returns:
        List[Float64]: Core distance of each sample, in float64 on both paths.
    """
    var n = X.rows
    var core = List[Float64](length=n, fill=0.0)
    var use_kdtree = algorithm == "kd_tree" or (
        algorithm == "auto" and _is_kdtree_metric(metric)
    )
    if use_kdtree:
        var X64 = X.cast[DType.float64]()
        var tree = KDTree[DType.float64](X64, metric=metric)
        var res = tree.query[DType.float64](X64, k=k)
        for i in range(n):
            core[i] = Float64(res[0][i, k - 1])
        return core^

    var metric_id = _metric_id(metric, p)
    var row = List[Float64](length=n, fill=0.0)
    for i in range(n):
        for j in range(n):
            row[j] = 0.0 if i == j else _distance(X, i, X, j, metric_id, p)
            if isnan(row[j]):
                row[j] = inf[DType.float64]()
        sort(row)
        core[i] = row[k - 1]
    return core^


def _predict_within_radius[
    dtype: DType
](
    X_fit: Matrix[dtype],
    labels: List[Int],
    radii: List[Float64],
    X: Matrix[dtype],
    metric: String,
    p: Float64,
) raises -> List[Int]:
    """Label queries by the closest clustered training sample that reaches them.

    A training sample s reaches a query q when it has a label other than -1
    and $d(q, s) \\le r_s$. Each query takes the label of the closest sample
    that reaches it (lowest index on ties), or -1 if none does.

    Args:
        X_fit: Training samples of shape $(N, D)$.
        labels: Cluster label of each training sample (-1 is noise).
        radii: Reach radius of each training sample; negative excludes it.
        X: Queries of shape $(M, D)$.
        metric: Distance metric name.
        p: Minkowski order when metric='minkowski'.

    Returns:
        List[Int]: Predicted label of each query.
    """
    var metric_id = _metric_id(metric, p)
    var preds = List[Int](capacity=X.rows)
    for q in range(X.rows):
        var best = -1
        var best_dist = inf[DType.float64]()
        for s in range(X_fit.rows):
            if labels[s] < 0 or radii[s] < 0.0:
                continue
            var dist = _distance(X, q, X_fit, s, metric_id, p)
            if dist <= radii[s] and dist < best_dist:
                best_dist = dist
                best = s
        preds.append(labels[best] if best >= 0 else -1)
    return preds^
