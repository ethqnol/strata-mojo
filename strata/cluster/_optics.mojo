from std.math import inf, isinf, floor, max, abs
from ..core.matrix import Matrix
from ..neighbors.kd_tree import KDTree
from ..neighbors.distance import (
    sqeuclidean_distance,
    euclidean_distance,
    manhattan_distance,
    chebyshev_distance,
    minkowski_distance,
    cosine_distance,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _kdtree_supports_metric(metric: String) -> Bool:
    """Return True if KDTree can index points under `metric`."""
    return (
        metric == "euclidean"
        or metric == "l2"
        or metric == "manhattan"
        or metric == "cityblock"
        or metric == "l1"
        or metric == "chebyshev"
    )


def _use_kdtree(algorithm: String, metric: String) -> Bool:
    """Decide whether neighbor queries go through a KDTree."""
    return algorithm == "kd_tree" or (
        algorithm == "auto" and _kdtree_supports_metric(metric)
    )


def _round_decimals[dtype: DType]() -> Int:
    """Return the decimal precision used to round distances for `dtype`.

    This is the number of decimal digits the floating type resolves
    (`floor(-log10(machine epsilon))`). Rounding to it makes reachability
    comparisons insensitive to the last-bit noise of the distance kernels.
    """
    comptime if dtype == DType.float64:
        return 15
    elif dtype == DType.float32:
        return 6
    elif dtype == DType.float16:
        return 3
    elif dtype == DType.bfloat16:
        return 2
    else:
        # 8-bit floats resolve less than one decimal digit.
        return 0


def _rint(y: Float64) -> Float64:
    """Round to the nearest integer, ties to even (IEEE `rint`)."""
    if isinf(y) or y != y:
        return y
    var lower = floor(y)
    # Exact for every finite double: the fractional part is representable.
    var frac = y - lower
    if frac > 0.5:
        return lower + 1.0
    if frac < 0.5:
        return lower
    var half = lower / 2.0
    if floor(half) == half:
        return lower
    return lower + 1.0


def _np_round(x: Float64, decimals: Int) -> Float64:
    """Round `x` to `decimals` places by scaling, `rint`, and unscaling.

    Infinities, NaN, and magnitudes at or above $2^{53}$ (already exact
    IEEE-754 integers with no fractional digits) pass through unchanged.
    """
    if (
        isinf(x)
        or x != x
        or x == 0.0
        or decimals <= 0
        or abs(x) >= 9007199254740992.0
    ):
        return x
    var scale: Float64 = 1.0
    for _ in range(decimals):
        scale *= 10.0
    var scaled = x * scale
    if isinf(scaled):
        return x
    return _rint(scaled) / scale


# Metric codes resolved once per call so the O(n^2) distance loops do not
# re-compare metric strings for every pair.
comptime _EUCLIDEAN = 0
comptime _SQEUCLIDEAN = 1
comptime _MANHATTAN = 2
comptime _CHEBYSHEV = 3
comptime _MINKOWSKI = 4
comptime _COSINE = 5


def _metric_code(metric: String) -> Int:
    """Map a validated metric name (or alias) to its kernel code."""
    if metric == "sqeuclidean":
        return _SQEUCLIDEAN
    if metric == "manhattan" or metric == "cityblock" or metric == "l1":
        return _MANHATTAN
    if metric == "chebyshev" or metric == "infinity" or metric == "max":
        return _CHEBYSHEV
    if metric == "minkowski":
        return _MINKOWSKI
    if metric == "cosine":
        return _COSINE
    return _EUCLIDEAN


def _pair_distance[
    dtype: DType
](
    X: Matrix[dtype], i: Int, Y: Matrix[dtype], j: Int, code: Int, p: Float64
) raises -> Float64:
    """Return the distance between X[i] and Y[j], rounded through `dtype`.

    Uses the same kernels as `row_distance` and `pairwise_distances`, so the
    values are bit-identical to theirs.
    """
    var d: Float64
    if code == _SQEUCLIDEAN:
        d = sqeuclidean_distance(X, i, Y, j)
    elif code == _MANHATTAN:
        d = manhattan_distance(X, i, Y, j)
    elif code == _CHEBYSHEV:
        d = chebyshev_distance(X, i, Y, j)
    elif code == _MINKOWSKI:
        d = minkowski_distance(X, i, Y, j, p)
    elif code == _COSINE:
        d = cosine_distance(X, i, Y, j)
    else:
        d = euclidean_distance(X, i, Y, j)
    return Float64(Scalar[dtype](d))


def _self_distance[
    dtype: DType
](X: Matrix[dtype], i: Int, j: Int, code: Int, p: Float64) raises -> Float64:
    """Return d(X[i], X[j]) with the self-distance pinned to exactly zero.

    Cosine can leave a last-bit residue for identical rows; a sample is
    always its own nearest neighbor at distance 0.
    """
    if i == j:
        return 0.0
    return _pair_distance[dtype](X, i, X, j, code, p)


def _rows_equal[
    dtype: DType
](X: Matrix[dtype], i: Int, Y: Matrix[dtype], j: Int) -> Bool:
    """Return True if X[i] and Y[j] are coordinate-wise identical."""
    for c in range(X.cols):
        if X[i, c] != Y[j, c]:
            return False
    return True


def _kth_smallest(mut values: List[Float64], k: Int) -> Float64:
    """Return the k-th smallest value (0-based) by in-place quickselect.

    Three-way partitioning keeps runs of equal distances (common on grids)
    linear instead of quadratic. `values` is reordered.
    """
    var lo = 0
    var hi = len(values) - 1
    while lo < hi:
        var pivot = values[(lo + hi) // 2]
        var lt = lo
        var i = lo
        var gt = hi
        while i <= gt:
            var v = values[i]
            if v < pivot:
                values[i] = values[lt]
                values[lt] = v
                lt += 1
                i += 1
            elif v > pivot:
                values[i] = values[gt]
                values[gt] = v
                gt -= 1
            else:
                i += 1
        if k < lt:
            hi = lt - 1
        elif k > gt:
            lo = gt + 1
        else:
            return pivot
    return values[k]


# ---------------------------------------------------------------------------
# Reachability graph
# ---------------------------------------------------------------------------


struct _OpticsGraph(Movable):
    """Cluster ordering, core distances, reachability and predecessors."""

    var ordering: List[Int]
    var core_distances: List[Float64]
    var reachability: List[Float64]
    var predecessor: List[Int]

    def __init__(
        out self,
        var ordering: List[Int],
        var core_distances: List[Float64],
        var reachability: List[Float64],
        var predecessor: List[Int],
    ):
        self.ordering = ordering^
        self.core_distances = core_distances^
        self.reachability = reachability^
        self.predecessor = predecessor^


def _finalize_core_distances(
    mut core: List[Float64], max_eps: Float64, decimals: Int
):
    """Mark core distances beyond `max_eps` undefined (inf), then round."""
    for i in range(len(core)):
        if core[i] > max_eps:
            core[i] = inf[DType.float64]()
        core[i] = _np_round(core[i], decimals)


def _core_distances_brute[
    dtype: DType
](X: Matrix[dtype], min_samples: Int, code: Int, p: Float64) raises -> List[
    Float64
]:
    """Return each sample's `min_samples`-th smallest distance (self included).

    One distance row is computed per sample and reused, so memory stays O(n).
    """
    var n = X.rows
    var core = List[Float64](capacity=n)
    var row = List[Float64](capacity=n)
    for _ in range(n):
        row.append(0.0)
    for i in range(n):
        for j in range(n):
            row[j] = _self_distance[dtype](X, i, j, code, p)
        core.append(_kth_smallest(row, min_samples - 1))
    return core^


def _core_distances_from_tree[
    dtype: DType
](tree: KDTree[dtype], X: Matrix[dtype], min_samples: Int) raises -> List[
    Float64
]:
    """Return each sample's `min_samples`-th nearest-neighbor distance."""
    var res = tree.query[dtype](X, k=min_samples)
    var n = X.rows
    var core = List[Float64](capacity=n)
    for i in range(n):
        core.append(Float64(res[0][i, min_samples - 1]))
    return core^


def _radius_neighborhoods[
    dtype: DType
](
    tree: KDTree[dtype],
    X: Matrix[dtype],
    max_eps: Float64,
    mut nbr_idx: List[List[Int]],
    mut nbr_dist: List[List[Float64]],
) raises:
    """Fill each sample's neighbors within `max_eps` and their distances.

    The tree compares radii in Float64 before distances are cast to `dtype`,
    so the search radius is widened slightly and the cast distances are then
    filtered with the same `<= max_eps` test as the brute-force path. This
    keeps both neighbor sources identical for low-precision dtypes.
    """
    var search_r = max_eps * 1.01
    if isinf(search_r):
        search_r = max_eps
    var res = tree.query_radius[dtype](X, search_r)
    var n = X.rows
    for i in range(n):
        var idx = List[Int]()
        var dist = List[Float64]()
        for k in range(len(res[1][i])):
            var d = Float64(res[0][i][k])
            if d <= max_eps:
                idx.append(res[1][i][k])
                dist.append(d)
        nbr_idx.append(idx^)
        nbr_dist.append(dist^)


def _next_point(reachability: List[Float64], processed: List[Bool]) -> Int:
    """Return the unprocessed sample with the smallest reachability.

    Ties (including all-inf) go to the smallest sample index.
    """
    var best = -1
    var best_r = inf[DType.float64]()
    for i in range(len(reachability)):
        if processed[i]:
            continue
        if best < 0 or reachability[i] < best_r:
            best = i
            best_r = reachability[i]
    return best


def _relax(
    point: Int,
    o: Int,
    d: Float64,
    core: List[Float64],
    decimals: Int,
    mut reachability: List[Float64],
    mut predecessor: List[Int],
):
    """Lower the reachability of unprocessed neighbor `o` through `point`.

    The candidate reachability is
    $r(o, p) = \\max(\\text{core}(p), d(p, o))$, rounded; it replaces the
    current value only on a strict improvement.
    """
    var r = _np_round(max(d, core[point]), decimals)
    if r < reachability[o]:
        reachability[o] = r
        predecessor[o] = point


def _compute_optics_graph[
    dtype: DType
](
    X: Matrix[dtype],
    min_samples: Int,
    max_eps: Float64,
    metric: String,
    p: Float64,
    algorithm: String,
) raises -> _OpticsGraph:
    """Compute the OPTICS ordering, core distances, reachability, predecessors.

    `X` must already be validated, non-empty and have at least `min_samples`
    rows. No dense distance matrix is built: without a radius tree, distance
    rows are computed on demand, so extra memory stays O(n).
    """
    var n = X.rows
    var decimals = _round_decimals[dtype]()
    var code = _metric_code(metric)
    var use_tree = _use_kdtree(algorithm, metric)
    # The tree's radius query needs a finite positive radius; otherwise
    # every sample is a neighbor candidate and rows are scanned directly.
    var radius_tree = use_tree and max_eps > 0.0 and not isinf(max_eps)

    var core: List[Float64]
    var nbr_idx = List[List[Int]]()
    var nbr_dist = List[List[Float64]]()
    if use_tree:
        # Same kernels and argument order as the brute rows, so the k-th
        # neighbor distance is bit-identical.
        var tree = KDTree[dtype](X, metric=metric)
        core = _core_distances_from_tree[dtype](tree, X, min_samples)
        if radius_tree:
            _radius_neighborhoods[dtype](tree, X, max_eps, nbr_idx, nbr_dist)
    else:
        core = _core_distances_brute[dtype](X, min_samples, code, p)
    _finalize_core_distances(core, max_eps, decimals)

    var reachability = List[Float64](capacity=n)
    var predecessor = List[Int](capacity=n)
    var processed = List[Bool](capacity=n)
    for _ in range(n):
        reachability.append(inf[DType.float64]())
        predecessor.append(-1)
        processed.append(False)
    var ordering = List[Int](capacity=n)

    for _ in range(n):
        var point = _next_point(reachability, processed)
        processed[point] = True
        ordering.append(point)
        if isinf(core[point]):
            continue
        if radius_tree:
            for k in range(len(nbr_idx[point])):
                var o = nbr_idx[point][k]
                if not processed[o]:
                    _relax(
                        point,
                        o,
                        nbr_dist[point][k],
                        core,
                        decimals,
                        reachability,
                        predecessor,
                    )
        else:
            for o in range(n):
                if processed[o]:
                    continue
                var d = _self_distance[dtype](X, point, o, code, p)
                if d <= max_eps:
                    _relax(
                        point, o, d, core, decimals, reachability, predecessor
                    )

    return _OpticsGraph(ordering^, core^, reachability^, predecessor^)


# ---------------------------------------------------------------------------
# DBSCAN-style extraction
# ---------------------------------------------------------------------------


def _extract_dbscan_labels(
    reachability: List[Float64],
    core_distances: List[Float64],
    ordering: List[Int],
    eps: Float64,
) -> List[Int]:
    """Cut the reachability plot at `eps` into DBSCAN-equivalent labels.

    Walking the ordering, a sample that is unreachable within `eps` but is
    itself a core point at `eps` opens a new cluster; unreachable non-core
    samples are noise.
    """
    var n = len(core_distances)
    var labels = List[Int](capacity=n)
    for _ in range(n):
        labels.append(0)
    var counter = 0
    for i in range(len(ordering)):
        var s = ordering[i]
        if reachability[s] > eps and core_distances[s] <= eps:
            counter += 1
        labels[s] = counter - 1
    for s in range(n):
        if reachability[s] > eps and not (core_distances[s] <= eps):
            labels[s] = -1
    return labels^


# ---------------------------------------------------------------------------
# Xi extraction
# ---------------------------------------------------------------------------


@fieldwise_init
struct _SteepDownArea(Copyable, Movable):
    """A steep downward area of the reachability plot.

    `start`/`end` are inclusive plot positions; `mib` is the maximum
    reachability seen between the end of the area and the current position.
    """

    var start: Int
    var end: Int
    var mib: Float64


def _extend_region(
    steep_point: List[Bool],
    xward_point: List[Bool],
    start: Int,
    min_samples: Int,
) -> Int:
    """Return the end of the steep area beginning at `start`.

    The area grows over steep points and may cross at most `min_samples`
    consecutive points that are neither steep nor moving the other way; it
    stops at the first point moving the other way.
    """
    var n = len(steep_point)
    var non_xward_points = 0
    var index = start
    var end = start
    while index < n:
        if steep_point[index]:
            non_xward_points = 0
            end = index
        elif not xward_point[index]:
            non_xward_points += 1
            if non_xward_points > min_samples:
                break
        else:
            return end
        index += 1
    return end


def _update_filter_sdas(
    sdas: List[_SteepDownArea],
    mib: Float64,
    xi_complement: Float64,
    reachability_plot: List[Float64],
) -> List[_SteepDownArea]:
    """Drop steep down areas whose start is too low for `mib`; update the rest.

    An area survives while
    $\\text{mib} \\le r(\\text{start}) (1 - \\xi)$; survivors take
    $\\max(\\text{mib}_D, \\text{mib})$. An infinite `mib` clears every area.
    """
    var res = List[_SteepDownArea]()
    if isinf(mib):
        return res^
    for i in range(len(sdas)):
        if mib <= reachability_plot[sdas[i].start] * xi_complement:
            var sda = sdas[i].copy()
            sda.mib = max(sda.mib, mib)
            res.append(sda^)
    return res^


def _correct_predecessor(
    reachability_plot: List[Float64],
    predecessor_plot: List[Int],
    ordering: List[Int],
    s: Int,
    e: Int,
) -> Tuple[Int, Int]:
    """Shrink cluster `[s, e]` from the right until its end is attached.

    The end is accepted once it is lower than the start, or once its
    predecessor lies inside the cluster. Returns `(-1, -1)` when no valid
    cluster remains.
    """
    var end = e
    while s < end:
        if reachability_plot[s] > reachability_plot[end]:
            return (s, end)
        var p_e = predecessor_plot[end]
        for i in range(s, end):
            if p_e == ordering[i]:
                return (s, end)
        end -= 1
    return (-1, -1)


def _xi_cluster(
    reachability_plot_in: List[Float64],
    predecessor_plot: List[Int],
    ordering: List[Int],
    xi: Float64,
    min_samples: Int,
    min_cluster_size: Int,
    predecessor_correction: Bool,
) -> List[List[Int]]:
    """Find xi-steep clusters as inclusive `[start, end]` ordering positions.

    Inputs are already in cluster order. Within one steep upward area the
    clusters are emitted smallest first, so the list is a post-order walk of
    the cluster hierarchy.
    """
    var n = len(reachability_plot_in)
    # A trailing inf closes clusters that run to the end of the plot.
    var plot = reachability_plot_in.copy()
    plot.append(inf[DType.float64]())

    var xi_complement = 1.0 - xi
    var steep_down_bound = 1.0 / xi_complement
    var steep_upward = List[Bool](capacity=n)
    var steep_downward = List[Bool](capacity=n)
    var downward = List[Bool](capacity=n)
    var upward = List[Bool](capacity=n)
    for i in range(n):
        # IEEE division: inf/inf is NaN (every comparison False), x/0 is inf.
        var ratio = plot[i] / plot[i + 1]
        steep_upward.append(ratio <= xi_complement)
        steep_downward.append(ratio >= steep_down_bound)
        downward.append(ratio > 1.0)
        upward.append(ratio < 1.0)

    var sdas = List[_SteepDownArea]()
    var clusters = List[List[Int]]()
    var index = 0
    var mib: Float64 = 0.0

    for steep_index in range(n):
        if not (steep_upward[steep_index] or steep_downward[steep_index]):
            continue
        # Skip points already absorbed into a discovered steep area.
        if steep_index < index:
            continue
        var seg_max = plot[index]
        for k in range(index + 1, steep_index + 1):
            seg_max = max(seg_max, plot[k])
        mib = max(mib, seg_max)

        if steep_downward[steep_index]:
            sdas = _update_filter_sdas(sdas, mib, xi_complement, plot)
            var d_end = _extend_region(
                steep_downward, upward, steep_index, min_samples
            )
            sdas.append(_SteepDownArea(steep_index, d_end, 0.0))
            index = d_end + 1
            mib = plot[index]
        else:
            sdas = _update_filter_sdas(sdas, mib, xi_complement, plot)
            var u_start = steep_index
            var u_end = _extend_region(
                steep_upward, downward, u_start, min_samples
            )
            index = u_end + 1
            mib = plot[index]

            var u_clusters = List[List[Int]]()
            for di in range(len(sdas)):
                var c_start = sdas[di].start
                var c_end = u_end
                var d_max = plot[sdas[di].start]
                var after_end = plot[c_end + 1]
                if after_end * xi_complement < sdas[di].mib:
                    continue
                if d_max * xi_complement >= after_end:
                    # Move the start right to the first point roughly level
                    # with the cluster's right edge.
                    while (
                        plot[c_start + 1] > after_end and c_start < sdas[di].end
                    ):
                        c_start += 1
                elif after_end * xi_complement >= d_max:
                    # Move the end left to the first point roughly level with
                    # the cluster's left edge.
                    while c_end > u_start and plot[c_end - 1] > d_max:
                        c_end -= 1

                if predecessor_correction:
                    var corrected = _correct_predecessor(
                        plot, predecessor_plot, ordering, c_start, c_end
                    )
                    c_start = corrected[0]
                    c_end = corrected[1]
                    if c_start < 0:
                        continue

                if c_end - c_start + 1 < min_cluster_size:
                    continue
                if c_start > sdas[di].end:
                    continue
                if c_end < u_start:
                    continue
                u_clusters.append([c_start, c_end])

            var k = len(u_clusters) - 1
            while k >= 0:
                clusters.append(u_clusters[k].copy())
                k -= 1

    return clusters^


def _extract_xi_labels(
    ordering: List[Int], clusters: List[List[Int]]
) -> List[Int]:
    """Label samples from xi clusters, earliest (smallest) clusters first.

    A cluster is labeled only if none of its positions is already taken,
    so each sample ends up in the smallest leaf cluster that contains it.
    """
    var n = len(ordering)
    var by_position = List[Int](capacity=n)
    for _ in range(n):
        by_position.append(-1)
    var label = 0
    for c in range(len(clusters)):
        var start = clusters[c][0]
        var end = clusters[c][1]
        var free = True
        for i in range(start, end + 1):
            if by_position[i] != -1:
                free = False
                break
        if free:
            for i in range(start, end + 1):
                by_position[i] = label
            label += 1
    var labels = List[Int](capacity=n)
    for _ in range(n):
        labels.append(-1)
    for i in range(n):
        labels[ordering[i]] = by_position[i]
    return labels^


def _cluster_optics_xi(
    reachability: List[Float64],
    predecessor: List[Int],
    ordering: List[Int],
    min_samples: Int,
    min_cluster_size: Int,
    xi: Float64,
    predecessor_correction: Bool,
) -> Tuple[List[Int], List[List[Int]]]:
    """Run xi extraction on per-sample arrays; inputs must be validated.

    `min_cluster_size` must already be resolved (no `-1`).
    """
    var n = len(ordering)
    var reach_plot = List[Float64](capacity=n)
    var pred_plot = List[Int](capacity=n)
    for i in range(n):
        reach_plot.append(reachability[ordering[i]])
        pred_plot.append(predecessor[ordering[i]])
    var clusters = _xi_cluster(
        reach_plot,
        pred_plot,
        ordering,
        xi,
        min_samples,
        min_cluster_size,
        predecessor_correction,
    )
    var labels = _extract_xi_labels(ordering, clusters)
    return (labels^, clusters^)


def _count_clusters(labels: List[Int]) -> Int:
    """Return the number of distinct non-negative labels."""
    var max_label = -1
    for i in range(len(labels)):
        if labels[i] > max_label:
            max_label = labels[i]
    if max_label < 0:
        return 0
    var seen = List[Bool](capacity=max_label + 1)
    for _ in range(max_label + 1):
        seen.append(False)
    var count = 0
    for i in range(len(labels)):
        var lab = labels[i]
        if lab >= 0 and not seen[lab]:
            seen[lab] = True
            count += 1
    return count


# ---------------------------------------------------------------------------
# Out-of-sample assignment
# ---------------------------------------------------------------------------


def _exact_match(labels: List[Int], d: Float64, same_row: Bool, o: Int) -> Bool:
    """Return True if clustered fitted sample `o` coincides with the query."""
    return labels[o] >= 0 and (d == 0.0 or same_row)


def _predict_dbscan[
    dtype: DType
](
    X_query: Matrix[dtype],
    fit_X: Matrix[dtype],
    labels: List[Int],
    core_distances: List[Float64],
    eps: Float64,
    metric: String,
    p: Float64,
) raises -> List[Int]:
    """Give each query the label of its nearest `eps`-core sample within eps.

    A query that coincides with a clustered fitted sample (distance exactly
    0, or identical coordinates) takes that sample's label, smallest index
    first. Otherwise candidates are fitted samples with `core <= eps` and a
    cluster label; ties go to the smallest fitted index and no candidate
    within eps means noise.
    """
    var code = _metric_code(metric)
    var n_fit = len(labels)
    var preds = List[Int](capacity=X_query.rows)
    for q in range(X_query.rows):
        var exact = -1
        var best = -1
        var best_d = inf[DType.float64]()
        for o in range(n_fit):
            if labels[o] < 0:
                continue
            var d = _pair_distance[dtype](X_query, q, fit_X, o, code, p)
            if _exact_match(
                labels, d, _rows_equal[dtype](X_query, q, fit_X, o), o
            ):
                exact = o
                break
            if core_distances[o] <= eps and (best < 0 or d < best_d):
                best = o
                best_d = d
        if exact >= 0:
            preds.append(labels[exact])
        elif best >= 0 and best_d <= eps:
            preds.append(labels[best])
        else:
            preds.append(-1)
    return preds^


def _xi_cluster_thresholds(
    labels: List[Int],
    reachability: List[Float64],
    ordering: List[Int],
    n_labels: Int,
) -> List[Float64]:
    """Return each cluster's largest internal reachability, or -inf if none.

    The member that comes first in the ordering is skipped: its reachability
    is the jump into the cluster, not a distance inside it.
    """
    var thr = List[Float64](capacity=n_labels)
    var seen = List[Bool](capacity=n_labels)
    for _ in range(n_labels):
        thr.append(-inf[DType.float64]())
        seen.append(False)
    for i in range(len(ordering)):
        var s = ordering[i]
        var lab = labels[s]
        if lab < 0:
            continue
        if not seen[lab]:
            seen[lab] = True
            continue
        var r = reachability[s]
        if not isinf(r) and r > thr[lab]:
            thr[lab] = r
    return thr^


def _predict_xi[
    dtype: DType
](
    X_query: Matrix[dtype],
    fit_X: Matrix[dtype],
    labels: List[Int],
    core_distances: List[Float64],
    reachability: List[Float64],
    ordering: List[Int],
    metric: String,
    p: Float64,
) raises -> List[Int]:
    """Assign queries to xi clusters by reachability from fitted core samples.

    A query that coincides with a clustered fitted sample (distance exactly
    0, or identical coordinates) takes that sample's label, smallest index
    first. Otherwise the clustered core sample minimizing
    $r = \\max(\\text{core}(o), d(q, o))$ is chosen (ties: smallest index);
    the query joins that sample's cluster if `r` does not exceed the
    cluster's largest internal reachability, otherwise it is noise.
    """
    var decimals = _round_decimals[dtype]()
    var code = _metric_code(metric)
    var n_fit = len(labels)
    var n_labels = 0
    for o in range(n_fit):
        if labels[o] + 1 > n_labels:
            n_labels = labels[o] + 1
    var thr = _xi_cluster_thresholds(labels, reachability, ordering, n_labels)

    var preds = List[Int](capacity=X_query.rows)
    for q in range(X_query.rows):
        var exact = -1
        var best = -1
        var best_r = inf[DType.float64]()
        for o in range(n_fit):
            if labels[o] < 0:
                continue
            var d = _pair_distance[dtype](X_query, q, fit_X, o, code, p)
            if _exact_match(
                labels, d, _rows_equal[dtype](X_query, q, fit_X, o), o
            ):
                exact = o
                break
            if isinf(core_distances[o]):
                continue
            # Rounded like fitted reachability so the comparison with the
            # cluster thresholds uses the same precision.
            var r = _np_round(max(core_distances[o], d), decimals)
            if best < 0 or r < best_r:
                best = o
                best_r = r
        if exact >= 0:
            preds.append(labels[exact])
        elif best >= 0 and best_r <= thr[labels[best]]:
            preds.append(labels[best])
        else:
            preds.append(-1)
    return preds^
