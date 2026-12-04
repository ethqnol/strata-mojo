from std.math import abs, inf, isinf, isnan, max, round
from ..base.estimator import Clusterer
from ..core.matrix import Matrix
from ..utils.validation import (
    check_array,
    check_floating_dtype,
    check_is_fitted,
)
from ..exceptions.errors import (
    InvalidParameterError,
    DimensionMismatchError,
)
from ._density import (
    _metric_id,
    _distance,
    _validate_metric,
    _validate_algorithm,
    _check_finite_after_cast,
    _core_distances,
    _predict_within_radius,
)


def _round15(x: Float64) -> Float64:
    """Round to 15 decimals so equal reachabilities compare equal despite FP noise.
    """
    # Beyond 2^53 / 1e15 every double is already a multiple of 1e-15.
    if isinf(x) or abs(x) > 1e16:
        return x
    return round(x * 1e15) / 1e15


def _extend_region(
    steep_point: List[Bool],
    xward_point: List[Bool],
    start: Int,
    min_samples: Int,
) -> Int:
    """Last index of the maximal steep region that starts at start.

    The region may contain at most min_samples consecutive points that are
    neither steep nor moving in the opposite direction; it ends at the first
    point that moves the opposite way.
    """
    var n = len(steep_point)
    var non_xward = 0
    var index = start
    var end = start
    while index < n:
        if steep_point[index]:
            non_xward = 0
            end = index
        elif not xward_point[index]:
            non_xward += 1
            if non_xward > min_samples:
                break
        else:
            return end
        index += 1
    return end


def _correct_predecessor(
    reach: List[Float64],
    pred_plot: List[Int],
    ordering: List[Int],
    s: Int,
    mut e: Int,
) -> Bool:
    """Shrink a cluster's end until its last point's predecessor lies inside it.

    Implements Algorithm 2 of Schubert & Gertz (2018). Returns False when no
    valid end remains.
    """
    while s < e:
        if reach[s] > reach[e]:
            return True
        var p_e = pred_plot[e]
        for i in range(s, e):
            if p_e == ordering[i]:
                return True
        e -= 1
    return False


def _xi_cluster(
    reach_plot: List[Float64],
    pred_plot: List[Int],
    ordering: List[Int],
    xi: Float64,
    min_samples: Int,
    min_cluster_size: Int,
    predecessor_correction: Bool,
) -> List[Int]:
    """Extract Xi-steep clusters from a reachability plot.

    Follows Figure 19 of Ankerst et al. (1999) with scikit-learn's corrections
    to Definitions 9 and 11.

    Args:
        reach_plot: Reachability distances in OPTICS order.
        pred_plot: Predecessors in OPTICS order.
        ordering: OPTICS ordering of sample indices.
        xi: Minimum relative steepness of cluster boundaries.
        min_samples: Maximum run of non-steep points inside a steep area.
        min_cluster_size: Minimum number of samples in a cluster.
        predecessor_correction: Whether to apply predecessor correction.

    Returns:
        List[Int]: Flattened [start, end] pairs (inclusive positions in the
        plot), smaller clusters before the clusters enclosing them.
    """
    var n = len(reach_plot)
    var reach = reach_plot.copy()
    reach.append(inf[DType.float64]())

    var xi_complement = 1.0 - xi
    var steep_upward = List[Bool](length=n, fill=False)
    var steep_downward = List[Bool](length=n, fill=False)
    var upward = List[Bool](length=n, fill=False)
    var downward = List[Bool](length=n, fill=False)
    for i in range(n):
        # NaN ratios (inf/inf, 0/0) compare false everywhere, as in NumPy.
        var ratio = reach[i] / reach[i + 1]
        steep_upward[i] = ratio <= xi_complement
        steep_downward[i] = ratio >= 1.0 / xi_complement
        downward[i] = ratio > 1.0
        upward[i] = ratio < 1.0

    # Steep down areas as parallel lists: start, end, max-in-between.
    var sda_start = List[Int]()
    var sda_end = List[Int]()
    var sda_mib = List[Float64]()
    var clusters = List[Int]()
    var index = 0
    var mib: Float64 = 0.0

    for steep_index in range(n):
        if not (steep_upward[steep_index] or steep_downward[steep_index]):
            continue
        if steep_index < index:
            continue

        for i in range(index, steep_index + 1):
            mib = max(mib, reach[i])

        # Drop steep down areas that the new maximum makes too shallow.
        if isinf(mib):
            sda_start.clear()
            sda_end.clear()
            sda_mib.clear()
        else:
            var keep_start = List[Int]()
            var keep_end = List[Int]()
            var keep_mib = List[Float64]()
            for t in range(len(sda_start)):
                if mib <= reach[sda_start[t]] * xi_complement:
                    keep_start.append(sda_start[t])
                    keep_end.append(sda_end[t])
                    keep_mib.append(max(sda_mib[t], mib))
            sda_start = keep_start^
            sda_end = keep_end^
            sda_mib = keep_mib^

        if steep_downward[steep_index]:
            var d_end = _extend_region(
                steep_downward, upward, steep_index, min_samples
            )
            sda_start.append(steep_index)
            sda_end.append(d_end)
            sda_mib.append(0.0)
            index = d_end + 1
            mib = reach[index]
            continue

        var u_start = steep_index
        var u_end = _extend_region(steep_upward, downward, u_start, min_samples)
        index = u_end + 1
        mib = reach[index]

        var found = List[Int]()
        for t in range(len(sda_start)):
            var c_start = sda_start[t]
            var c_end = u_end

            if reach[c_end + 1] * xi_complement < sda_mib[t]:
                continue

            # Definition 11, criterion 4: align the shallower boundary.
            var d_max = reach[sda_start[t]]
            if d_max * xi_complement >= reach[c_end + 1]:
                while (
                    c_start < sda_end[t]
                    and reach[c_start + 1] > reach[c_end + 1]
                ):
                    c_start += 1
            elif reach[c_end + 1] * xi_complement >= d_max:
                while c_end > u_start and reach[c_end - 1] > d_max:
                    c_end -= 1

            if predecessor_correction:
                if not _correct_predecessor(
                    reach, pred_plot, ordering, c_start, c_end
                ):
                    continue

            if c_end - c_start + 1 < min_cluster_size:
                continue
            if c_start > sda_end[t]:
                continue
            if c_end < u_start:
                continue
            found.append(c_start)
            found.append(c_end)

        # Clusters found later in this loop enclose earlier ones: emit them last.
        var m = len(found) // 2
        for t in range(m - 1, -1, -1):
            clusters.append(found[2 * t])
            clusters.append(found[2 * t + 1])

    return clusters^


def _extract_xi_labels(ordering: List[Int], clusters: List[Int]) -> List[Int]:
    """Label each sample by the first (smallest) cluster that covers it alone.
    """
    var n = len(ordering)
    var plot_labels = List[Int](length=n, fill=-1)
    var label = 0
    for t in range(len(clusters) // 2):
        var s = clusters[2 * t]
        var e = clusters[2 * t + 1]
        var taken = False
        for i in range(s, e + 1):
            if plot_labels[i] != -1:
                taken = True
                break
        if taken:
            continue
        for i in range(s, e + 1):
            plot_labels[i] = label
        label += 1

    var labels = List[Int](length=n, fill=-1)
    for i in range(n):
        labels[ordering[i]] = plot_labels[i]
    return labels^


def _extract_dbscan_labels(
    reachability: List[Float64],
    core_distances: List[Float64],
    ordering: List[Int],
    eps: Float64,
) -> List[Int]:
    """DBSCAN-equivalent labels at radius eps from an OPTICS ordering.

    A new cluster starts at every point in the ordering that is a core point at
    eps but is not reachable within eps. Points that are neither become noise.
    """
    var n = len(ordering)
    var labels = List[Int](length=n, fill=-1)
    var current = -1
    for t in range(n):
        var i = ordering[t]
        var far = reachability[i] > eps
        var near_core = core_distances[i] <= eps
        if far and near_core:
            current += 1
        labels[i] = -1 if (far and not near_core) else current
    return labels^


struct OPTICS[compute_dtype: DType = DType.float64](
    Clusterer, Copyable, Movable
):
    """Ordering Points To Identify the Clustering Structure (OPTICS).

    Orders samples so that spatially close points become neighbors in the
    ordering, and records for each sample its reachability distance:

    $$
    r(o) = \\max\\left(c(p), d(p, o)\\right)
    $$

    where $p$ is the processed sample that last lowered $r(o)$ and $c(p)$ is the
    distance from $p$ to its min_samples-th nearest neighbor (counting $p$).
    Valleys in the reachability plot are clusters; they are extracted either
    with the Xi steepness method or at a fixed DBSCAN radius eps.

    Parameters:
        compute_dtype: Precision for coordinates. Default DType.float64.

    Args:
        min_samples: Neighborhood size (counting the sample) for a core point. Default 5.
        max_eps: Largest neighborhood radius considered. Default infinity.
        metric: Distance metric ('euclidean', 'l2', 'sqeuclidean', 'manhattan',
            'cityblock', 'l1', 'chebyshev', 'infinity', 'max', 'minkowski',
            'cosine'). Default 'euclidean'.
        p: Order of the Minkowski metric when metric='minkowski'. Default 2.0.
        cluster_method: Extraction method ('xi' or 'dbscan'). Default 'xi'.
        eps: Radius for cluster_method='dbscan'. Negative means max_eps. Default -1.0.
        xi: Minimum relative steepness of a cluster boundary, in [0, 1]. Default 0.05.
        predecessor_correction: Whether Xi clusters are corrected using
            predecessors. Default True.
        min_cluster_size: Minimum Xi cluster size; -1 means min_samples. Default -1.
        algorithm: Core-distance search ('auto', 'kd_tree', 'brute'). Default 'auto'.

    Attributes:
        labels_: Cluster label of each training sample; noise is -1.
        reachability_: Reachability distance of each sample, indexed by sample.
            The first sample of every connected region is infinite.
        ordering_: Sample indices in OPTICS order.
        core_distances_: Core distance of each sample; infinite above max_eps.
        predecessor_: Sample that set each reachability distance, or -1.
        cluster_hierarchy_: Xi clusters as [start, end] rows of inclusive
            positions in ordering_, smaller clusters first. Empty for 'dbscan'.
        n_features_in_: Number of features seen during fit.
        is_fitted: Boolean flag indicating if estimator has been fitted.

    Raises:
        InvalidParameterError: If a parameter is out of range or a name is unknown.

    Examples:
        ```mojo
        from strata.cluster import OPTICS
        from strata.core import Matrix

        var X = Matrix[DType.float64](8, 1)
        for i in range(4):
            X[i, 0] = Float64(i)
            X[i + 4, 0] = Float64(i + 13)

        var optics = OPTICS(min_samples=2)
        var labels = optics.fit_predict(X)
        # labels: [0, 0, 0, 0, 1, 1, 1, 1]
        ```
    """

    var min_samples: Int
    var max_eps: Float64
    var metric: String
    var p: Float64
    var cluster_method: String
    var eps: Float64
    var xi: Float64
    var predecessor_correction: Bool
    var min_cluster_size: Int
    var algorithm: String

    var labels_: List[Int]
    var reachability_: List[Float64]
    var ordering_: List[Int]
    var core_distances_: List[Float64]
    var predecessor_: List[Int]
    var cluster_hierarchy_: Matrix[DType.int64]
    var n_features_in_: Int
    var is_fitted: Bool
    var _fit_X: Matrix[Self.compute_dtype]

    def __init__(
        out self,
        min_samples: Int = 5,
        max_eps: Float64 = inf[DType.float64](),
        metric: String = "euclidean",
        p: Float64 = 2.0,
        cluster_method: String = "xi",
        eps: Float64 = -1.0,
        xi: Float64 = 0.05,
        predecessor_correction: Bool = True,
        min_cluster_size: Int = -1,
        algorithm: String = "auto",
    ) raises:
        """Initialize OPTICS with hyperparameters.

        Args:
            min_samples: Neighborhood size for a core point (>= 2). Default 5.
            max_eps: Largest neighborhood radius considered (>= 0). Default infinity.
            metric: Distance metric. Default 'euclidean'.
            p: Minkowski order. Default 2.0.
            cluster_method: 'xi' or 'dbscan'. Default 'xi'.
            eps: DBSCAN radius; negative means max_eps. Default -1.0.
            xi: Boundary steepness in [0, 1]. Default 0.05.
            predecessor_correction: Correct Xi clusters by predecessor. Default True.
            min_cluster_size: Minimum Xi cluster size (>= 2), or -1. Default -1.
            algorithm: 'auto', 'kd_tree', or 'brute'. Default 'auto'.

        Raises:
            InvalidParameterError: If a parameter is out of range or a name is unknown.
        """
        check_floating_dtype[Self.compute_dtype, "OPTICS"]()
        if min_samples < 2:
            raise InvalidParameterError.error(
                "min_samples",
                "min_samples must be >= 2, got " + String(min_samples),
            )
        if not (max_eps >= 0.0):
            raise InvalidParameterError.error(
                "max_eps", "max_eps must be >= 0, got " + String(max_eps)
            )
        _validate_metric(metric, p)
        if cluster_method != "xi" and cluster_method != "dbscan":
            raise InvalidParameterError.error(
                "cluster_method",
                "cluster_method must be 'xi' or 'dbscan', got '"
                + cluster_method
                + "'",
            )
        if isnan(eps):
            raise InvalidParameterError.error("eps", "eps must not be NaN")
        if eps > max_eps:
            raise InvalidParameterError.error(
                "eps",
                "eps ("
                + String(eps)
                + ") must not exceed max_eps ("
                + String(max_eps)
                + ")",
            )
        if not (xi >= 0.0 and xi <= 1.0):
            raise InvalidParameterError.error(
                "xi", "xi must be in [0, 1], got " + String(xi)
            )
        if min_cluster_size != -1 and min_cluster_size < 2:
            raise InvalidParameterError.error(
                "min_cluster_size",
                "min_cluster_size must be >= 2 or -1, got "
                + String(min_cluster_size),
            )
        _validate_algorithm(algorithm, metric)

        self.min_samples = min_samples
        self.max_eps = max_eps
        self.metric = metric
        self.p = p
        self.cluster_method = cluster_method
        self.eps = eps
        self.xi = xi
        self.predecessor_correction = predecessor_correction
        self.min_cluster_size = min_cluster_size
        self.algorithm = algorithm

        self.labels_ = List[Int]()
        self.reachability_ = List[Float64]()
        self.ordering_ = List[Int]()
        self.core_distances_ = List[Float64]()
        self.predecessor_ = List[Int]()
        self.cluster_hierarchy_ = Matrix[DType.int64](0, 2)
        self.n_features_in_ = 0
        self.is_fitted = False
        self._fit_X = Matrix[Self.compute_dtype](0, 0)

    def __init__(out self, *, copy: Self):
        """Copy constructor."""
        self.min_samples = copy.min_samples
        self.max_eps = copy.max_eps
        self.metric = copy.metric
        self.p = copy.p
        self.cluster_method = copy.cluster_method
        self.eps = copy.eps
        self.xi = copy.xi
        self.predecessor_correction = copy.predecessor_correction
        self.min_cluster_size = copy.min_cluster_size
        self.algorithm = copy.algorithm

        self.labels_ = copy.labels_.copy()
        self.reachability_ = copy.reachability_.copy()
        self.ordering_ = copy.ordering_.copy()
        self.core_distances_ = copy.core_distances_.copy()
        self.predecessor_ = copy.predecessor_.copy()
        self.cluster_hierarchy_ = copy.cluster_hierarchy_.copy()
        self.n_features_in_ = copy.n_features_in_
        self.is_fitted = copy.is_fitted
        self._fit_X = copy._fit_X.copy()

    def __init__(out self, *, deinit move: Self):
        """Move an existing OPTICS instance."""
        self.min_samples = move.min_samples
        self.max_eps = move.max_eps
        self.metric = move.metric^
        self.p = move.p
        self.cluster_method = move.cluster_method^
        self.eps = move.eps
        self.xi = move.xi
        self.predecessor_correction = move.predecessor_correction
        self.min_cluster_size = move.min_cluster_size
        self.algorithm = move.algorithm^
        self.labels_ = move.labels_^
        self.reachability_ = move.reachability_^
        self.ordering_ = move.ordering_^
        self.core_distances_ = move.core_distances_^
        self.predecessor_ = move.predecessor_^
        self.cluster_hierarchy_ = move.cluster_hierarchy_^
        self.n_features_in_ = move.n_features_in_
        self.is_fitted = move.is_fitted
        self._fit_X = move._fit_X^

    def copy(self) -> Self:
        """Return a deep copy of the OPTICS instance."""
        return Self(copy=self)

    def _dbscan_eps(self) -> Float64:
        return self.max_eps if self.eps < 0.0 else self.eps

    def fit[in_dtype: DType](mut self, X: Matrix[in_dtype]) raises:
        """Compute the OPTICS ordering and extract clusters.

        Args:
            X: Input matrix of shape $(N, D)$.

        Raises:
            DimensionMismatchError: If X is empty.
            InvalidParameterError: If X contains NaN or Inf, or min_samples or
                min_cluster_size exceeds the number of samples.
        """
        check_array[in_dtype](X)
        var n = X.rows
        if self.min_samples > n:
            raise InvalidParameterError.error(
                "min_samples",
                "min_samples ("
                + String(self.min_samples)
                + ") must not exceed n_samples ("
                + String(n)
                + ")",
            )
        var min_cluster_size = (
            self.min_samples if self.min_cluster_size
            == -1 else self.min_cluster_size
        )
        if min_cluster_size > n:
            raise InvalidParameterError.error(
                "min_cluster_size",
                "min_cluster_size ("
                + String(min_cluster_size)
                + ") must not exceed n_samples ("
                + String(n)
                + ")",
            )

        var X_comp = X.cast[Self.compute_dtype]()
        _check_finite_after_cast(X_comp, "OPTICS.fit")
        var metric_id = _metric_id(self.metric, self.p)

        var core = _core_distances(
            X_comp, self.min_samples, self.metric, self.p, self.algorithm
        )
        for i in range(n):
            core[i] = inf[DType.float64]() if core[
                i
            ] > self.max_eps else _round15(core[i])

        var reach = List[Float64](length=n, fill=inf[DType.float64]())
        var pred = List[Int](length=n, fill=-1)
        var processed = List[Bool](length=n, fill=False)
        var ordering = List[Int](capacity=n)

        for _ in range(n):
            # Next point: smallest reachability, lowest index on ties.
            var point = -1
            for i in range(n):
                if processed[i]:
                    continue
                if point == -1 or reach[i] < reach[point]:
                    point = i
            processed[point] = True
            ordering.append(point)
            if isinf(core[point]):
                continue
            for j in range(n):
                if processed[j]:
                    continue
                var dist = _distance(
                    X_comp, point, X_comp, j, metric_id, self.p
                )
                if dist > self.max_eps:
                    continue
                var rdist = _round15(max(dist, core[point]))
                if rdist < reach[j]:
                    reach[j] = rdist
                    pred[j] = point

        var hierarchy = Matrix[DType.int64](0, 2)
        var labels: List[Int]
        if self.cluster_method == "xi":
            var reach_plot = List[Float64](capacity=n)
            var pred_plot = List[Int](capacity=n)
            for t in range(n):
                reach_plot.append(reach[ordering[t]])
                pred_plot.append(pred[ordering[t]])
            var clusters = _xi_cluster(
                reach_plot,
                pred_plot,
                ordering,
                self.xi,
                self.min_samples,
                min_cluster_size,
                self.predecessor_correction,
            )
            var m = len(clusters) // 2
            hierarchy = Matrix[DType.int64](m, 2)
            for t in range(m):
                hierarchy[t, 0] = Int64(clusters[2 * t])
                hierarchy[t, 1] = Int64(clusters[2 * t + 1])
            labels = _extract_xi_labels(ordering, clusters)
        else:
            labels = _extract_dbscan_labels(
                reach, core, ordering, self._dbscan_eps()
            )

        self.labels_ = labels^
        self.reachability_ = reach^
        self.ordering_ = ordering^
        self.core_distances_ = core^
        self.predecessor_ = pred^
        self.cluster_hierarchy_ = hierarchy^
        self.n_features_in_ = X.cols
        self.is_fitted = True
        self._fit_X = X_comp^

    def fit_predict[
        in_dtype: DType
    ](mut self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Fit OPTICS and return the cluster label of each training sample.

        Args:
            X: Input matrix of shape $(N, D)$.

        Returns:
            List[Int]: Cluster labels; noise is -1.
        """
        self.fit[in_dtype](X)
        return self.labels_.copy()

    def predict[in_dtype: DType](self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Assign new samples to the clusters of nearby core samples.

        A query joins the cluster of the closest clustered training sample whose
        reach covers it: the sample's core distance for cluster_method='xi', or
        eps for a core sample at eps when cluster_method='dbscan'. Otherwise the
        query is noise (-1). Clustered training samples keep their labels.

        Args:
            X: Query matrix of shape $(M, D)$.

        Returns:
            List[Int]: Predicted labels; noise is -1.

        Raises:
            NotFittedError: If OPTICS has not been fitted.
            DimensionMismatchError: If X.cols != n_features_in_.
        """
        check_is_fitted("OPTICS", self.is_fitted)
        check_array[in_dtype](X)
        if X.cols != self.n_features_in_:
            raise DimensionMismatchError.error(
                "X.cols == " + String(self.n_features_in_),
                "X.cols == " + String(X.cols),
                "OPTICS.predict",
            )

        var X_comp = X.cast[Self.compute_dtype]()
        _check_finite_after_cast(X_comp, "OPTICS.predict")
        var n = len(self.labels_)
        var radii = List[Float64](length=n, fill=-1.0)
        var eps = self._dbscan_eps()
        for s in range(n):
            var c = self.core_distances_[s]
            if isinf(c):
                continue
            if self.cluster_method == "xi":
                radii[s] = c
            elif c <= eps:
                radii[s] = eps
        return _predict_within_radius(
            self._fit_X,
            self.labels_,
            radii,
            X_comp,
            self.metric,
            self.p,
        )
