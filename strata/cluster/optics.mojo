from std.math import inf, isnan, isinf
from std.memory import unsafe_memcpy
from std.sys.info import size_of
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
    DataConversionError,
)
from ..io.serializer import (
    BufferWriter,
    BufferReader,
    Serializable,
    write_header,
    check_header,
)
from ..neighbors.distance import _validate_metric_and_p
from ._optics import (
    _kdtree_supports_metric,
    _compute_optics_graph,
    _extract_dbscan_labels,
    _cluster_optics_xi,
    _count_clusters,
    _predict_dbscan,
    _predict_xi,
)


struct OPTICS[compute_dtype: DType = DType.float64](
    Clusterer, Copyable, Movable, Serializable
):
    """Ordering Points To Identify the Clustering Structure (OPTICS).

    Orders samples so that spatially closest points become neighbors in the
    ordering, and records for each sample its core distance and reachability
    distance. Like DBSCAN it finds density-based clusters of arbitrary shape,
    but it keeps the whole density hierarchy instead of one `eps` cut.

    The core distance of $p$ is the distance to its `min_samples`-th nearest
    neighbor (itself included), or $\\infty$ beyond `max_eps`. Samples are
    visited in order of increasing reachability, where expanding a core
    point $p$ offers every unprocessed neighbor $o$ within `max_eps`

    $$
    r(o, p) = \\max(\\text{core}(p), d(p, o)).
    $$

    Clusters are then extracted from the reachability plot either with the
    xi steepness method (`cluster_method='xi'`) or with a DBSCAN-equivalent
    horizontal cut at `eps` (`cluster_method='dbscan'`).

    Parameters:
        compute_dtype: Floating-point precision for distance computation.
            Default DType.float64.

    Args:
        min_samples: Number of samples in a neighborhood (including the point
            itself) for a point to be a core point. Must be >= 2. Default 5.
        max_eps: Maximum neighborhood radius; `inf` searches all samples.
            Must be >= 0. Default inf.
        metric: Distance metric ('euclidean', 'l2', 'sqeuclidean', 'manhattan',
            'cityblock', 'l1', 'chebyshev', 'infinity', 'max', 'minkowski',
            'cosine'). Default 'euclidean'.
        p: Power of the Minkowski metric when metric='minkowski'. Default 2.0.
        cluster_method: Extraction method, 'xi' or 'dbscan'. Default 'xi'.
        eps: Cut height for cluster_method='dbscan'; -1.0 means use max_eps.
            Must be >= 0 and <= max_eps when set. Default -1.0.
        xi: Minimum steepness, in [0, 1], of a reachability-plot edge that
            bounds a cluster (cluster_method='xi'). Default 0.05.
        predecessor_correction: Whether to trim xi clusters whose end is not
            attached to the cluster through its predecessor. Default True.
        min_cluster_size: Minimum number of samples in an xi cluster; -1 means
            use min_samples. Must be >= 2 when set. Default -1.
        algorithm: Neighbor search algorithm ('auto', 'kd_tree', 'brute').
            Default 'auto'.

    Attributes:
        labels_: Cluster label of each training sample; noise is -1.
        reachability_: Reachability distance of each sample (sample-index
            order); inf for samples never reached, such as the first one.
        ordering_: Cluster ordering as a list of sample indices.
        core_distances_: Core distance of each sample; inf if it is not a core
            point within max_eps.
        predecessor_: Sample from which each sample was reached; -1 if none.
        cluster_hierarchy_: xi clusters as inclusive [start, end] positions in
            ordering_, smaller clusters before the clusters containing them;
            empty for cluster_method='dbscan'.
        n_features_in_: Number of features seen during fit.
        n_clusters_: Number of clusters found (excluding noise).
        is_fitted: Whether the estimator has been fitted.

    Examples:
        ```mojo
        from strata.cluster import OPTICS
        from strata.core import Matrix

        var X = Matrix[DType.float64](6, 1)
        X[0, 0] = 1.0
        X[1, 0] = 1.1
        X[2, 0] = 1.2
        X[3, 0] = 8.0
        X[4, 0] = 8.1
        X[5, 0] = 8.2

        var model = OPTICS(min_samples=2)
        model.fit(X)
        print(model.labels_[0], model.labels_[3])  # 0 1
        print(model.ordering_[3])  # 3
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
    var cluster_hierarchy_: List[List[Int]]
    var n_features_in_: Int
    var n_clusters_: Int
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
        """Initialize OPTICS with validated hyperparameters.

        Args:
            min_samples: Neighborhood size (self included) for a core point;
                must be >= 2.
            max_eps: Maximum neighborhood radius; >= 0, inf allowed.
            metric: Distance metric name.
            p: Minkowski power; must be >= 1 when metric='minkowski'.
            cluster_method: 'xi' or 'dbscan'.
            eps: DBSCAN cut height, or -1.0 to use max_eps.
            xi: Steepness threshold in [0, 1].
            predecessor_correction: Whether to apply predecessor correction.
            min_cluster_size: Minimum xi cluster size (>= 2), or -1 to use
                min_samples.
            algorithm: 'auto', 'kd_tree', or 'brute'.

        Raises:
            InvalidParameterError: If any hyperparameter is out of range or
                NaN, `eps > max_eps`, or algorithm='kd_tree' is combined with a
                metric the KDTree does not support.
        """
        check_floating_dtype[Self.compute_dtype, "OPTICS"]()
        _validate_params(
            min_samples,
            max_eps,
            metric,
            p,
            cluster_method,
            eps,
            xi,
            min_cluster_size,
            algorithm,
        )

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
        self.cluster_hierarchy_ = List[List[Int]]()
        self.n_features_in_ = 0
        self.n_clusters_ = 0
        self.is_fitted = False
        self._fit_X = Matrix[Self.compute_dtype](0, 0)

    def __init__(out self, *, copy: Self):
        """Deep-copy an existing OPTICS instance.

        Args:
            copy: The instance to copy.
        """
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
        var hierarchy = List[List[Int]](capacity=len(copy.cluster_hierarchy_))
        for i in range(len(copy.cluster_hierarchy_)):
            hierarchy.append(copy.cluster_hierarchy_[i].copy())
        self.cluster_hierarchy_ = hierarchy^
        self.n_features_in_ = copy.n_features_in_
        self.n_clusters_ = copy.n_clusters_
        self.is_fitted = copy.is_fitted
        self._fit_X = copy._fit_X.copy()

    def __init__(out self, *, deinit move: Self):
        """Move an existing OPTICS instance.

        Args:
            move: The instance to move from.
        """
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
        self.n_clusters_ = move.n_clusters_
        self.is_fitted = move.is_fitted
        self._fit_X = move._fit_X^

    def copy(self) -> Self:
        """Return a deep copy of this OPTICS instance.

        Returns:
            Self: An independent copy, including fitted state.
        """
        return Self(copy=self)

    def _dbscan_eps(self) -> Float64:
        """Return the effective DBSCAN cut height (eps, or max_eps if unset)."""
        if self.eps == -1.0:
            return self.max_eps
        return self.eps

    def fit[in_dtype: DType](mut self, X: Matrix[in_dtype]) raises:
        """Compute the OPTICS ordering of X and extract clusters.

        On failure the previously fitted state is left unchanged.

        Args:
            X: Input matrix with shape (n_samples, n_features).

        Raises:
            DimensionMismatchError: If X has no rows or no columns.
            InvalidParameterError: If X contains NaN or Inf, a hyperparameter
                was set to an invalid value, `min_samples > n_samples`, or
                (cluster_method='xi') the effective `min_cluster_size >
                n_samples`.
        """
        if X.rows == 0 or X.cols == 0:
            raise DimensionMismatchError.error(
                "X.rows > 0 and X.cols > 0",
                "X.rows == " + String(X.rows) + ", X.cols == " + String(X.cols),
                "OPTICS.fit",
            )
        check_array[in_dtype](X)
        _validate_params(
            self.min_samples,
            self.max_eps,
            self.metric,
            self.p,
            self.cluster_method,
            self.eps,
            self.xi,
            self.min_cluster_size,
            self.algorithm,
        )

        var n = X.rows
        if self.min_samples > n:
            raise InvalidParameterError.error(
                "min_samples",
                "min_samples must be <= n_samples ("
                + String(n)
                + "), got "
                + String(self.min_samples),
            )
        var min_cluster_size = self.min_cluster_size
        if min_cluster_size == -1:
            min_cluster_size = self.min_samples
        if self.cluster_method == "xi" and min_cluster_size > n:
            raise InvalidParameterError.error(
                "min_cluster_size",
                "min_cluster_size must be <= n_samples ("
                + String(n)
                + "), got "
                + String(min_cluster_size),
            )

        var X_comp = X.cast[Self.compute_dtype]()
        var graph = _compute_optics_graph[Self.compute_dtype](
            X_comp,
            self.min_samples,
            self.max_eps,
            self.metric,
            self.p,
            self.algorithm,
        )
        var ordering = graph.ordering.copy()
        var core = graph.core_distances.copy()
        var reachability = graph.reachability.copy()
        var predecessor = graph.predecessor.copy()

        var labels: List[Int]
        var hierarchy = List[List[Int]]()
        if self.cluster_method == "xi":
            var extracted = _cluster_optics_xi(
                reachability,
                predecessor,
                ordering,
                self.min_samples,
                min_cluster_size,
                self.xi,
                self.predecessor_correction,
            )
            labels = extracted[0].copy()
            hierarchy = extracted[1].copy()
        else:
            labels = _extract_dbscan_labels(
                reachability, core, ordering, self._dbscan_eps()
            )
        var n_clusters = _count_clusters(labels)

        self.labels_ = labels^
        self.reachability_ = reachability^
        self.ordering_ = ordering^
        self.core_distances_ = core^
        self.predecessor_ = predecessor^
        self.cluster_hierarchy_ = hierarchy^
        self.n_features_in_ = X.cols
        self.n_clusters_ = n_clusters
        self._fit_X = X_comp^
        self.is_fitted = True

    def fit_predict[
        in_dtype: DType
    ](mut self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Fit OPTICS on X and return the cluster labels.

        Args:
            X: Input matrix with shape (n_samples, n_features).

        Returns:
            List[Int]: Cluster label of each sample in X; noise is -1.

        Raises:
            DimensionMismatchError: If X has no rows or no columns.
            InvalidParameterError: Under the same conditions as `fit`.
        """
        self.fit[in_dtype](X)
        return self.labels_.copy()

    def predict[in_dtype: DType](self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Assign new samples to the fitted clusters.

        OPTICS has no native out-of-sample rule; this one mirrors each
        extraction method. A query that coincides with a clustered training
        sample (distance exactly 0, or identical coordinates) always takes
        that sample's label, the smallest such index first, so `predict` on
        the training data reproduces `labels_` for every clustered sample.
        Otherwise, with cluster_method='dbscan' a query takes the label of
        its nearest fitted core sample at the cut height `e` if that distance
        is at most `e`. With cluster_method='xi' it takes the label of the
        clustered core sample $o$ minimizing
        $r = \\max(\\text{core}(o), d(q, o))$, provided $r$ does not exceed
        the largest reachability inside that cluster. Anything else is noise.
        Distance ties go to the smallest fitted sample index.

        Args:
            X: Query matrix with shape (n_queries, n_features).

        Returns:
            List[Int]: Predicted cluster labels; noise is -1.

        Raises:
            NotFittedError: If the estimator has not been fitted.
            InvalidParameterError: If X contains NaN or Inf.
            DimensionMismatchError: If X.cols != n_features_in_.
        """
        check_is_fitted("OPTICS", self.is_fitted)
        if X.rows == 0:
            if X.cols != self.n_features_in_ and X.cols != 0:
                raise DimensionMismatchError.error(
                    "X.cols == " + String(self.n_features_in_),
                    "X.cols == " + String(X.cols),
                    "OPTICS.predict",
                )
            return List[Int]()
        check_array[in_dtype](X)
        if X.cols != self.n_features_in_:
            raise DimensionMismatchError.error(
                "X.cols == " + String(self.n_features_in_),
                "X.cols == " + String(X.cols),
                "OPTICS.predict",
            )

        var X_comp = X.cast[Self.compute_dtype]()
        if self.cluster_method == "dbscan":
            return _predict_dbscan[Self.compute_dtype](
                X_comp,
                self._fit_X,
                self.labels_,
                self.core_distances_,
                self._dbscan_eps(),
                self.metric,
                self.p,
            )
        return _predict_xi[Self.compute_dtype](
            X_comp,
            self._fit_X,
            self.labels_,
            self.core_distances_,
            self.reachability_,
            self.ordering_,
            self.metric,
            self.p,
        )

    def serialize(self, mut writer: BufferWriter):
        """Serialize OPTICS hyperparameters and fitted state to a BufferWriter.

        Args:
            writer: Destination binary buffer writer.
        """
        write_header(writer, "OPTICS")
        writer.write_bool(self.is_fitted)
        writer.write_int(self.min_samples)
        writer.write_float64(self.max_eps)
        writer.write_string(self.metric)
        writer.write_float64(self.p)
        writer.write_string(self.cluster_method)
        writer.write_float64(self.eps)
        writer.write_float64(self.xi)
        writer.write_bool(self.predecessor_correction)
        writer.write_int(self.min_cluster_size)
        writer.write_string(self.algorithm)
        writer.write_int(self.n_features_in_)
        writer.write_int(self.n_clusters_)
        writer.write_int_list(self.labels_)
        writer.write_float64_list(self.reachability_)
        writer.write_int_list(self.ordering_)
        writer.write_float64_list(self.core_distances_)
        writer.write_int_list(self.predecessor_)
        writer.write_int(len(self.cluster_hierarchy_))
        for i in range(len(self.cluster_hierarchy_)):
            writer.write_int(self.cluster_hierarchy_[i][0])
            writer.write_int(self.cluster_hierarchy_[i][1])
        writer.write_matrix[Self.compute_dtype](self._fit_X)

    @staticmethod
    def deserialize(mut reader: BufferReader) raises -> Self:
        """Deserialize an OPTICS instance from a BufferReader.

        Args:
            reader: Binary buffer reader positioned at the OPTICS header.

        Returns:
            Self: Restored OPTICS estimator with validated hyperparameters and
            fitted state.

        Raises:
            DataConversionError: If the header is mismatched or buffer payloads
                violate structural invariants.
            InvalidParameterError: If serialized hyperparameters or ordering/
                distance arrays fail validation, or buffer ends unexpectedly.
        """
        check_header(reader, "OPTICS")
        var is_fitted = reader.read_bool()
        var min_samples = reader.read_int()
        var max_eps = reader.read_float64()
        var metric = reader.read_string()
        var p = reader.read_float64()
        var cluster_method = reader.read_string()
        var eps = reader.read_float64()
        var xi = reader.read_float64()
        var predecessor_correction = reader.read_bool()
        var min_cluster_size = reader.read_int()
        var algorithm = reader.read_string()

        _validate_params(
            min_samples,
            max_eps,
            metric,
            p,
            cluster_method,
            eps,
            xi,
            min_cluster_size,
            algorithm,
        )

        var n_features_in = reader.read_int()
        var n_clusters = reader.read_int()
        if n_features_in < 0 or n_clusters < 0:
            raise DataConversionError.error(
                "Invalid serialized OPTICS: negative shape or cluster count"
            )

        var labels = _read_safe_int_list(reader, "labels_")
        var reachability = _read_safe_float64_list(reader, "reachability_")
        var ordering = _read_safe_int_list(reader, "ordering_")
        var core_distances = _read_safe_float64_list(reader, "core_distances_")
        var predecessor = _read_safe_int_list(reader, "predecessor_")
        var cluster_hierarchy = _read_safe_hierarchy(reader)
        var fit_X = _read_safe_matrix[Self.compute_dtype](reader)

        if not is_fitted:
            if (
                n_features_in != 0
                or n_clusters != 0
                or len(labels) != 0
                or len(reachability) != 0
                or len(ordering) != 0
                or len(core_distances) != 0
                or len(predecessor) != 0
                or len(cluster_hierarchy) != 0
                or fit_X.rows != 0
                or fit_X.cols != 0
            ):
                raise DataConversionError.error(
                    "Invalid serialized OPTICS: unfitted model contains fitted"
                    " state"
                )
        else:
            var n = fit_X.rows
            var resolved_mcs = min_cluster_size
            if resolved_mcs == -1:
                resolved_mcs = min_samples
            if (
                n_features_in <= 0
                or fit_X.cols != n_features_in
                or n < min_samples
                or (cluster_method == "xi" and resolved_mcs > n)
            ):
                raise DataConversionError.error(
                    "Invalid serialized OPTICS: invalid fitted data dimensions"
                )
            check_array[Self.compute_dtype](fit_X)
            if (
                len(labels) != n
                or len(reachability) != n
                or len(ordering) != n
                or len(core_distances) != n
                or len(predecessor) != n
            ):
                raise DataConversionError.error(
                    "Invalid serialized OPTICS: per-sample array length"
                    " mismatch"
                )
            _check_ordering(ordering, "OPTICS.deserialize")
            _check_nonneg_distances(
                reachability, "reachability_", "OPTICS.deserialize"
            )
            _check_nonneg_distances(
                core_distances, "core_distances_", "OPTICS.deserialize"
            )
            _check_predecessor(predecessor, "OPTICS.deserialize")
            for i in range(n):
                if labels[i] < -1:
                    raise DataConversionError.error(
                        "Invalid serialized OPTICS: label < -1"
                    )
            if n_clusters != _count_clusters(labels):
                raise DataConversionError.error(
                    "Invalid serialized OPTICS: n_clusters_ mismatch"
                )
            for c in range(len(cluster_hierarchy)):
                var start = cluster_hierarchy[c][0]
                var end = cluster_hierarchy[c][1]
                if start < 0 or start > end or end >= n:
                    raise DataConversionError.error(
                        "Invalid serialized OPTICS: out-of-range cluster"
                        " hierarchy interval"
                    )

        var model = OPTICS[Self.compute_dtype](
            min_samples=min_samples,
            max_eps=max_eps,
            metric=metric,
            p=p,
            cluster_method=cluster_method,
            eps=eps,
            xi=xi,
            predecessor_correction=predecessor_correction,
            min_cluster_size=min_cluster_size,
            algorithm=algorithm,
        )
        model.is_fitted = is_fitted
        model.n_features_in_ = n_features_in
        model.n_clusters_ = n_clusters
        model.labels_ = labels^
        model.reachability_ = reachability^
        model.ordering_ = ordering^
        model.core_distances_ = core_distances^
        model.predecessor_ = predecessor^
        model.cluster_hierarchy_ = cluster_hierarchy^
        model._fit_X = fit_X^
        return model^


def _validate_params(
    min_samples: Int,
    max_eps: Float64,
    metric: String,
    p: Float64,
    cluster_method: String,
    eps: Float64,
    xi: Float64,
    min_cluster_size: Int,
    algorithm: String,
) raises:
    """Raise InvalidParameterError if any OPTICS hyperparameter is invalid."""
    if min_samples < 2:
        raise InvalidParameterError.error(
            "min_samples",
            "min_samples must be >= 2, got " + String(min_samples),
        )
    if isnan(max_eps) or max_eps < 0.0:
        raise InvalidParameterError.error(
            "max_eps", "max_eps must be >= 0.0, got " + String(max_eps)
        )
    _validate_metric_and_p(metric, p)
    if metric == "minkowski" and (isnan(p) or isinf(p)):
        raise InvalidParameterError.error(
            "p", "minkowski power p must be finite, got " + String(p)
        )
    if cluster_method != "xi" and cluster_method != "dbscan":
        raise InvalidParameterError.error(
            "cluster_method",
            "cluster_method must be 'xi' or 'dbscan', got '"
            + cluster_method
            + "'",
        )
    if eps != -1.0:
        if isnan(eps) or eps < 0.0:
            raise InvalidParameterError.error(
                "eps",
                "eps must be >= 0.0 or -1.0 (unset), got " + String(eps),
            )
        if eps > max_eps:
            raise InvalidParameterError.error(
                "eps",
                "eps must be <= max_eps ("
                + String(max_eps)
                + "), got "
                + String(eps),
            )
    if isnan(xi) or xi < 0.0 or xi > 1.0:
        raise InvalidParameterError.error(
            "xi", "xi must be in [0.0, 1.0], got " + String(xi)
        )
    if min_cluster_size != -1 and min_cluster_size < 2:
        raise InvalidParameterError.error(
            "min_cluster_size",
            "min_cluster_size must be >= 2 or -1 (unset), got "
            + String(min_cluster_size),
        )
    if algorithm != "auto" and algorithm != "kd_tree" and algorithm != "brute":
        raise InvalidParameterError.error(
            "algorithm",
            "algorithm must be 'auto', 'kd_tree', or 'brute', got '"
            + algorithm
            + "'",
        )
    if algorithm == "kd_tree" and not _kdtree_supports_metric(metric):
        raise InvalidParameterError.error(
            "metric",
            "metric '"
            + metric
            + "' is not supported by KDTree. Use algorithm='brute' or 'auto'.",
        )


def _check_same_length(
    name: String, length: Int, expected: Int, context: String
) raises:
    """Raise DimensionMismatchError if `length != expected`."""
    if length != expected:
        raise DimensionMismatchError.error(
            "len(" + name + ") == " + String(expected),
            "len(" + name + ") == " + String(length),
            context,
        )


def _read_safe_int_list(
    mut reader: BufferReader, name: String
) raises -> List[Int]:
    """Read an Int list after checking length and remaining byte bounds."""
    var list_len = reader.read_int()
    var remaining = len(reader.buffer) - reader.cursor
    if list_len < 0 or list_len > remaining // 8:
        raise DataConversionError.error(
            "Invalid serialized OPTICS: corrupt " + name + " length"
        )
    var res = List[Int](capacity=list_len)
    for _ in range(list_len):
        res.append(reader.read_int())
    return res^


def _read_safe_float64_list(
    mut reader: BufferReader, name: String
) raises -> List[Float64]:
    """Read a Float64 list after checking length and remaining byte bounds."""
    var list_len = reader.read_int()
    var remaining = len(reader.buffer) - reader.cursor
    if list_len < 0 or list_len > remaining // 8:
        raise DataConversionError.error(
            "Invalid serialized OPTICS: corrupt " + name + " length"
        )
    var res = List[Float64](capacity=list_len)
    for _ in range(list_len):
        res.append(reader.read_float64())
    return res^


def _read_safe_hierarchy(mut reader: BufferReader) raises -> List[List[Int]]:
    """Read `[start, end]` pairs after checking length and byte bounds."""
    var hier_len = reader.read_int()
    var remaining = len(reader.buffer) - reader.cursor
    if hier_len < 0 or hier_len > remaining // 16:
        raise DataConversionError.error(
            "Invalid serialized OPTICS: corrupt cluster_hierarchy_ length"
        )
    var hier = List[List[Int]](capacity=hier_len)
    for _ in range(hier_len):
        var start = reader.read_int()
        var end = reader.read_int()
        hier.append([start, end])
    return hier^


def _read_safe_matrix[
    dtype: DType
](mut reader: BufferReader) raises -> Matrix[dtype]:
    """Read a Matrix[dtype] after checking dimensions and remaining bytes."""
    var rows = reader.read_int()
    var cols = reader.read_int()
    if rows < 0 or cols < 0:
        raise DataConversionError.error(
            "Invalid serialized OPTICS: negative matrix dimensions"
        )
    var elem_size = size_of[dtype]()
    var max_elems = (len(reader.buffer) - reader.cursor) // elem_size
    if rows > 0 and cols > 0 and (rows > max_elems or cols > max_elems // rows):
        raise DataConversionError.error(
            "Invalid serialized OPTICS: truncated matrix payload"
        )
    var m = Matrix[dtype](rows, cols, 0)
    var num_elem = rows * cols
    if num_elem > 0:
        var num_bytes = num_elem * elem_size
        var src_ptr = reader.buffer.unsafe_ptr().unsafe_offset(reader.cursor)
        var dst_ptr = m.data.unsafe_ptr().unsafe_bitcast[UInt8]()
        unsafe_memcpy(dest=dst_ptr, src=src_ptr, count=num_bytes)
        reader.cursor += num_bytes
    return m^


def _check_ordering(ordering: List[Int], context: String) raises:
    """Raise InvalidParameterError if ordering is not a permutation of 0..n-1.
    """
    var n = len(ordering)
    var seen = List[Bool](capacity=n)
    for _ in range(n):
        seen.append(False)
    for i in range(n):
        var idx = ordering[i]
        if idx < 0 or idx >= n:
            raise InvalidParameterError.error(
                "ordering",
                "ordering entries must be sample indices in [0, "
                + String(n)
                + "), got "
                + String(idx)
                + " ("
                + context
                + ")",
            )
        if seen[idx]:
            raise InvalidParameterError.error(
                "ordering",
                "ordering must be a permutation with no duplicate index, got "
                + String(idx)
                + " ("
                + context
                + ")",
            )
        seen[idx] = True


def _check_nonneg_distances(
    values: List[Float64], name: String, context: String
) raises:
    """Raise InvalidParameterError if any distance entry is NaN or negative."""
    for i in range(len(values)):
        var v = values[i]
        if isnan(v) or v < 0.0:
            raise InvalidParameterError.error(
                name,
                name
                + " entries must be non-negative (or inf), got "
                + String(v)
                + " ("
                + context
                + ")",
            )


def _check_predecessor(predecessor: List[Int], context: String) raises:
    """Raise InvalidParameterError if any predecessor is outside [-1, n)."""
    var n = len(predecessor)
    for i in range(n):
        var p_idx = predecessor[i]
        if p_idx < -1 or p_idx >= n:
            raise InvalidParameterError.error(
                "predecessor",
                "predecessor entries must be in [-1, "
                + String(n)
                + "), got "
                + String(p_idx)
                + " ("
                + context
                + ")",
            )


def cluster_optics_dbscan(
    reachability: List[Float64],
    core_distances: List[Float64],
    ordering: List[Int],
    eps: Float64,
) raises -> List[Int]:
    """Extract DBSCAN-equivalent labels from an OPTICS reachability plot.

    Walking `ordering`, a sample with reachability above `eps` starts a new
    cluster if its core distance is at most `eps`, and is noise otherwise;
    every other sample joins the current cluster. For `eps` at most the
    `max_eps` used to build the plot this matches DBSCAN with the same
    `eps` and `min_samples`, up to border-point assignment.

    Args:
        reachability: Reachability distance of each sample (sample-index
            order), as in `OPTICS.reachability_`.
        core_distances: Core distance of each sample, as in
            `OPTICS.core_distances_`.
        ordering: Cluster ordering of sample indices, as in `OPTICS.ordering_`.
        eps: Cut height; must be >= 0.

    Returns:
        List[Int]: Cluster label of each sample; noise is -1.

    Raises:
        DimensionMismatchError: If the three lists differ in length.
        InvalidParameterError: If eps is NaN or negative, or an ordering entry
            is not a valid sample index.

    Examples:
        ```mojo
        from strata.cluster import OPTICS, cluster_optics_dbscan
        from strata.core import Matrix

        var X = Matrix[DType.float64](6, 1)
        X[0, 0] = 1.0
        X[1, 0] = 1.1
        X[2, 0] = 1.2
        X[3, 0] = 8.0
        X[4, 0] = 8.1
        X[5, 0] = 8.2

        var model = OPTICS(min_samples=2)
        model.fit(X)
        var labels = cluster_optics_dbscan(
            model.reachability_, model.core_distances_, model.ordering_, 0.5
        )
        print(labels[0], labels[3])  # 0 1
        ```
    """
    var n = len(core_distances)
    _check_same_length(
        "reachability", len(reachability), n, "cluster_optics_dbscan"
    )
    _check_same_length("ordering", len(ordering), n, "cluster_optics_dbscan")
    if isnan(eps) or eps < 0.0:
        raise InvalidParameterError.error(
            "eps", "eps must be >= 0.0, got " + String(eps)
        )
    _check_nonneg_distances(
        reachability, "reachability", "cluster_optics_dbscan"
    )
    _check_nonneg_distances(
        core_distances, "core_distances", "cluster_optics_dbscan"
    )
    _check_ordering(ordering, "cluster_optics_dbscan")
    return _extract_dbscan_labels(reachability, core_distances, ordering, eps)


def cluster_optics_xi(
    reachability: List[Float64],
    predecessor: List[Int],
    ordering: List[Int],
    min_samples: Int,
    min_cluster_size: Int = -1,
    xi: Float64 = 0.05,
    predecessor_correction: Bool = True,
) raises -> Tuple[List[Int], List[List[Int]]]:
    """Extract xi-steep clusters from an OPTICS reachability plot.

    A point $i$ of the reachability plot $r$ is xi-steep downward if
    $r_i (1 - \\xi) \\ge r_{i+1}$ and xi-steep upward if
    $r_i \\le r_{i+1} (1 - \\xi)$. A cluster is a stretch of the ordering
    that starts in a steep downward area and ends in a matching steep upward
    area, so clusters can nest and form a hierarchy. Each sample is labeled
    with the smallest (leaf) cluster that contains it.

    Args:
        reachability: Reachability distance of each sample (sample-index
            order), as in `OPTICS.reachability_`.
        predecessor: Predecessor of each sample, as in `OPTICS.predecessor_`.
        ordering: Cluster ordering of sample indices, as in `OPTICS.ordering_`.
        min_samples: The `min_samples` used to build the plot; also bounds the
            number of consecutive non-steep points inside a steep area. Must
            be in [2, n_samples].
        min_cluster_size: Minimum cluster size in samples, or -1 to use
            min_samples. Must be in [2, n_samples] when set. Default -1.
        xi: Minimum steepness in [0, 1]. Default 0.05.
        predecessor_correction: Whether to trim clusters whose end is not
            attached through its predecessor. Default True.

    Returns:
        Tuple[List[Int], List[List[Int]]]: The per-sample labels (noise -1)
        and the clusters as inclusive [start, end] positions in `ordering`,
        smaller clusters listed before the clusters containing them.

    Raises:
        DimensionMismatchError: If the three lists differ in length.
        InvalidParameterError: If min_samples, min_cluster_size or xi is out
            of range (or xi is NaN), or an ordering entry is not a valid
            sample index.

    Examples:
        ```mojo
        from strata.cluster import OPTICS, cluster_optics_xi
        from strata.core import Matrix

        var X = Matrix[DType.float64](6, 1)
        X[0, 0] = 1.0
        X[1, 0] = 1.1
        X[2, 0] = 1.2
        X[3, 0] = 8.0
        X[4, 0] = 8.1
        X[5, 0] = 8.2

        var model = OPTICS(min_samples=2, cluster_method="dbscan", eps=0.5)
        model.fit(X)
        var result = cluster_optics_xi(
            model.reachability_, model.predecessor_, model.ordering_, 2
        )
        print(result[0][0], result[0][3])  # 0 1
        print(len(result[1]))  # 3: [0, 2], [3, 5], and the parent [0, 5]
        ```
    """
    var n = len(reachability)
    _check_same_length("predecessor", len(predecessor), n, "cluster_optics_xi")
    _check_same_length("ordering", len(ordering), n, "cluster_optics_xi")
    if min_samples < 2 or min_samples > n:
        raise InvalidParameterError.error(
            "min_samples",
            "min_samples must be in [2, "
            + String(n)
            + "], got "
            + String(min_samples),
        )
    var resolved_size = min_cluster_size
    if resolved_size == -1:
        resolved_size = min_samples
    if resolved_size < 2 or resolved_size > n:
        raise InvalidParameterError.error(
            "min_cluster_size",
            "min_cluster_size must be -1 or in [2, "
            + String(n)
            + "], got "
            + String(min_cluster_size),
        )
    if isnan(xi) or xi < 0.0 or xi > 1.0:
        raise InvalidParameterError.error(
            "xi", "xi must be in [0.0, 1.0], got " + String(xi)
        )
    _check_nonneg_distances(reachability, "reachability", "cluster_optics_xi")
    _check_predecessor(predecessor, "cluster_optics_xi")
    _check_ordering(ordering, "cluster_optics_xi")
    return _cluster_optics_xi(
        reachability,
        predecessor,
        ordering,
        min_samples,
        resolved_size,
        xi,
        predecessor_correction,
    )
