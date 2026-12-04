from std.math import isinf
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
    _validate_metric,
    _validate_algorithm,
    _check_finite_after_cast,
    _core_distances,
    _predict_within_radius,
)
from ._hdbscan_tree import (
    _mutual_reachability_mst,
    _single_linkage,
    _condense_tree,
    _compute_stability,
    _select_clusters,
    _label_and_score,
)


struct HDBSCAN[compute_dtype: DType = DType.float64](
    Clusterer, Copyable, Movable
):
    """Hierarchical Density-Based Spatial Clustering of Applications with Noise.

    Builds the minimum spanning tree of the mutual reachability graph

    $$
    d_{mreach}(a, b) = \\max\\left(c_k(a), c_k(b), d(a, b) / \\alpha\\right)
    $$

    where $c_k(x)$ is the distance from $x$ to its min_samples-th nearest
    neighbor (counting $x$). The tree is turned into a single-linkage hierarchy,
    condensed so that every split leaves clusters of at least min_cluster_size
    samples, and flat clusters are chosen by excess of mass (stability) or as
    the condensed tree's leaves. Unlike DBSCAN, no global radius is needed and
    clusters of different densities are found; samples outside every selected
    cluster are noise (label -1).

    Parameters:
        compute_dtype: Precision for coordinates. Default DType.float64.

    Args:
        min_cluster_size: Smallest group of samples considered a cluster. Default 5.
        min_samples: Neighbor rank for core distances; -1 means
            min_cluster_size. Larger values label more samples as noise. Default -1.
        cluster_selection_epsilon: Clusters split below this distance are
            merged back into their parent. Default 0.0.
        max_cluster_size: Largest cluster 'eom' may select; 0 means no limit.
            Ignored by 'leaf'. Default 0.
        metric: Distance metric ('euclidean', 'l2', 'sqeuclidean', 'manhattan',
            'cityblock', 'l1', 'chebyshev', 'infinity', 'max', 'minkowski',
            'cosine'). Default 'euclidean'.
        p: Order of the Minkowski metric when metric='minkowski'. Default 2.0.
        alpha: Divisor of pairwise distances (not core distances) in the mutual
            reachability distance. Default 1.0.
        algorithm: Core-distance search ('auto', 'kd_tree', 'brute'). Default 'auto'.
        cluster_selection_method: 'eom' (excess of mass) or 'leaf'. Default 'eom'.
        allow_single_cluster: Whether the root may be selected as the only
            cluster. Default False.

    Attributes:
        labels_: Cluster label of each training sample; noise is -1.
        probabilities_: Strength of each sample's membership in its cluster,
            in [0, 1]; 0 for noise.
        n_features_in_: Number of features seen during fit.
        is_fitted: Boolean flag indicating if estimator has been fitted.

    Raises:
        InvalidParameterError: If a parameter is out of range or a name is unknown.

    Examples:
        ```mojo
        from strata.cluster import HDBSCAN
        from strata.core import Matrix

        var X = Matrix[DType.float64](10, 1)
        for i in range(5):
            X[i, 0] = Float64(i) * 0.1
            X[i + 5, 0] = 10.0 + Float64(i) * 0.1

        var hdb = HDBSCAN(min_cluster_size=3)
        var labels = hdb.fit_predict(X)
        # labels: [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        ```
    """

    var min_cluster_size: Int
    var min_samples: Int
    var cluster_selection_epsilon: Float64
    var max_cluster_size: Int
    var metric: String
    var p: Float64
    var alpha: Float64
    var algorithm: String
    var cluster_selection_method: String
    var allow_single_cluster: Bool

    var labels_: List[Int]
    var probabilities_: List[Float64]
    var n_features_in_: Int
    var is_fitted: Bool
    var _fit_X: Matrix[Self.compute_dtype]
    var _core_distances: List[Float64]

    def __init__(
        out self,
        min_cluster_size: Int = 5,
        min_samples: Int = -1,
        cluster_selection_epsilon: Float64 = 0.0,
        max_cluster_size: Int = 0,
        metric: String = "euclidean",
        p: Float64 = 2.0,
        alpha: Float64 = 1.0,
        algorithm: String = "auto",
        cluster_selection_method: String = "eom",
        allow_single_cluster: Bool = False,
    ) raises:
        """Initialize HDBSCAN with hyperparameters.

        Args:
            min_cluster_size: Smallest cluster size (>= 2). Default 5.
            min_samples: Core-distance neighbor rank (>= 1), or -1. Default -1.
            cluster_selection_epsilon: Merge threshold distance (>= 0). Default 0.0.
            max_cluster_size: Largest 'eom' cluster (>= 0, 0 = no limit). Default 0.
            metric: Distance metric. Default 'euclidean'.
            p: Minkowski order. Default 2.0.
            alpha: Distance scaling (> 0). Default 1.0.
            algorithm: 'auto', 'kd_tree', or 'brute'. Default 'auto'.
            cluster_selection_method: 'eom' or 'leaf'. Default 'eom'.
            allow_single_cluster: Allow the root as the only cluster. Default False.

        Raises:
            InvalidParameterError: If a parameter is out of range or a name is unknown.
        """
        check_floating_dtype[Self.compute_dtype, "HDBSCAN"]()
        if min_cluster_size < 2:
            raise InvalidParameterError.error(
                "min_cluster_size",
                "min_cluster_size must be >= 2, got "
                + String(min_cluster_size),
            )
        if min_samples != -1 and min_samples < 1:
            raise InvalidParameterError.error(
                "min_samples",
                "min_samples must be >= 1 or -1, got " + String(min_samples),
            )
        if not (cluster_selection_epsilon >= 0.0) or isinf(
            cluster_selection_epsilon
        ):
            raise InvalidParameterError.error(
                "cluster_selection_epsilon",
                "cluster_selection_epsilon must be finite and >= 0, got "
                + String(cluster_selection_epsilon),
            )
        if max_cluster_size < 0:
            raise InvalidParameterError.error(
                "max_cluster_size",
                "max_cluster_size must be >= 0, got "
                + String(max_cluster_size),
            )
        if not (alpha > 0.0) or isinf(alpha):
            raise InvalidParameterError.error(
                "alpha", "alpha must be finite and > 0, got " + String(alpha)
            )
        _validate_metric(metric, p)
        _validate_algorithm(algorithm, metric)
        if (
            cluster_selection_method != "eom"
            and cluster_selection_method != "leaf"
        ):
            raise InvalidParameterError.error(
                "cluster_selection_method",
                "cluster_selection_method must be 'eom' or 'leaf', got '"
                + cluster_selection_method
                + "'",
            )

        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.max_cluster_size = max_cluster_size
        self.metric = metric
        self.p = p
        self.alpha = alpha
        self.algorithm = algorithm
        self.cluster_selection_method = cluster_selection_method
        self.allow_single_cluster = allow_single_cluster

        self.labels_ = List[Int]()
        self.probabilities_ = List[Float64]()
        self.n_features_in_ = 0
        self.is_fitted = False
        self._fit_X = Matrix[Self.compute_dtype](0, 0)
        self._core_distances = List[Float64]()

    def __init__(out self, *, copy: Self):
        """Copy constructor."""
        self.min_cluster_size = copy.min_cluster_size
        self.min_samples = copy.min_samples
        self.cluster_selection_epsilon = copy.cluster_selection_epsilon
        self.max_cluster_size = copy.max_cluster_size
        self.metric = copy.metric
        self.p = copy.p
        self.alpha = copy.alpha
        self.algorithm = copy.algorithm
        self.cluster_selection_method = copy.cluster_selection_method
        self.allow_single_cluster = copy.allow_single_cluster

        self.labels_ = copy.labels_.copy()
        self.probabilities_ = copy.probabilities_.copy()
        self.n_features_in_ = copy.n_features_in_
        self.is_fitted = copy.is_fitted
        self._fit_X = copy._fit_X.copy()
        self._core_distances = copy._core_distances.copy()

    def __init__(out self, *, deinit move: Self):
        """Move an existing HDBSCAN instance."""
        self.min_cluster_size = move.min_cluster_size
        self.min_samples = move.min_samples
        self.cluster_selection_epsilon = move.cluster_selection_epsilon
        self.max_cluster_size = move.max_cluster_size
        self.metric = move.metric^
        self.p = move.p
        self.alpha = move.alpha
        self.algorithm = move.algorithm^
        self.cluster_selection_method = move.cluster_selection_method^
        self.allow_single_cluster = move.allow_single_cluster
        self.labels_ = move.labels_^
        self.probabilities_ = move.probabilities_^
        self.n_features_in_ = move.n_features_in_
        self.is_fitted = move.is_fitted
        self._fit_X = move._fit_X^
        self._core_distances = move._core_distances^

    def copy(self) -> Self:
        """Return a deep copy of the HDBSCAN instance."""
        return Self(copy=self)

    def fit[in_dtype: DType](mut self, X: Matrix[in_dtype]) raises:
        """Build the cluster hierarchy and extract flat clusters.

        Args:
            X: Input matrix of shape $(N, D)$ with $N \\ge 2$.

        Raises:
            DimensionMismatchError: If X is empty.
            InvalidParameterError: If X has one sample, contains NaN or Inf, or
                min_samples exceeds the number of samples.
        """
        check_array[in_dtype](X)
        var n = X.rows
        if n < 2:
            raise InvalidParameterError.error(
                "X", "HDBSCAN requires at least 2 samples, got " + String(n)
            )
        var min_samples = (
            self.min_cluster_size if self.min_samples
            == -1 else self.min_samples
        )
        if min_samples > n:
            raise InvalidParameterError.error(
                "min_samples",
                "min_samples ("
                + String(min_samples)
                + ") must not exceed n_samples ("
                + String(n)
                + ")",
            )

        var X_comp = X.cast[Self.compute_dtype]()
        _check_finite_after_cast(X_comp, "HDBSCAN.fit")
        var core = _core_distances(
            X_comp, min_samples, self.metric, self.p, self.algorithm
        )

        var edge_a = List[Int]()
        var edge_b = List[Int]()
        var edge_w = List[Float64]()
        _mutual_reachability_mst(
            X_comp,
            core,
            _metric_id(self.metric, self.p),
            self.p,
            self.alpha,
            edge_a,
            edge_b,
            edge_w,
        )
        var hierarchy = _single_linkage(edge_a, edge_b, edge_w)
        var condensed = _condense_tree(hierarchy, n, self.min_cluster_size)
        var selected = _select_clusters(
            condensed,
            _compute_stability(condensed, n),
            n,
            self.cluster_selection_method,
            self.allow_single_cluster,
            self.cluster_selection_epsilon,
            self.max_cluster_size,
        )
        var labels = List[Int]()
        var probabilities = List[Float64]()
        _label_and_score(
            condensed,
            selected,
            n,
            self.allow_single_cluster,
            self.cluster_selection_epsilon,
            labels,
            probabilities,
        )

        self.labels_ = labels^
        self.probabilities_ = probabilities^
        self.n_features_in_ = X.cols
        self.is_fitted = True
        self._fit_X = X_comp^
        self._core_distances = core^

    def fit_predict[
        in_dtype: DType
    ](mut self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Fit HDBSCAN and return the cluster label of each training sample.

        Args:
            X: Input matrix of shape $(N, D)$.

        Returns:
            List[Int]: Cluster labels; noise is -1.
        """
        self.fit[in_dtype](X)
        return self.labels_.copy()

    def predict[in_dtype: DType](self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Assign new samples to the clusters of nearby training samples.

        A query $q$ joins the cluster of the closest clustered training sample
        $s$ with $d(q, s) / \\alpha \\le c_k(s)$, so that its mutual
        reachability to $s$ is just $s$'s core distance, and is noise (-1)
        otherwise. This approximates re-running HDBSCAN with the query added;
        clustered training samples keep their labels.

        Args:
            X: Query matrix of shape $(M, D)$.

        Returns:
            List[Int]: Predicted labels; noise is -1.

        Raises:
            NotFittedError: If HDBSCAN has not been fitted.
            DimensionMismatchError: If X.cols != n_features_in_.
        """
        check_is_fitted("HDBSCAN", self.is_fitted)
        check_array[in_dtype](X)
        if X.cols != self.n_features_in_:
            raise DimensionMismatchError.error(
                "X.cols == " + String(self.n_features_in_),
                "X.cols == " + String(X.cols),
                "HDBSCAN.predict",
            )
        var X_comp = X.cast[Self.compute_dtype]()
        _check_finite_after_cast(X_comp, "HDBSCAN.predict")
        var radii = List[Float64](capacity=len(self._core_distances))
        for s in range(len(self._core_distances)):
            radii.append(self._core_distances[s] * self.alpha)
        return _predict_within_radius(
            self._fit_X,
            self.labels_,
            radii,
            X_comp,
            self.metric,
            self.p,
        )
