from std.math import isinf
from ..base.estimator import Clusterer
from ..core.matrix import Matrix
from ..utils.validation import (
    check_array,
    check_floating_dtype,
    check_is_fitted,
)
from ..utils.random import PRNG
from ..exceptions.errors import (
    InvalidParameterError,
    DimensionMismatchError,
)
from ._kmodes import (
    _encode_categories,
    _labels_and_cost,
    _copy_row_to_centroid,
    _init_random,
    _init_huang,
    _init_cao,
    _run_kmodes,
    _unique_rows,
)


struct KModes[compute_dtype: DType = DType.float64](
    Clusterer, Copyable, Movable
):
    """K-Modes clustering for categorical data.

    Partitions $N$ samples of categorical attributes into $K$ clusters by
    minimizing the total matching dissimilarity between each sample and its
    cluster mode (Huang, 1998):

    $$
    \\min_{C} \\sum_{i=1}^{N} \\sum_{j=1}^{D} \\mathbb{1}\\left[x_{ij} \\ne m_{c(i), j}\\right]
    $$

    Each mode $m_c$ holds the most frequent value of every attribute among the
    members of cluster $c$. Any finite value is a category label: two entries
    belong to the same category exactly when they are equal.

    Parameters:
        compute_dtype: Precision used to store category values. Default DType.float64.

    Args:
        n_clusters: Number of clusters to form. Default 8.
        max_iter: Maximum number of passes over the data per run. Default 100.
        init: Mode initialization ('cao', 'huang', 'random'). 'cao' is
            deterministic, so it runs once regardless of n_init. Default 'cao'.
        n_init: Number of runs with different seeds; the run with the lowest
            cost is kept. Default 10.
        random_state: PRNG seed for initialization and empty-cluster repair. Default 42.

    Attributes:
        cluster_centroids_: Cluster modes of shape $(K, D)$ in the original category values.
            Has fewer than n_clusters rows when X has fewer distinct rows than n_clusters.
        labels_: Cluster index of each training sample.
        cost_: Total matching dissimilarity of the training samples to their modes.
        n_iter_: Number of passes run by the kept run.
        epoch_costs_: Cost after initialization and after each pass of the kept run.
        n_features_in_: Number of features seen during fit.
        is_fitted: Boolean flag indicating if estimator has been fitted.

    Raises:
        InvalidParameterError: If n_clusters, max_iter, or n_init is < 1, or init is unknown.
            Also raised by fit when distinct values of a column would become
            equal, or overflow, in compute_dtype.

    Examples:
        ```mojo
        from strata.cluster import KModes
        from strata.core import Matrix

        var X = Matrix[DType.float64](4, 2)
        X[0, 0] = 0.0; X[0, 1] = 1.0
        X[1, 0] = 0.0; X[1, 1] = 1.0
        X[2, 0] = 2.0; X[2, 1] = 3.0
        X[3, 0] = 2.0; X[3, 1] = 3.0

        var km = KModes(n_clusters=2, init="cao")
        var labels = km.fit_predict(X)
        print(labels[0] == labels[1], labels[0] != labels[2])  # True True
        ```
    """

    var n_clusters: Int
    var max_iter: Int
    var init: String
    var n_init: Int
    var random_state: Int

    var cluster_centroids_: Matrix[Self.compute_dtype]
    var labels_: List[Int]
    var cost_: Float64
    var n_iter_: Int
    var epoch_costs_: List[Float64]
    var n_features_in_: Int
    var is_fitted: Bool

    def __init__(
        out self,
        n_clusters: Int = 8,
        max_iter: Int = 100,
        init: String = "cao",
        n_init: Int = 10,
        random_state: Int = 42,
    ) raises:
        """Initialize KModes with hyperparameters.

        Args:
            n_clusters: Number of clusters to form. Default 8.
            max_iter: Maximum passes over the data per run. Default 100.
            init: Initialization method ('cao', 'huang', 'random'). Default 'cao'.
            n_init: Number of runs with different seeds. Default 10.
            random_state: PRNG seed. Default 42.

        Raises:
            InvalidParameterError: If a parameter is out of range or init is unknown.
        """
        check_floating_dtype[Self.compute_dtype, "KModes"]()
        if n_clusters < 1:
            raise InvalidParameterError.error(
                "n_clusters",
                "n_clusters must be >= 1, got " + String(n_clusters),
            )
        if max_iter < 1:
            raise InvalidParameterError.error(
                "max_iter", "max_iter must be >= 1, got " + String(max_iter)
            )
        if n_init < 1:
            raise InvalidParameterError.error(
                "n_init", "n_init must be >= 1, got " + String(n_init)
            )
        if init != "cao" and init != "huang" and init != "random":
            raise InvalidParameterError.error(
                "init",
                "init must be 'cao', 'huang', or 'random', got '" + init + "'",
            )

        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.init = init
        self.n_init = n_init
        self.random_state = random_state

        self.cluster_centroids_ = Matrix[Self.compute_dtype](0, 0)
        self.labels_ = List[Int]()
        self.cost_ = 0.0
        self.n_iter_ = 0
        self.epoch_costs_ = List[Float64]()
        self.n_features_in_ = 0
        self.is_fitted = False

    def __init__(out self, *, copy: Self):
        """Copy constructor."""
        self.n_clusters = copy.n_clusters
        self.max_iter = copy.max_iter
        self.init = copy.init
        self.n_init = copy.n_init
        self.random_state = copy.random_state

        self.cluster_centroids_ = copy.cluster_centroids_.copy()
        self.labels_ = copy.labels_.copy()
        self.cost_ = copy.cost_
        self.n_iter_ = copy.n_iter_
        self.epoch_costs_ = copy.epoch_costs_.copy()
        self.n_features_in_ = copy.n_features_in_
        self.is_fitted = copy.is_fitted

    def __init__(out self, *, deinit move: Self):
        """Move an existing KModes instance."""
        self.n_clusters = move.n_clusters
        self.max_iter = move.max_iter
        self.init = move.init^
        self.n_init = move.n_init
        self.random_state = move.random_state
        self.cluster_centroids_ = move.cluster_centroids_^
        self.labels_ = move.labels_^
        self.cost_ = move.cost_
        self.n_iter_ = move.n_iter_
        self.epoch_costs_ = move.epoch_costs_^
        self.n_features_in_ = move.n_features_in_
        self.is_fitted = move.is_fitted

    def copy(self) -> Self:
        """Return a deep copy of the KModes instance."""
        return Self(copy=self)

    def fit[in_dtype: DType](mut self, X: Matrix[in_dtype]) raises:
        """Compute cluster modes from categorical data.

        Args:
            X: Categorical matrix of shape $(N, D)$.

        Raises:
            DimensionMismatchError: If X is empty.
            InvalidParameterError: If X contains NaN or Inf, or distinct values
                of a column become equal or overflow in compute_dtype.
        """
        check_array[in_dtype](X)
        var n = X.rows
        var d = X.cols
        var k = self.n_clusters

        var codes = List[Int]()
        var raw_categories = List[List[Scalar[in_dtype]]]()
        _encode_categories(X, codes, raw_categories)

        # Each distinct input value must stay distinct, and finite, once
        # stored in compute_dtype; otherwise categories would silently merge.
        var categories = List[List[Scalar[Self.compute_dtype]]](capacity=d)
        for j in range(d):
            var col = List[Scalar[Self.compute_dtype]](
                capacity=len(raw_categories[j])
            )
            for t in range(len(raw_categories[j])):
                var v = raw_categories[j][t].cast[Self.compute_dtype]()
                if isinf(v) or (t > 0 and v == col[t - 1]):
                    raise InvalidParameterError.error(
                        "X",
                        "column "
                        + String(j)
                        + " has category values that are not distinct in"
                        " compute_dtype "
                        + String(Self.compute_dtype)
                        + "; re-encode them as small integers",
                    )
                col.append(v)
            categories.append(col^)

        var n_categories = List[Int](capacity=d)
        var offsets = List[Int](capacity=d)
        var total = 0
        for j in range(d):
            offsets.append(total)
            n_categories.append(len(categories[j]))
            total += len(categories[j])

        var best_centroids: List[Int]
        var best_labels: List[Int]
        var best_cost: Int
        var best_n_iter: Int
        var best_epoch_costs: List[Float64]

        var uniques = _unique_rows(codes, n, d, k)
        if len(uniques) <= k:
            # Every distinct row becomes its own mode; nothing left to optimize.
            k = len(uniques)
            best_centroids = List[Int](length=k * d, fill=0)
            for c in range(k):
                _copy_row_to_centroid(codes, uniques[c], best_centroids, c, d)
            best_labels = List[Int](length=n, fill=0)
            best_cost = _labels_and_cost(
                codes, best_centroids, n, k, d, best_labels
            )
            best_n_iter = 0
            best_epoch_costs = List[Float64]()
            best_epoch_costs.append(Float64(best_cost))
        else:
            var runs = 1 if self.init == "cao" else self.n_init
            best_centroids = List[Int]()
            best_labels = List[Int]()
            best_cost = 0
            best_n_iter = 0
            best_epoch_costs = List[Float64]()
            for run in range(runs):
                var run_seed = self.random_state + run * 31
                var rng = PRNG(run_seed)
                var init_centroids: List[Int]
                if self.init == "cao":
                    init_centroids = _init_cao(codes, n, k, d, offsets, total)
                elif self.init == "huang":
                    init_centroids = _init_huang(codes, n, k, d, rng)
                else:
                    init_centroids = _init_random(codes, n, k, d, run_seed)

                var result = _run_kmodes(
                    codes,
                    n,
                    d,
                    k,
                    offsets,
                    n_categories,
                    total,
                    init_centroids^,
                    self.max_iter,
                    rng,
                )
                if run == 0 or result.cost < best_cost:
                    best_cost = result.cost
                    best_n_iter = result.n_iter
                    best_centroids = result.centroids.copy()
                    best_labels = result.labels.copy()
                    best_epoch_costs = result.epoch_costs.copy()

        var centroids = Matrix[Self.compute_dtype](k, d)
        for c in range(k):
            for j in range(d):
                var code = best_centroids[c * d + j]
                centroids[c, j] = categories[j][code]

        self.cluster_centroids_ = centroids^
        self.labels_ = best_labels^
        self.cost_ = Float64(best_cost)
        self.n_iter_ = best_n_iter
        self.epoch_costs_ = best_epoch_costs^
        self.n_features_in_ = d
        self.is_fitted = True

    def predict[in_dtype: DType](self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Assign each sample to the mode with the fewest mismatched attributes.

        Values never seen during fit mismatch every mode. Ties go to the lowest
        cluster index.

        Args:
            X: Categorical matrix of shape $(N, D)$.

        Returns:
            List[Int]: Cluster index of each sample.

        Raises:
            NotFittedError: If KModes has not been fitted.
            DimensionMismatchError: If X.cols != n_features_in_.
        """
        check_is_fitted("KModes", self.is_fitted)
        check_array[in_dtype](X)
        if X.cols != self.n_features_in_:
            raise DimensionMismatchError.error(
                "X.cols == " + String(self.n_features_in_),
                "X.cols == " + String(X.cols),
                "KModes.predict",
            )

        var X_comp = X.cast[Self.compute_dtype]()
        var k = self.cluster_centroids_.rows
        var d = X_comp.cols
        var labels = List[Int](capacity=X_comp.rows)
        for i in range(X_comp.rows):
            var best = 0
            var best_dist = d + 1
            for c in range(k):
                var dist = 0
                for j in range(d):
                    if X_comp[i, j] != self.cluster_centroids_[c, j]:
                        dist += 1
                if dist < best_dist:
                    best_dist = dist
                    best = c
            labels.append(best)
        return labels^

    def fit_predict[
        in_dtype: DType
    ](mut self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Fit the model and return the cluster index of each training sample.

        Args:
            X: Categorical matrix of shape $(N, D)$.

        Returns:
            List[Int]: Cluster index of each sample.
        """
        self.fit[in_dtype](X)
        return self.labels_.copy()
