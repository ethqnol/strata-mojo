from ..base.estimator import Clusterer
from ..core.matrix import Matrix
from ..utils.validation import (
    check_array,
    check_floating_dtype,
    check_is_fitted,
)
from ..utils.random import PRNG, permutation
from ..exceptions.errors import (
    InvalidParameterError,
    DimensionMismatchError,
)


def _lower_bound(values: List[Float64], target: Float64) -> Int:
    """Return the first index whose sorted value is >= target."""
    var lo = 0
    var hi = len(values)
    while lo < hi:
        var mid = (lo + hi) // 2
        if values[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _encode_categories[
    dtype: DType
](X: Matrix[dtype], mut codes: List[Int], mut categories: List[List[Float64]]):
    """Replace every value by its rank among the distinct values of its column.

    Args:
        X: Categorical matrix of shape $(N, D)$.
        codes: Output row-major code buffer of length $N \\cdot D$.
        categories: Output sorted distinct values of each column.
    """
    var n = X.rows
    var d = X.cols
    codes = List[Int](length=n * d, fill=0)
    categories = List[List[Float64]](capacity=d)
    for j in range(d):
        var col = List[Float64](capacity=n)
        for i in range(n):
            col.append(Float64(X[i, j]))
        sort(col)
        var uniq = List[Float64]()
        for i in range(n):
            if len(uniq) == 0 or col[i] != uniq[len(uniq) - 1]:
                uniq.append(col[i])
        for i in range(n):
            codes[i * d + j] = _lower_bound(uniq, Float64(X[i, j]))
        categories.append(uniq^)


def _matching_dissim(
    codes: List[Int], row: Int, centroids: List[Int], c: Int, d: Int
) -> Int:
    """Count the attributes where a sample and a centroid disagree."""
    var dist = 0
    var r = row * d
    var cr = c * d
    for j in range(d):
        if codes[r + j] != centroids[cr + j]:
            dist += 1
    return dist


def _nearest_mode(
    codes: List[Int], row: Int, centroids: List[Int], k: Int, d: Int
) -> Int:
    """Index of the closest centroid under matching dissimilarity (lowest wins ties).
    """
    var best = 0
    var best_dist = _matching_dissim(codes, row, centroids, 0, d)
    for c in range(1, k):
        var dist = _matching_dissim(codes, row, centroids, c, d)
        if dist < best_dist:
            best_dist = dist
            best = c
    return best


def _labels_and_cost(
    codes: List[Int],
    centroids: List[Int],
    n: Int,
    k: Int,
    d: Int,
    mut labels: List[Int],
) -> Int:
    """Assign every sample to its nearest centroid and return the total mismatch count.
    """
    var cost = 0
    for i in range(n):
        var c = _nearest_mode(codes, i, centroids, k, d)
        labels[i] = c
        cost += _matching_dissim(codes, i, centroids, c, d)
    return cost


def _copy_row_to_centroid(
    codes: List[Int], row: Int, mut centroids: List[Int], c: Int, d: Int
):
    for j in range(d):
        centroids[c * d + j] = codes[row * d + j]


def _init_random(
    codes: List[Int], n: Int, k: Int, d: Int, seed: Int
) -> List[Int]:
    """Pick k distinct samples uniformly at random as the initial modes."""
    var perm = permutation(n, seed)
    var centroids = List[Int](length=k * d, fill=0)
    for c in range(k):
        _copy_row_to_centroid(codes, perm[c], centroids, c, d)
    return centroids^


def _init_huang(
    codes: List[Int], n: Int, k: Int, d: Int, mut rng: PRNG
) -> List[Int]:
    """Huang (1998) initialization.

    Draws each attribute of each mode from that attribute's empirical
    distribution, then snaps every mode to its closest sample, preferring a
    sample not already used by an earlier mode.
    """
    var centroids = List[Int](length=k * d, fill=0)
    for j in range(d):
        for c in range(k):
            var r = rng.next_int(n)
            centroids[c * d + j] = codes[r * d + j]

    for c in range(k):
        var best_row = -1
        var best_dist = d + 1
        var fallback_row = 0
        var fallback_dist = d + 1
        for i in range(n):
            var dist = _matching_dissim(codes, i, centroids, c, d)
            if dist < fallback_dist:
                fallback_dist = dist
                fallback_row = i
            if dist < best_dist:
                var duplicate = False
                for prev in range(c):
                    if _matching_dissim(codes, i, centroids, prev, d) == 0:
                        duplicate = True
                        break
                if not duplicate:
                    best_dist = dist
                    best_row = i
        var chosen = best_row if best_row >= 0 else fallback_row
        _copy_row_to_centroid(codes, chosen, centroids, c, d)
    return centroids^


def _init_cao(
    codes: List[Int],
    n: Int,
    k: Int,
    d: Int,
    offsets: List[Int],
    total_categories: Int,
) -> List[Int]:
    """Cao et al. (2009) density-based deterministic initialization.

    The first mode is the densest sample, where density is the mean relative
    frequency of a sample's attribute values. Each further mode maximizes
    density times the dissimilarity to the closest mode chosen so far.
    """
    var global_freq = List[Int](length=total_categories, fill=0)
    for i in range(n):
        for j in range(d):
            global_freq[offsets[j] + codes[i * d + j]] += 1

    var density = List[Float64](length=n, fill=0.0)
    var denom = Float64(n) * Float64(d)
    var first = 0
    for i in range(n):
        var s = 0
        for j in range(d):
            s += global_freq[offsets[j] + codes[i * d + j]]
        density[i] = Float64(s) / denom
        if density[i] > density[first]:
            first = i

    var centroids = List[Int](length=k * d, fill=0)
    _copy_row_to_centroid(codes, first, centroids, 0, d)

    var min_score = List[Float64](length=n, fill=0.0)
    for i in range(n):
        min_score[i] = (
            Float64(_matching_dissim(codes, i, centroids, 0, d)) * density[i]
        )

    for c in range(1, k):
        var chosen = 0
        var best_score: Float64 = -1.0
        for i in range(n):
            if min_score[i] > best_score:
                best_score = min_score[i]
                chosen = i
        _copy_row_to_centroid(codes, chosen, centroids, c, d)
        for i in range(n):
            var score = (
                Float64(_matching_dissim(codes, i, centroids, c, d))
                * density[i]
            )
            if score < min_score[i]:
                min_score[i] = score
    return centroids^


def _mode_code(freq: List[Int], base: Int, n_categories: Int) -> Int:
    """Most frequent code in freq[base : base + n_categories] (smallest code wins ties).
    """
    var best = 0
    var best_count = -1
    for t in range(n_categories):
        var count = freq[base + t]
        if count > best_count:
            best_count = count
            best = t
    return best


struct _KModesRun(Movable):
    """Outcome of one k-modes run from a single initialization."""

    var centroids: List[Int]
    var labels: List[Int]
    var cost: Int
    var n_iter: Int
    var epoch_costs: List[Float64]

    def __init__(
        out self,
        var centroids: List[Int],
        var labels: List[Int],
        cost: Int,
        n_iter: Int,
        var epoch_costs: List[Float64],
    ):
        self.centroids = centroids^
        self.labels = labels^
        self.cost = cost
        self.n_iter = n_iter
        self.epoch_costs = epoch_costs^


struct _ModeTables(Movable):
    """Per-cluster category counts that keep each mode current as samples move.
    """

    var k: Int
    var d: Int
    var total: Int
    var offsets: List[Int]
    var n_categories: List[Int]
    var freq: List[Int]
    var sizes: List[Int]

    def __init__(
        out self,
        k: Int,
        d: Int,
        offsets: List[Int],
        n_categories: List[Int],
        total: Int,
    ):
        self.k = k
        self.d = d
        self.total = total
        self.offsets = offsets.copy()
        self.n_categories = n_categories.copy()
        self.freq = List[Int](length=k * total, fill=0)
        self.sizes = List[Int](length=k, fill=0)

    def base(self, c: Int, j: Int) -> Int:
        return c * self.total + self.offsets[j]

    def add(mut self, codes: List[Int], row: Int, c: Int):
        self.sizes[c] += 1
        for j in range(self.d):
            self.freq[self.base(c, j) + codes[row * self.d + j]] += 1

    def mode(self, c: Int, j: Int) -> Int:
        return _mode_code(self.freq, self.base(c, j), self.n_categories[j])

    def move(
        mut self,
        codes: List[Int],
        row: Int,
        to_c: Int,
        from_c: Int,
        mut centroids: List[Int],
        mut membership: List[Int],
    ):
        """Move a sample between clusters, updating both modes incrementally.

        The destination mode switches to the sample's value only when that value
        becomes strictly more frequent; the source mode is recomputed only if it
        held the departing value.
        """
        membership[row] = to_c
        self.sizes[to_c] += 1
        self.sizes[from_c] -= 1
        var d = self.d
        for j in range(d):
            var code = codes[row * d + j]
            var to_base = self.base(to_c, j)
            self.freq[to_base + code] += 1
            var to_mode = centroids[to_c * d + j]
            if self.freq[to_base + to_mode] < self.freq[to_base + code]:
                centroids[to_c * d + j] = code

            var from_base = self.base(from_c, j)
            self.freq[from_base + code] -= 1
            if centroids[from_c * d + j] == code:
                centroids[from_c * d + j] = self.mode(from_c, j)


def _run_kmodes(
    codes: List[Int],
    n: Int,
    d: Int,
    k: Int,
    offsets: List[Int],
    n_categories: List[Int],
    total: Int,
    var centroids: List[Int],
    max_iter: Int,
    mut rng: PRNG,
) -> _KModesRun:
    """Run Huang's k-modes iterations from the given initial modes."""
    var tables = _ModeTables(k, d, offsets, n_categories, total)
    var membership = List[Int](length=n, fill=0)
    for i in range(n):
        var c = _nearest_mode(codes, i, centroids, k, d)
        membership[i] = c
        tables.add(codes, i, c)

    for c in range(k):
        for j in range(d):
            if tables.sizes[c] == 0:
                var r = rng.next_int(n)
                centroids[c * d + j] = codes[r * d + j]
            else:
                centroids[c * d + j] = tables.mode(c, j)

    var labels = List[Int](length=n, fill=0)
    var cost = _labels_and_cost(codes, centroids, n, k, d, labels)
    var epoch_costs = List[Float64]()
    epoch_costs.append(Float64(cost))

    var n_iter = 0
    var converged = False
    while n_iter < max_iter and not converged:
        n_iter += 1
        var moves = 0
        for i in range(n):
            var c = _nearest_mode(codes, i, centroids, k, d)
            var old_c = membership[i]
            if c == old_c:
                continue
            moves += 1
            tables.move(codes, i, c, old_c, centroids, membership)

            if tables.sizes[old_c] == 0:
                # Refill the emptied cluster with a random member of the largest one.
                var from_c = 0
                for cc in range(1, k):
                    if tables.sizes[cc] > tables.sizes[from_c]:
                        from_c = cc
                var members = List[Int]()
                for r in range(n):
                    if membership[r] == from_c:
                        members.append(r)
                var pick = members[rng.next_int(len(members))]
                tables.move(codes, pick, old_c, from_c, centroids, membership)

        var new_cost = _labels_and_cost(codes, centroids, n, k, d, labels)
        converged = moves == 0 or new_cost >= cost
        epoch_costs.append(Float64(new_cost))
        cost = new_cost

    return _KModesRun(centroids^, labels^, cost, n_iter, epoch_costs^)


def _unique_rows(codes: List[Int], n: Int, d: Int, limit: Int) -> List[Int]:
    """Indices of the first occurrence of each distinct row, stopping past limit.
    """
    var firsts = List[Int]()
    for i in range(n):
        var seen = False
        for u in range(len(firsts)):
            var same = True
            var a = i * d
            var b = firsts[u] * d
            for j in range(d):
                if codes[a + j] != codes[b + j]:
                    same = False
                    break
            if same:
                seen = True
                break
        if not seen:
            firsts.append(i)
            if len(firsts) > limit:
                break
    return firsts^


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

    def fit[in_dtype: DType](mut self, X: Matrix[in_dtype]) raises:
        """Compute cluster modes from categorical data.

        Args:
            X: Categorical matrix of shape $(N, D)$.

        Raises:
            DimensionMismatchError: If X is empty.
            InvalidParameterError: If X contains NaN or Inf.
        """
        check_array[in_dtype](X)
        var X_comp = X.cast[Self.compute_dtype]()
        var n = X_comp.rows
        var d = X_comp.cols
        var k = self.n_clusters

        var codes = List[Int]()
        var categories = List[List[Float64]]()
        _encode_categories(X_comp, codes, categories)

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
                centroids[c, j] = Scalar[Self.compute_dtype](
                    categories[j][code]
                )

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
