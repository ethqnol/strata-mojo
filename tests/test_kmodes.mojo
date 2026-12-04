from std.math import nan
from std.testing import (
    TestSuite,
    assert_equal,
    assert_true,
    assert_raises,
)
from strata.core.matrix import Matrix
from strata.core.dataset import Dataset
from strata.base.estimator import (
    fit as fit_dataset,
    predict as predict_dataset,
)
from strata.cluster.kmodes import KModes
from strata.utils.random import PRNG


def _three_groups() -> Matrix[DType.float64]:
    """Three categorical groups, each with exactly one off-mode entry.

    Group A (rows 0-4) has mode [0, 1, 2], group B (rows 5-9) mode [3, 4, 5],
    group C (rows 10-13) mode [7, 7, 7]. The optimal cost is 3.
    """
    var rows = List[List[Float64]]()
    rows.append([0.0, 1.0, 2.0])
    rows.append([0.0, 1.0, 2.0])
    rows.append([0.0, 1.0, 2.0])
    rows.append([0.0, 1.0, 5.0])
    rows.append([0.0, 1.0, 2.0])
    rows.append([3.0, 4.0, 5.0])
    rows.append([3.0, 4.0, 5.0])
    rows.append([3.0, 4.0, 6.0])
    rows.append([3.0, 4.0, 5.0])
    rows.append([3.0, 4.0, 5.0])
    rows.append([7.0, 7.0, 7.0])
    rows.append([7.0, 7.0, 7.0])
    rows.append([7.0, 8.0, 7.0])
    rows.append([7.0, 7.0, 7.0])
    var X = Matrix[DType.float64](len(rows), 3)
    for i in range(len(rows)):
        for j in range(3):
            X[i, j] = rows[i][j]
    return X^


def _random_categorical(
    n: Int, d: Int, n_values: Int, seed: Int
) -> Matrix[DType.float64]:
    var rng = PRNG(seed)
    var X = Matrix[DType.float64](n, d)
    for i in range(n):
        for j in range(d):
            X[i, j] = Float64(rng.next_int(n_values))
    return X^


def _mismatch_cost(
    X: Matrix[DType.float64],
    centroids: Matrix[DType.float64],
    labels: List[Int],
) -> Float64:
    var cost = 0.0
    for i in range(X.rows):
        for j in range(X.cols):
            if X[i, j] != centroids[labels[i], j]:
                cost += 1.0
    return cost


def _from_rows(rows: List[List[Float64]]) -> Matrix[DType.float64]:
    var X = Matrix[DType.float64](len(rows), len(rows[0]))
    for i in range(len(rows)):
        for j in range(len(rows[0])):
            X[i, j] = rows[i][j]
    return X^


def _best_two_cluster_cost(X: Matrix[DType.float64]) -> Float64:
    """Optimal k-modes cost for k=2, by enumerating every 2-partition."""
    var n = X.rows
    var best = Float64(n * X.cols)
    for mask in range(1 << (n - 1)):
        var cost = 0
        for c in range(2):
            for j in range(X.cols):
                var size = 0
                var top = 0
                for a in range(n):
                    if (0 if a == 0 else (mask >> (a - 1)) & 1) != c:
                        continue
                    size += 1
                    var count = 0
                    for b in range(n):
                        var cb = 0 if b == 0 else (mask >> (b - 1)) & 1
                        if cb == c and X[b, j] == X[a, j]:
                            count += 1
                    top = max(top, count)
                cost += size - top
        best = min(best, Float64(cost))
    return best


def test_kmodes_cao_reaches_optimum_when_modes_shift() raises:
    # On these instances samples move between clusters after initialization,
    # so a cluster's mode must be recomputed when a sample carrying it leaves.
    var datasets = List[List[List[Float64]]]()
    datasets.append(
        [
            [2.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [2.0, 2.0, 1.0],
            [0.0, 2.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 2.0, 0.0],
            [1.0, 2.0, 0.0],
            [0.0, 2.0, 1.0],
            [1.0, 0.0, 2.0],
            [1.0, 0.0, 1.0],
        ]
    )
    datasets.append(
        [
            [0.0, 1.0, 2.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 2.0],
            [0.0, 2.0, 2.0],
            [2.0, 2.0, 1.0],
            [2.0, 2.0, 1.0],
            [0.0, 2.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            [2.0, 0.0, 0.0],
        ]
    )
    for t in range(len(datasets)):
        var X = _from_rows(datasets[t])
        var km = KModes(n_clusters=2, init="cao")
        km.fit(X)
        assert_true(km.n_iter_ >= 2, "expected samples to move")
        assert_equal(km.cost_, _best_two_cluster_cost(X))
        assert_equal(
            km.cost_, _mismatch_cost(X, km.cluster_centroids_, km.labels_)
        )


def test_kmodes_recovers_groups_for_every_init() raises:
    var X = _three_groups()
    var inits = List[String]()
    inits.append("cao")
    inits.append("huang")
    inits.append("random")

    for t in range(len(inits)):
        var km = KModes(n_clusters=3, init=inits[t], n_init=10)
        var labels = km.fit_predict(X)

        var a = labels[0]
        var b = labels[5]
        var c = labels[10]
        assert_true(a != b and b != c and a != c, inits[t])
        for i in range(14):
            var expected = a if i < 5 else (b if i < 10 else c)
            assert_equal(labels[i], expected, inits[t])

        # Each mode is the per-attribute majority of its group.
        assert_equal(km.cluster_centroids_[a, 0], 0.0)
        assert_equal(km.cluster_centroids_[a, 1], 1.0)
        assert_equal(km.cluster_centroids_[a, 2], 2.0)
        assert_equal(km.cluster_centroids_[b, 0], 3.0)
        assert_equal(km.cluster_centroids_[b, 1], 4.0)
        assert_equal(km.cluster_centroids_[b, 2], 5.0)
        assert_equal(km.cluster_centroids_[c, 0], 7.0)
        assert_equal(km.cluster_centroids_[c, 1], 7.0)
        assert_equal(km.cluster_centroids_[c, 2], 7.0)

        assert_equal(km.cost_, 3.0, inits[t])
        assert_equal(km.epoch_costs_[len(km.epoch_costs_) - 1], km.cost_)


def test_kmodes_cao_ignores_random_state() raises:
    var X = _three_groups()
    var km1 = KModes(n_clusters=3, init="cao", random_state=1)
    var km2 = KModes(n_clusters=3, init="cao", random_state=999)
    km1.fit(X)
    km2.fit(X)
    for i in range(X.rows):
        assert_equal(km1.labels_[i], km2.labels_[i])
    assert_equal(km1.cost_, km2.cost_)


def test_kmodes_keeps_arbitrary_category_values() raises:
    # Categories are matched by equality, so non-integer and negative values work.
    var X = Matrix[DType.float64](6, 2)
    for i in range(3):
        X[i, 0] = -1.5
        X[i, 1] = 1.0e6
    for i in range(3, 6):
        X[i, 0] = 2.25
        X[i, 1] = -7.0
    X[2, 1] = 0.125

    var km = KModes(n_clusters=2, init="huang")
    km.fit(X)
    var a = km.labels_[0]
    var b = km.labels_[3]
    assert_true(a != b)
    assert_equal(km.labels_[2], a)
    assert_equal(km.cluster_centroids_[a, 0], -1.5)
    assert_equal(km.cluster_centroids_[a, 1], 1.0e6)
    assert_equal(km.cluster_centroids_[b, 0], 2.25)
    assert_equal(km.cluster_centroids_[b, 1], -7.0)
    assert_equal(km.cost_, 1.0)


def test_kmodes_fewer_distinct_rows_than_clusters() raises:
    var X = Matrix[DType.float64](6, 2)
    for i in range(6):
        X[i, 0] = Float64(i % 3)
        X[i, 1] = Float64((i % 3) * 10)

    var km = KModes(n_clusters=5)
    km.fit(X)
    assert_equal(km.cluster_centroids_.rows, 3)
    assert_equal(km.cost_, 0.0)
    assert_equal(km.n_iter_, 0)
    for i in range(6):
        assert_equal(km.labels_[i], km.labels_[i % 3])
        var c = km.labels_[i]
        assert_equal(km.cluster_centroids_[c, 0], X[i, 0])
        assert_equal(km.cluster_centroids_[c, 1], X[i, 1])
    assert_true(km.labels_[0] != km.labels_[1])
    assert_true(km.labels_[1] != km.labels_[2])
    assert_true(km.labels_[0] != km.labels_[2])


def test_kmodes_invariants_on_noisy_data() raises:
    # Pseudo-random data exercises empty-cluster repair and the cost-based stop.
    var X = _random_categorical(80, 5, 3, 7)
    var inits = List[String]()
    inits.append("cao")
    inits.append("huang")
    inits.append("random")

    for t in range(len(inits)):
        var km = KModes(n_clusters=6, init=inits[t], max_iter=50)
        km.fit(X)
        assert_equal(len(km.labels_), 80)
        assert_true(km.n_iter_ >= 1 and km.n_iter_ <= 50)

        # Labels are the nearest modes, and cost_ is their total mismatch.
        var again = km.predict(X)
        for i in range(80):
            assert_equal(again[i], km.labels_[i], inits[t])
        assert_equal(
            km.cost_, _mismatch_cost(X, km.cluster_centroids_, km.labels_)
        )
        assert_equal(km.epoch_costs_[len(km.epoch_costs_) - 1], km.cost_)
        assert_equal(len(km.epoch_costs_), km.n_iter_ + 1)


def test_kmodes_more_inits_never_hurt() raises:
    # Run 0 uses the same seed regardless of n_init, so the best of 10 runs
    # can only match or beat a single run.
    var X = _random_categorical(60, 4, 4, 11)
    var inits = List[String]()
    inits.append("huang")
    inits.append("random")
    for t in range(len(inits)):
        var single = KModes(n_clusters=5, init=inits[t], n_init=1)
        var many = KModes(n_clusters=5, init=inits[t], n_init=10)
        single.fit(X)
        many.fit(X)
        assert_true(many.cost_ <= single.cost_, inits[t])


def test_kmodes_predict_unseen_and_ties() raises:
    var X = _three_groups()
    var km = KModes(n_clusters=3)
    km.fit(X)

    var Q = Matrix[DType.float64](3, 3)
    # One unseen value: still closest to group A's mode.
    Q[0, 0] = 0.0
    Q[0, 1] = 1.0
    Q[0, 2] = 99.0
    # Group B's mode exactly.
    Q[1, 0] = 3.0
    Q[1, 1] = 4.0
    Q[1, 2] = 5.0
    # Mismatches every mode equally: the lowest cluster index wins.
    Q[2, 0] = 99.0
    Q[2, 1] = 99.0
    Q[2, 2] = 99.0

    var preds = km.predict(Q)
    assert_equal(preds[0], km.labels_[0])
    assert_equal(preds[1], km.labels_[5])
    assert_equal(preds[2], 0)


def test_kmodes_float32() raises:
    var X64 = _three_groups()
    var X = X64.cast[DType.float32]()
    var km = KModes[DType.float32](n_clusters=3)
    km.fit(X)
    assert_equal(km.cost_, 3.0)
    assert_equal(km.labels_[0], km.labels_[4])
    assert_true(km.labels_[0] != km.labels_[5])


def test_kmodes_integer_input_is_exact() raises:
    # Integer codes are matched exactly, and casting must not merge them.
    var X = _three_groups().cast[DType.int64]()
    var km = KModes(n_clusters=3)
    km.fit(X)
    assert_equal(km.cost_, 3.0)
    assert_equal(km.cluster_centroids_[km.labels_[5], 2], 5.0)

    # 2^60 and 2^60 + 1 are distinct int64 categories but equal as float64.
    var big = Matrix[DType.int64](4, 1)
    for i in range(4):
        big[i, 0] = Int64(1 << 60) + Int64(i % 2)
    var km_big = KModes(n_clusters=2)
    with assert_raises(contains="not distinct"):
        km_big.fit(big)

    # 2^24 and 2^24 + 1 collide in float32.
    var near = Matrix[DType.float64](4, 1)
    for i in range(4):
        near[i, 0] = 16777216.0 + Float64(i % 2)
    var km32 = KModes[DType.float32](n_clusters=2)
    with assert_raises(contains="not distinct"):
        km32.fit(near)
    var km64 = KModes(n_clusters=2)
    km64.fit(near)
    assert_true(km64.labels_[0] != km64.labels_[1])


def test_kmodes_copy_is_independent_of_refit() raises:
    var X = _three_groups()
    var km = KModes(n_clusters=3)
    km.fit(X)
    var snapshot = km.copy()
    var labels = km.labels_.copy()

    # Refit the original on a different shape.
    km.fit(_random_categorical(30, 5, 3, 2))
    assert_equal(km.n_features_in_, 5)
    assert_equal(snapshot.n_features_in_, 3)
    assert_equal(snapshot.cluster_centroids_.cols, 3)
    assert_equal(snapshot.cost_, 3.0)
    var again = snapshot.predict(X)
    for i in range(X.rows):
        assert_equal(snapshot.labels_[i], labels[i])
        assert_equal(again[i], labels[i])


def test_kmodes_failed_refit_keeps_previous_model() raises:
    var X = _three_groups()
    var km = KModes(n_clusters=3)
    km.fit(X)
    var labels = km.labels_.copy()

    # Fails after categories are encoded: 2^60 and 2^60 + 1 collide.
    var big = Matrix[DType.int64](4, 1)
    for i in range(4):
        big[i, 0] = Int64(1 << 60) + Int64(i % 2)
    with assert_raises(contains="not distinct"):
        km.fit(big)

    assert_true(km.is_fitted)
    assert_equal(km.n_features_in_, 3)
    assert_equal(km.cost_, 3.0)
    assert_equal(len(km.labels_), X.rows)
    for i in range(X.rows):
        assert_equal(km.labels_[i], labels[i])
    _ = km.predict(X)


def test_kmodes_dataset_functions() raises:
    var targets = List[Scalar[DType.float64]](length=14, fill=0.0)
    var ds = Dataset[DType.float64, DType.float64](_three_groups(), targets^)
    var km = KModes(n_clusters=3)
    fit_dataset[KModes[DType.float64], DType.float64, DType.float64](km, ds)
    var preds = predict_dataset[
        KModes[DType.float64], DType.float64, DType.float64
    ](km, ds)
    for i in range(14):
        assert_equal(preds[i], km.labels_[i])
    assert_equal(km.cost_, 3.0)


def test_kmodes_errors() raises:
    with assert_raises():
        _ = KModes(n_clusters=0)
    with assert_raises():
        _ = KModes(max_iter=0)
    with assert_raises():
        _ = KModes(n_init=0)
    with assert_raises():
        _ = KModes(init="k-means++")

    var km = KModes(n_clusters=2)
    var X = _three_groups()
    with assert_raises(contains="NotFittedError"):
        _ = km.predict(X)

    var X_nan = Matrix[DType.float64](3, 2)
    X_nan[1, 1] = nan[DType.float64]()
    with assert_raises():
        km.fit(X_nan)

    km.fit(X)
    var wrong = Matrix[DType.float64](2, 4)
    with assert_raises(contains="DimensionMismatchError"):
        _ = km.predict(wrong)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
