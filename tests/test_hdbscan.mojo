from std.math import inf, nan
from std.testing import (
    TestSuite,
    assert_equal,
    assert_true,
    assert_raises,
    assert_almost_equal,
)
from strata.core.matrix import Matrix
from strata.core.dataset import Dataset
from strata.base.estimator import (
    fit as fit_dataset,
    predict as predict_dataset,
)
from strata.cluster.hdbscan import HDBSCAN


def _column(values: List[Float64]) -> Matrix[DType.float64]:
    var X = Matrix[DType.float64](len(values), 1)
    for i in range(len(values)):
        X[i, 0] = values[i]
    return X^


def _seven_points() -> Matrix[DType.float64]:
    """Gaps 1, 4, 1.5, 43.5, 2, 3 between consecutive points.

    With min_samples=1 mutual reachability is the plain distance, so the
    single-linkage merges are {0,1}@1, {2,3}@1.5, {4,5}@2, {4,5,6}@3,
    {0..3}@4, and everything@43.5. With min_cluster_size=2 the condensed tree
    is: root splits at lambda 1/43.5 into A={0..3} and B={4,5,6}; A splits at
    lambda 1/4 into A1={0,1} and A2={2,3}; point 6 leaves B at lambda 1/3.
    Stabilities: A = 0.908, B = 1.264, A1 = 1.5, A2 = 0.833, so excess of mass
    prefers A1 + A2 (2.333) over A.
    """
    return _column([0.0, 1.0, 5.0, 6.5, 50.0, 52.0, 55.0])


def _assert_labels(got: List[Int], expected: List[Int]) raises:
    assert_equal(len(got), len(expected))
    for i in range(len(expected)):
        assert_equal(got[i], expected[i], "sample " + String(i))


def test_hdbscan_hand_traced_excess_of_mass_and_leaf() raises:
    var methods: List[String] = ["eom", "leaf"]
    for m in range(len(methods)):
        var hdb = HDBSCAN(
            min_cluster_size=2,
            min_samples=1,
            cluster_selection_method=methods[m],
        )
        hdb.fit(_seven_points())
        # Clusters are numbered by condensed-tree id: B, A1, A2.
        _assert_labels(hdb.labels_, [1, 1, 2, 2, 0, 0, 0])
        # Point 6 left B at lambda 1/3; B's largest lambda is 1/2.
        var expected: List[Float64] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0 / 3.0]
        for i in range(7):
            assert_almost_equal(hdb.probabilities_[i], expected[i], atol=1e-12)


def test_hdbscan_max_cluster_size_rejects_large_clusters() raises:
    # B (3 samples) exceeds the limit and has no sub-clusters, so its samples
    # become noise; A1 and A2 still fit.
    var hdb = HDBSCAN(min_cluster_size=2, min_samples=1, max_cluster_size=2)
    hdb.fit(_seven_points())
    _assert_labels(hdb.labels_, [0, 0, 1, 1, -1, -1, -1])
    for i in range(4, 7):
        assert_equal(hdb.probabilities_[i], 0.0)


def test_hdbscan_size_cap_with_single_cluster_allowed() raises:
    # Only {0, 1} fits under the cap; {5, 6, 6.5}, {50, 52, 55}, and the root
    # are too large. Samples left under the unselected root are noise.
    # (scikit-learn 1.9.1 raises KeyError for this configuration.)
    var hdb = HDBSCAN(
        min_cluster_size=2,
        min_samples=1,
        allow_single_cluster=True,
        max_cluster_size=2,
    )
    var X = _column([0.0, 1.0, 5.0, 6.0, 6.5, 50.0, 52.0, 55.0])
    _assert_labels(hdb.fit_predict(X), [0, 0, -1, -1, -1, -1, -1, -1])


def test_hdbscan_single_cluster_root_threshold() raises:
    # Points 0, 1, 6, 8, 8.5 with min_cluster_size=3: the root's first split
    # leaves {0, 1} (lambda 1/5) and then {6, 8, 8.5} dissolves at lambda 1/2,
    # so the condensed tree is the root alone.
    var X = _column([0.0, 1.0, 6.0, 8.0, 8.5])

    var no_single = HDBSCAN(min_cluster_size=3, min_samples=1)
    _assert_labels(no_single.fit_predict(X), [-1, -1, -1, -1, -1])

    # As the only cluster, the root keeps samples that stayed until its
    # largest lambda (1/2).
    var single = HDBSCAN(
        min_cluster_size=3, min_samples=1, allow_single_cluster=True
    )
    _assert_labels(single.fit_predict(X), [-1, -1, 0, 0, 0])

    # cluster_selection_epsilon=10 lowers the threshold to lambda 1/10.
    var eps = HDBSCAN(
        min_cluster_size=3,
        min_samples=1,
        allow_single_cluster=True,
        cluster_selection_epsilon=10.0,
    )
    _assert_labels(eps.fit_predict(X), [0, 0, 0, 0, 0])
    var expected: List[Float64] = [0.4, 0.4, 1.0, 1.0, 1.0]
    for i in range(5):
        assert_almost_equal(eps.probabilities_[i], expected[i], atol=1e-12)


def test_hdbscan_epsilon_merges_children_into_root() raises:
    # Two pairs split from the root at distance 5. With epsilon 6 both are
    # born below epsilon, so they merge upward: into the root when a single
    # cluster is allowed, otherwise they stay as they are.
    var X = _column([0.0, 1.0, 6.0, 8.0])
    var keep = HDBSCAN(
        min_cluster_size=2, min_samples=1, cluster_selection_epsilon=6.0
    )
    _assert_labels(keep.fit_predict(X), [0, 0, 1, 1])

    var merged = HDBSCAN(
        min_cluster_size=2,
        min_samples=1,
        cluster_selection_epsilon=6.0,
        allow_single_cluster=True,
    )
    _assert_labels(merged.fit_predict(X), [0, 0, 0, 0])


def test_hdbscan_epsilon_keeps_clusters_born_at_epsilon() raises:
    # The pairs are born exactly at distance 5; only clusters born strictly
    # below epsilon are merged.
    var hdb = HDBSCAN(
        min_cluster_size=2,
        min_samples=1,
        cluster_selection_epsilon=5.0,
        allow_single_cluster=True,
    )
    _assert_labels(hdb.fit_predict(_column([0.0, 1.0, 6.0, 8.0])), [0, 0, 1, 1])


def _assert_matches_reference(
    var hdb: HDBSCAN[DType.float64],
    rows: List[List[Float64]],
    labels: List[Int],
    probabilities: List[Float64],
) raises:
    var X = Matrix[DType.float64](len(rows), 2)
    for i in range(len(rows)):
        X[i, 0] = rows[i][0]
        X[i, 1] = rows[i][1]
    hdb.fit(X)
    _assert_labels(hdb.labels_, labels)
    for i in range(len(rows)):
        assert_almost_equal(hdb.probabilities_[i], probabilities[i], atol=1e-9)


def test_hdbscan_matches_scikit_learn_fixtures() raises:
    # Expected labels and probabilities come from scikit-learn 1.9.1 HDBSCAN
    # with the same parameters, on data with 0.1 resolution.

    # All noise: min_samples=7 on 11 samples inflates every core distance.
    _assert_matches_reference(
        HDBSCAN(
            min_cluster_size=2,
            min_samples=7,
            cluster_selection_epsilon=0.5,
            allow_single_cluster=True,
            alpha=0.7,
            max_cluster_size=21,
        ),
        [
            [-0.3, 7.6],
            [-0.4, 6.8],
            [0.3, 8.6],
            [-1.2, 8.5],
            [8.9, 0.0],
            [9.1, 0.1],
            [9.0, 0.3],
            [8.7, 0.1],
            [-10.2, -3.8],
            [-4.9, 10.2],
            [-7.1, 7.1],
        ],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )

    # Manhattan; epsilon merges clusters into their ancestors.
    _assert_matches_reference(
        HDBSCAN(
            min_cluster_size=2,
            cluster_selection_epsilon=1.5,
            allow_single_cluster=True,
            alpha=0.7,
            metric="manhattan",
        ),
        [
            [-1.0, 5.2],
            [-1.2, 5.6],
            [0.8, 5.9],
            [-1.7, 5.9],
            [-0.9, 3.7],
            [-2.3, 4.4],
            [-1.3, 6.4],
            [-2.1, 4.2],
            [-0.4, 5.4],
            [-1.2, 6.4],
            [-0.2, 5.4],
            [-2.2, 4.7],
            [-2.1, 6.0],
            [1.6, 6.4],
            [-1.8, 5.7],
            [-1.5, 4.4],
            [-1.2, 6.3],
            [-4.8, -10.1],
            [6.7, -12.9],
        ],
        [2, 2, 1, 2, -1, 3, 2, 3, 2, 2, 2, 3, 2, 1, 2, 3, 2, 0, 0],
        [
            1.0,
            1.0,
            1.0,
            1.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.5,
            1.0,
            1.0,
            1.0,
        ],
    )

    # Manhattan on a grid: many equal MST weights, merged in edge order.
    _assert_matches_reference(
        HDBSCAN(
            min_cluster_size=2,
            min_samples=1,
            cluster_selection_epsilon=0.5,
            metric="manhattan",
        ),
        [
            [9.4, 7.8],
            [10.0, 8.3],
            [10.1, 7.6],
            [8.3, 7.0],
            [9.1, 7.9],
            [10.0, 7.3],
            [9.0, 7.6],
            [9.5, 7.9],
            [9.8, 7.4],
            [8.1, 7.3],
            [7.8, 7.5],
            [10.8, 8.2],
            [9.6, 8.7],
            [5.1, -6.1],
            [0.6, -2.0],
            [11.5, 12.8],
            [3.9, -13.0],
            [10.8, -4.5],
            [7.4, -0.3],
        ],
        [3, 2, 4, 1, 3, 4, 3, 3, 4, 1, 1, -1, 2, 0, -1, -1, 0, 0, 0],
        [
            1.0,
            1.0,
            0.75,
            1.0,
            0.5,
            1.0,
            0.5,
            1.0,
            1.0,
            1.0,
            1.0,
            0.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.901234567901,
            1.0,
            0.960526315789,
        ],
    )

    # Chebyshev with alpha: the root is the single cluster.
    _assert_matches_reference(
        HDBSCAN(
            min_cluster_size=8,
            min_samples=3,
            allow_single_cluster=True,
            alpha=0.7,
            max_cluster_size=19,
            metric="chebyshev",
        ),
        [
            [-5.8, 5.1],
            [-6.4, 5.9],
            [-6.0, 4.8],
            [-4.9, 5.1],
            [-5.1, 1.5],
            [-4.0, 5.9],
            [-4.9, 4.5],
            [-3.3, 4.3],
            [-4.2, 5.0],
            [-4.0, 3.2],
            [-2.8, 5.1],
        ],
        [0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0],
        [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0],
    )

    # The root's size (sum of its child clusters) is checked against the cap.
    _assert_matches_reference(
        HDBSCAN(
            min_cluster_size=3,
            min_samples=1,
            cluster_selection_epsilon=0.5,
            allow_single_cluster=True,
            max_cluster_size=7,
        ),
        [
            [6.7, -1.8],
            [7.2, -1.9],
            [6.4, -1.0],
            [7.4, -2.7],
            [6.9, -2.4],
            [7.2, -2.6],
            [6.6, -1.3],
            [6.6, -1.6],
            [13.4, -0.1],
            [5.6, -11.5],
            [-6.0, -4.1],
        ],
        [0, 0, 0, 1, 1, 1, 0, 0, -1, -1, -1],
        [
            1.0,
            0.588348405415,
            0.832050294338,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.0,
            0.0,
            0.0,
        ],
    )


def test_hdbscan_duplicate_points() raises:
    # Zero distances give infinite lambdas; members still get probability 1.
    var values = List[Float64]()
    for _ in range(4):
        values.append(1.0)
    for _ in range(4):
        values.append(9.0)
    var hdb = HDBSCAN(min_cluster_size=3)
    var labels = hdb.fit_predict(_column(values))
    assert_true(labels[0] != labels[4])
    for i in range(8):
        assert_equal(labels[i], labels[0] if i < 4 else labels[4])
        assert_equal(hdb.probabilities_[i], 1.0)


def test_hdbscan_infinite_distances_between_groups() raises:
    # Distances across the 1e160 gap overflow to infinity. The spanning tree
    # must still connect the groups (at infinite weight), not loop on itself.
    var n = 40
    var X = Matrix[DType.float64](n, 1)
    for i in range(n):
        X[i, 0] = Float64(i % 2) * 1e160 + Float64(i // 2)
    var hdb = HDBSCAN(min_cluster_size=3)
    var labels = hdb.fit_predict(X)
    assert_true(labels[0] != -1 and labels[1] != -1 and labels[0] != labels[1])
    for i in range(n):
        assert_equal(labels[i], labels[i % 2], "sample " + String(i))


def test_hdbscan_predict() raises:
    var X = _seven_points()
    var hdb = HDBSCAN(min_cluster_size=2, min_samples=2)
    hdb.fit(X)
    var again = hdb.predict(X)
    for i in range(7):
        if hdb.labels_[i] != -1:
            assert_equal(again[i], hdb.labels_[i])

    # Each sample reaches as far as its 2nd-nearest-neighbor distance.
    var q = hdb.predict(_column([0.5, 5.7, 51.0, 30.0, -3.0]))
    assert_equal(q[0], hdb.labels_[0])
    assert_equal(q[1], hdb.labels_[2])
    assert_equal(q[2], hdb.labels_[4])
    assert_equal(q[3], -1)
    assert_equal(q[4], -1)


def test_hdbscan_predict_scales_distances_by_alpha() raises:
    # Sample 1 (at 1.0) has core distance 1. A query at 2.0 is within it, but
    # alpha=0.5 doubles the distance used in mutual reachability.
    var X = _seven_points()
    var plain = HDBSCAN(min_cluster_size=2, min_samples=2)
    var scaled = HDBSCAN(min_cluster_size=2, min_samples=2, alpha=0.5)
    plain.fit(X)
    scaled.fit(X)
    _assert_labels(scaled.labels_, plain.labels_)
    var q = _column([2.0, 0.8])
    var a = plain.predict(q)
    var b = scaled.predict(q)
    assert_equal(a[0], plain.labels_[1])
    assert_equal(b[0], -1)
    assert_equal(b[1], plain.labels_[1])


def test_hdbscan_copy_is_independent_of_refit() raises:
    var X = _seven_points()
    var hdb = HDBSCAN(min_cluster_size=2, min_samples=2)
    hdb.fit(X)
    var snapshot = hdb.copy()
    var labels = hdb.labels_.copy()
    var probs = hdb.probabilities_.copy()

    var X2 = Matrix[DType.float64](6, 2)
    for i in range(6):
        X2[i, 0] = Float64(i // 3) * 10.0 + Float64(i % 3) * 0.1
        X2[i, 1] = Float64(i % 3) * 0.2
    hdb.fit(X2)
    assert_equal(hdb.n_features_in_, 2)
    assert_equal(len(hdb.labels_), 6)
    assert_equal(snapshot.n_features_in_, 1)
    var again = snapshot.predict(X)
    for i in range(7):
        assert_equal(snapshot.labels_[i], labels[i])
        assert_equal(snapshot.probabilities_[i], probs[i])
        assert_equal(again[i], labels[i])


def test_hdbscan_failed_refit_keeps_previous_model() raises:
    var X = _seven_points()
    var hdb = HDBSCAN[DType.float32](min_cluster_size=2, min_samples=2)
    hdb.fit(X)
    var labels = hdb.labels_.copy()

    # A single sample, then a value that overflows float32 after casting.
    with assert_raises():
        hdb.fit(_column([1.0]))
    with assert_raises(contains="compute_dtype"):
        hdb.fit(_column([0.0, 1.0, 1.0e300]))

    assert_true(hdb.is_fitted)
    assert_equal(hdb.n_features_in_, 1)
    _assert_labels(hdb.labels_, labels)
    _assert_labels(hdb.predict(X), labels)


def test_hdbscan_integer_input_and_dataset_functions() raises:
    var expected: List[Int] = [1, 1, 2, 2, 0, 0, 0]
    var from_ints = HDBSCAN(min_cluster_size=2, min_samples=1)
    _assert_labels(
        from_ints.fit_predict(_seven_points().cast[DType.int64]()), expected
    )

    var targets = List[Scalar[DType.float64]](length=7, fill=0.0)
    var ds = Dataset[DType.float64, DType.float64](_seven_points(), targets^)
    var hdb = HDBSCAN(min_cluster_size=2, min_samples=1)
    fit_dataset[HDBSCAN[DType.float64], DType.float64, DType.float64](hdb, ds)
    _assert_labels(hdb.labels_, expected)
    _assert_labels(
        predict_dataset[HDBSCAN[DType.float64], DType.float64, DType.float64](
            hdb, ds
        ),
        expected,
    )


def test_hdbscan_float32() raises:
    var X = _seven_points().cast[DType.float32]()
    var hdb = HDBSCAN[DType.float32](min_cluster_size=2, min_samples=1)
    _assert_labels(hdb.fit_predict(X), [1, 1, 2, 2, 0, 0, 0])


def test_hdbscan_errors() raises:
    with assert_raises():
        _ = HDBSCAN(min_cluster_size=1)
    with assert_raises():
        _ = HDBSCAN(min_samples=0)
    with assert_raises():
        _ = HDBSCAN(cluster_selection_epsilon=-0.5)
    with assert_raises():
        _ = HDBSCAN(max_cluster_size=-1)
    with assert_raises():
        _ = HDBSCAN(alpha=0.0)
    with assert_raises():
        _ = HDBSCAN(cluster_selection_method="dbscan")
    with assert_raises():
        _ = HDBSCAN(metric="cosine", algorithm="kd_tree")
    with assert_raises():
        _ = HDBSCAN(metric="hamming")
    with assert_raises():
        _ = HDBSCAN(metric="minkowski", p=inf[DType.float64]())

    var narrow = HDBSCAN[DType.float32](min_cluster_size=2)
    with assert_raises(contains="compute_dtype"):
        narrow.fit(_column([0.0, 1.0, 1.0e300]))

    var one = HDBSCAN(min_cluster_size=2)
    with assert_raises():
        one.fit(_column([1.0]))
    var too_many = HDBSCAN(min_cluster_size=2, min_samples=8)
    with assert_raises():
        too_many.fit(_seven_points())

    var hdb = HDBSCAN(min_cluster_size=2)
    with assert_raises(contains="NotFittedError"):
        _ = hdb.predict(_seven_points())
    var X_nan = _column([0.0, nan[DType.float64](), 1.0])
    with assert_raises():
        hdb.fit(X_nan)
    hdb.fit(_seven_points())
    with assert_raises(contains="DimensionMismatchError"):
        _ = hdb.predict(Matrix[DType.float64](2, 3))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
