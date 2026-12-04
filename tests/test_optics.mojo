from std.math import inf, isinf, nan, sqrt, pow
from std.testing import (
    TestSuite,
    assert_equal,
    assert_true,
    assert_false,
    assert_raises,
    assert_almost_equal,
)
from strata.core.matrix import Matrix
from strata.core.dataset import Dataset
from strata.base.estimator import (
    fit as fit_dataset,
    predict as predict_dataset,
)
from strata.cluster.optics import OPTICS
from strata.cluster.dbscan import DBSCAN
from strata.utils.random import PRNG


def _column(values: List[Float64]) -> Matrix[DType.float64]:
    var X = Matrix[DType.float64](len(values), 1)
    for i in range(len(values)):
        X[i, 0] = values[i]
    return X^


def _two_groups() -> Matrix[DType.float64]:
    """1-D points 0..3 and 13..16: unit spacing inside, a gap of 10 between."""
    return _column([0.0, 1.0, 2.0, 3.0, 13.0, 14.0, 15.0, 16.0])


def _uniform(mut rng: PRNG) -> Float64:
    return Float64(rng.next_u64() >> 11) / Float64(1 << 53)


def _blobs_with_noise() -> Matrix[DType.float64]:
    """Three dense 2x2 squares of 40 points each plus 12 sparse outliers."""
    var rng = PRNG(3)
    var X = Matrix[DType.float64](132, 2)
    var cx: List[Float64] = [0.0, 6.0, 0.0]
    var cy: List[Float64] = [0.0, 0.0, 6.0]
    for c in range(3):
        for t in range(40):
            var i = c * 40 + t
            X[i, 0] = cx[c] + 2.0 * _uniform(rng) - 1.0
            X[i, 1] = cy[c] + 2.0 * _uniform(rng) - 1.0
    for t in range(12):
        X[120 + t, 0] = 20.0 * _uniform(rng) - 7.0
        X[120 + t, 1] = 20.0 * _uniform(rng) - 7.0
    return X^


def test_optics_reachability_graph_on_a_line() raises:
    # Core distance = distance to the nearest other point (min_samples=2).
    var X = _column([0.0, 1.0, 3.0, 7.0])
    var algorithms: List[String] = ["kd_tree", "brute"]
    for a in range(len(algorithms)):
        var optics = OPTICS(min_samples=2, algorithm=algorithms[a])
        optics.fit(X)
        var expected_core: List[Float64] = [1.0, 1.0, 2.0, 4.0]
        var expected_reach: List[Float64] = [
            inf[DType.float64](),
            1.0,
            2.0,
            4.0,
        ]
        var expected_pred: List[Int] = [-1, 0, 1, 2]
        for i in range(4):
            assert_equal(optics.ordering_[i], i, algorithms[a])
            assert_equal(optics.core_distances_[i], expected_core[i])
            assert_equal(optics.reachability_[i], expected_reach[i])
            assert_equal(optics.predecessor_[i], expected_pred[i])


def test_optics_max_eps_leaves_far_points_unreachable() raises:
    var X = _column([0.0, 1.0, 3.0, 7.0])
    var optics = OPTICS(min_samples=2, max_eps=2.5)
    optics.fit(X)
    assert_equal(optics.core_distances_[2], 2.0)
    assert_true(isinf(optics.core_distances_[3]))
    assert_equal(optics.reachability_[1], 1.0)
    assert_equal(optics.reachability_[2], 2.0)
    assert_true(isinf(optics.reachability_[3]))
    assert_equal(optics.predecessor_[3], -1)


def test_optics_xi_hand_traced_two_groups() raises:
    # Reachability plot [inf, 1, 1, 1, 10, 1, 1, 1]: one steep drop at 0, one
    # steep rise into the gap at 3, a steep drop at 4, and the end of the plot.
    var optics = OPTICS(min_samples=2, xi=0.05)
    var labels = optics.fit_predict(_two_groups())

    var expected_reach: List[Float64] = [
        inf[DType.float64](),
        1.0,
        1.0,
        1.0,
        10.0,
        1.0,
        1.0,
        1.0,
    ]
    for i in range(8):
        assert_equal(optics.ordering_[i], i)
        assert_equal(optics.reachability_[i], expected_reach[i])
        assert_equal(optics.predecessor_[i], i - 1)
        assert_equal(labels[i], 0 if i < 4 else 1)

    # Both groups, then the region that encloses them, smaller first.
    assert_equal(optics.cluster_hierarchy_.rows, 3)
    var expected: List[Int] = [0, 3, 4, 7, 0, 7]
    for t in range(3):
        assert_equal(Int(optics.cluster_hierarchy_[t, 0]), expected[2 * t])
        assert_equal(Int(optics.cluster_hierarchy_[t, 1]), expected[2 * t + 1])


def _assert_matches_reference(
    var optics: OPTICS[DType.float64],
    rows: List[List[Float64]],
    labels: List[Int],
    ordering: List[Int],
    hierarchy: List[Int],
) raises:
    var X = Matrix[DType.float64](len(rows), 2)
    for i in range(len(rows)):
        X[i, 0] = rows[i][0]
        X[i, 1] = rows[i][1]
    optics.fit(X)
    for i in range(len(rows)):
        assert_equal(optics.labels_[i], labels[i])
        assert_equal(optics.ordering_[i], ordering[i])
    assert_equal(optics.cluster_hierarchy_.rows, len(hierarchy) // 2)
    for t in range(optics.cluster_hierarchy_.rows):
        assert_equal(Int(optics.cluster_hierarchy_[t, 0]), hierarchy[2 * t])
        assert_equal(Int(optics.cluster_hierarchy_[t, 1]), hierarchy[2 * t + 1])


def test_optics_matches_scikit_learn_fixtures() raises:
    # Expected labels, ordering, and Xi hierarchy come from scikit-learn 1.9.1
    # with the same parameters (Strata's euclidean = sklearn's minkowski, p=2,
    # which computes distances the same way). The later fixtures sit on a
    # 0.01 grid, where many distances tie and the 15-decimal rounding of
    # reachabilities decides the ordering.

    # Three blobs plus outliers, default Xi settings.
    _assert_matches_reference(
        OPTICS(min_samples=4),
        [
            [0.6, 1.1],
            [-1.5, -0.1],
            [0.6, 0.8],
            [0.4, 0.9],
            [0.2, 0.3],
            [0.1, -0.6],
            [-0.5, 0.2],
            [-0.3, 0.8],
            [0.8, 1.1],
            [-0.0, 0.8],
            [4.3, 0.3],
            [5.1, 1.2],
            [3.7, -0.4],
            [5.3, 0.3],
            [6.0, 1.3],
            [5.2, 1.2],
            [5.7, 0.9],
            [5.9, 0.6],
            [4.8, 0.5],
            [5.5, 1.0],
            [1.6, 7.0],
            [1.8, 5.9],
            [2.2, 6.9],
            [1.9, 6.4],
            [2.0, 5.3],
            [2.4, 6.5],
            [1.9, 6.0],
            [1.2, 5.2],
            [-0.4, 1.9],
            [1.4, 3.1],
            [7.3, 4.2],
            [4.5, 3.7],
        ],
        [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            -1,
            -1,
            -1,
        ],
        [
            0,
            2,
            3,
            8,
            9,
            4,
            7,
            6,
            5,
            1,
            28,
            29,
            27,
            21,
            23,
            25,
            26,
            22,
            20,
            24,
            31,
            11,
            15,
            16,
            14,
            17,
            19,
            13,
            18,
            10,
            12,
            30,
        ],
        [0, 10, 12, 19, 0, 19, 21, 30, 0, 31],
    )

    # Chebyshev; cluster boundaries need both start and end alignment.
    _assert_matches_reference(
        OPTICS(
            min_samples=3,
            metric="chebyshev",
            min_cluster_size=3,
            predecessor_correction=False,
        ),
        [
            [9.77, 7.88],
            [10.1, 4.8],
            [9.02, 4.78],
            [9.49, 4.49],
            [8.73, 2.29],
            [9.66, 4.24],
            [6.1, 4.65],
            [10.23, 6.27],
            [8.69, 6.44],
            [7.5, 3.94],
            [8.12, 3.47],
            [9.5, 3.49],
            [5.07, -11.87],
            [3.32, 6.54],
            [5.09, -9.31],
            [5.01, 10.91],
            [2.52, -2.9],
            [5.1, -2.63],
            [8.07, 6.92],
        ],
        [-1, 0, 0, 0, -1, 0, -1, -1, 1, -1, -1, 0, -1, 1, -1, -1, -1, -1, 1],
        [0, 7, 1, 3, 2, 5, 11, 4, 10, 9, 6, 8, 18, 13, 15, 17, 16, 14, 12],
        [2, 6, 1, 10, 11, 13, 0, 18],
    )

    # Manhattan; a steep area tolerates exactly min_samples flat points.
    _assert_matches_reference(
        OPTICS(
            min_samples=4,
            metric="manhattan",
            min_cluster_size=3,
            predecessor_correction=False,
        ),
        [
            [4.31, 0.65],
            [-0.57, 0.19],
            [2.4, 1.91],
            [3.59, 2.55],
            [2.79, 0.68],
            [3.3, -0.96],
            [3.43, 0.62],
            [4.55, 4.76],
            [2.31, 3.98],
            [1.87, 2.37],
            [1.09, 0.94],
            [3.9, 5.08],
            [4.23, -0.01],
            [5.04, 1.84],
            [3.64, 0.71],
            [-7.07, -5.38],
            [-3.94, -10.42],
            [-13.18, -1.42],
            [12.59, 11.65],
            [1.66, 4.74],
            [-5.14, -3.22],
            [11.12, 10.58],
            [-4.26, -3.1],
        ],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [
            0,
            6,
            4,
            12,
            14,
            2,
            5,
            3,
            9,
            13,
            10,
            8,
            19,
            1,
            11,
            7,
            22,
            15,
            20,
            16,
            17,
            21,
            18,
        ],
        [0, 22],
    )

    # Chebyshev on a grid; equal distances must tie for the ordering to match.
    _assert_matches_reference(
        OPTICS(
            min_samples=7,
            metric="chebyshev",
            xi=0.1,
            min_cluster_size=3,
            predecessor_correction=False,
        ),
        [
            [7.27, -0.67],
            [10.3, -3.51],
            [12.21, -1.93],
            [11.04, -1.07],
            [8.56, -1.39],
            [5.36, 0.97],
            [4.87, 2.72],
            [3.32, 3.08],
            [4.58, 1.28],
            [6.22, 1.97],
            [3.11, 1.41],
            [3.71, 1.76],
            [4.03, 1.1],
            [5.6, -0.38],
            [4.86, 1.21],
            [4.9, -1.12],
            [3.5, 1.02],
            [6.35, 0.1],
            [3.32, 1.26],
            [4.9, 0.8],
            [11.0, 12.77],
            [-7.8, -2.9],
            [7.27, -7.19],
        ],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [
            0,
            4,
            5,
            8,
            11,
            12,
            14,
            16,
            18,
            19,
            10,
            6,
            13,
            7,
            9,
            17,
            15,
            1,
            3,
            2,
            22,
            20,
            21,
        ],
        [0, 22],
    )


def test_optics_dbscan_extraction_border_and_seed_points() raises:
    # Points 0, 1, 2, 2.9 with min_samples=3 and eps=1: only 1 and 2 are core.
    # Ordering is 0, 1, 2, 3 with reachability [inf, 2, 1, 1]. Point 3 is a
    # border point reached within eps; point 0 was the seed, so it is never
    # reached and stays noise even though DBSCAN would make it a border point.
    var optics = OPTICS(min_samples=3, cluster_method="dbscan", eps=1.0)
    var labels = optics.fit_predict(_column([0.0, 1.0, 2.0, 2.9]))
    assert_equal(labels[0], -1)
    assert_equal(labels[1], 0)
    assert_equal(labels[2], 0)
    assert_equal(labels[3], 0)


def test_optics_min_cluster_size_drops_small_valleys() raises:
    # Neither 4-point group can satisfy min_cluster_size=5; only the region
    # enclosing both survives as a single cluster.
    var optics = OPTICS(min_samples=2, min_cluster_size=5)
    var labels = optics.fit_predict(_two_groups())
    assert_equal(optics.cluster_hierarchy_.rows, 1)
    for i in range(8):
        assert_equal(labels[i], 0)


def test_optics_metric_distances() raises:
    # Two points (1, 0) and (0, 1): reachability of the second is their distance.
    var X = Matrix[DType.float64](2, 2)
    X[0, 0] = 1.0
    X[1, 1] = 1.0
    var metrics: List[String] = [
        "euclidean",
        "sqeuclidean",
        "manhattan",
        "chebyshev",
        "minkowski",
        "cosine",
    ]
    var expected: List[Float64] = [
        sqrt(2.0),
        2.0,
        2.0,
        1.0,
        pow(2.0, 1.0 / 3.0),
        1.0,
    ]
    for m in range(len(metrics)):
        var optics = OPTICS(min_samples=2, metric=metrics[m], p=3.0)
        optics.fit(X)
        assert_almost_equal(
            optics.reachability_[1], expected[m], atol=1e-12, msg=metrics[m]
        )
        assert_almost_equal(
            optics.core_distances_[0], expected[m], atol=1e-12, msg=metrics[m]
        )


def test_optics_dbscan_extraction_matches_dbscan() raises:
    var X = _blobs_with_noise()
    var eps = 0.5
    var db = DBSCAN(eps=eps, min_samples=5)
    db.fit(X)
    var optics = OPTICS(min_samples=5, cluster_method="dbscan", eps=eps)
    optics.fit(X)
    assert_true(db.n_clusters_ >= 3)

    # Core samples get the same partition (up to renaming).
    var core = db.core_sample_indices_.copy()
    var core_set = List[Bool](length=X.rows, fill=False)
    for a in range(len(core)):
        core_set[core[a]] = True
        assert_true(optics.labels_[core[a]] >= 0)
        for b in range(len(core)):
            var same_db = db.labels_[core[a]] == db.labels_[core[b]]
            var same_op = optics.labels_[core[a]] == optics.labels_[core[b]]
            assert_equal(same_db, same_op)

    # DBSCAN noise is always OPTICS noise, and core status agrees.
    for i in range(X.rows):
        if db.labels_[i] == -1:
            assert_equal(optics.labels_[i], -1)
        assert_equal(core_set[i], optics.core_distances_[i] <= eps)


def test_optics_dbscan_extraction_without_eps_uses_max_eps() raises:
    var X = _two_groups()
    var with_max = OPTICS(min_samples=2, cluster_method="dbscan", max_eps=5.0)
    with_max.fit(X)
    for i in range(8):
        assert_equal(with_max.labels_[i], 0 if i < 4 else 1)


def test_optics_predict() raises:
    var X = _two_groups()
    var optics = OPTICS(min_samples=2)
    optics.fit(X)

    var preds = optics.predict(X)
    for i in range(8):
        assert_equal(preds[i], optics.labels_[i])

    # Within a sample's core distance (1.0) joins its cluster; else noise.
    var Q = _column([1.5, 3.9, 8.0, 16.6, -2.0])
    var q = optics.predict(Q)
    assert_equal(q[0], 0)
    assert_equal(q[1], 0)
    assert_equal(q[2], -1)
    assert_equal(q[3], 1)
    assert_equal(q[4], -1)

    # With DBSCAN extraction the reach is eps around core samples.
    var db_style = OPTICS(min_samples=2, cluster_method="dbscan", eps=2.0)
    db_style.fit(X)
    var r = db_style.predict(_column([5.0, 6.0, 11.5]))
    assert_equal(r[0], 0)
    assert_equal(r[1], -1)
    assert_equal(r[2], 1)


def test_optics_float32() raises:
    var X = _two_groups().cast[DType.float32]()
    var optics = OPTICS[DType.float32](min_samples=2)
    var labels = optics.fit_predict(X)
    for i in range(8):
        assert_equal(labels[i], 0 if i < 4 else 1)


def test_optics_float32_core_distances_match_across_algorithms() raises:
    # Core distances are kept in float64 whether or not a KDTree is used.
    var X = _blobs_with_noise().cast[DType.float32]()
    var kd = OPTICS[DType.float32](min_samples=4, algorithm="kd_tree")
    var brute = OPTICS[DType.float32](min_samples=4, algorithm="brute")
    kd.fit(X)
    brute.fit(X)
    for i in range(X.rows):
        assert_equal(kd.core_distances_[i], brute.core_distances_[i])
        assert_equal(kd.ordering_[i], brute.ordering_[i])


def test_optics_copy_is_independent_of_refit() raises:
    var X = _two_groups()
    var optics = OPTICS(min_samples=2)
    optics.fit(X)
    var snapshot = optics.copy()
    var labels = optics.labels_.copy()
    var reach = optics.reachability_.copy()

    optics.fit(_blobs_with_noise())
    assert_equal(optics.n_features_in_, 2)
    assert_equal(len(optics.labels_), 132)
    assert_equal(snapshot.n_features_in_, 1)
    assert_equal(len(snapshot.ordering_), 8)
    var again = snapshot.predict(X)
    for i in range(8):
        assert_equal(snapshot.labels_[i], labels[i])
        assert_equal(snapshot.reachability_[i], reach[i])
        assert_equal(again[i], labels[i])


def test_optics_failed_refit_keeps_previous_model() raises:
    var X = _two_groups()
    var optics = OPTICS[DType.float32](min_samples=2)
    optics.fit(X)
    var labels = optics.labels_.copy()
    var ordering = optics.ordering_.copy()

    # Too few samples for min_samples, then a value that overflows float32.
    with assert_raises():
        optics.fit(_column([1.0]))
    with assert_raises(contains="compute_dtype"):
        optics.fit(_column([0.0, 1.0, 1.0e300]))

    assert_true(optics.is_fitted)
    assert_equal(optics.n_features_in_, 1)
    assert_equal(len(optics.labels_), 8)
    for i in range(8):
        assert_equal(optics.labels_[i], labels[i])
        assert_equal(optics.ordering_[i], ordering[i])
    _ = optics.predict(X)


def test_optics_integer_input_and_dataset_functions() raises:
    var expected: List[Int] = [0, 0, 0, 0, 1, 1, 1, 1]
    var from_ints = OPTICS(min_samples=2)
    var labels = from_ints.fit_predict(_two_groups().cast[DType.int64]())
    for i in range(8):
        assert_equal(labels[i], expected[i])

    var targets = List[Scalar[DType.float64]](length=8, fill=0.0)
    var ds = Dataset[DType.float64, DType.float64](_two_groups(), targets^)
    var optics = OPTICS(min_samples=2)
    fit_dataset[OPTICS[DType.float64], DType.float64, DType.float64](optics, ds)
    var preds = predict_dataset[
        OPTICS[DType.float64], DType.float64, DType.float64
    ](optics, ds)
    for i in range(8):
        assert_equal(optics.labels_[i], expected[i])
        assert_equal(preds[i], expected[i])


def test_optics_errors() raises:
    with assert_raises():
        _ = OPTICS(min_samples=1)
    with assert_raises():
        _ = OPTICS(max_eps=-1.0)
    with assert_raises():
        _ = OPTICS(xi=1.5)
    with assert_raises():
        _ = OPTICS(cluster_method="hdbscan")
    with assert_raises():
        _ = OPTICS(max_eps=1.0, eps=2.0)
    with assert_raises():
        _ = OPTICS(min_cluster_size=1)
    with assert_raises():
        _ = OPTICS(metric="cosine", algorithm="kd_tree")
    with assert_raises():
        _ = OPTICS(metric="hamming")
    with assert_raises():
        _ = OPTICS(metric="minkowski", p=nan[DType.float64]())
    with assert_raises():
        _ = OPTICS(metric="minkowski", p=inf[DType.float64]())
    with assert_raises():
        _ = OPTICS(cluster_method="dbscan", eps=nan[DType.float64]())

    # Values that overflow float32 are rejected rather than becoming inf.
    var huge = _column([0.0, 1.0, 1.0e300])
    var narrow = OPTICS[DType.float32](min_samples=2)
    with assert_raises(contains="compute_dtype"):
        narrow.fit(huge)

    var X = _two_groups()
    var too_big = OPTICS(min_samples=9)
    with assert_raises():
        too_big.fit(X)
    var big_clusters = OPTICS(min_samples=2, min_cluster_size=9)
    with assert_raises():
        big_clusters.fit(X)

    var optics = OPTICS(min_samples=2)
    with assert_raises(contains="NotFittedError"):
        _ = optics.predict(X)

    var X_nan = Matrix[DType.float64](3, 1)
    X_nan[1, 0] = nan[DType.float64]()
    with assert_raises():
        optics.fit(X_nan)

    optics.fit(X)
    with assert_raises(contains="DimensionMismatchError"):
        _ = optics.predict(Matrix[DType.float64](2, 3))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
