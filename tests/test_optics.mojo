from std.math import nan, inf, isinf, isnan, floor, abs
from std.testing import (
    TestSuite,
    assert_equal,
    assert_true,
    assert_false,
    assert_raises,
)
from strata.base.estimator import (
    Clusterer,
    fit as fit_dataset,
    predict as predict_dataset,
)
from strata.core.matrix import Matrix
from strata.core.dataset import Dataset
from strata.io import dumps, loads
from strata.cluster import (
    OPTICS,
    cluster_optics_dbscan,
    cluster_optics_xi,
    DBSCAN,
)

# Reference values below come from scikit-learn 1.9.1 `OPTICS` with
# metric='minkowski', p=2 (the exact-arithmetic equivalent of Strata's
# 'euclidean'). Most datasets use integer (or dyadic) coordinates so every
# squared distance is exact and distance ties are reproduced bit-for-bit; the
# decimal ones (blobs, sklearn's edge-case data) have no near-ties. Hand-built
# reachability plots go straight into cluster_optics_xi, with expected values
# from sklearn's cluster_optics_xi.

comptime INF = inf[DType.float64]()
comptime F64_TOL = 1e-12
# float32 distances carry ~1e-7 relative error and are then rounded to
# 6 decimals (numpy finfo(float32).precision); the worst measured gap to the
# float64 reference on these fixtures is 4.4e-7.
comptime F32_TOL = 2e-6
# Minkowski p=3 goes through std.math.pow (exp/log based, ~1e-10 relative
# accuracy, see AGENTS.md); e.g. 341^(1/3) comes out 1.5e-9 high. Ordering,
# predecessors and labels are still compared exactly.
comptime POW_TOL = 5e-9


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _mat(
    rows: Int, cols: Int, var data: List[Float64]
) -> Matrix[DType.float64]:
    return Matrix[DType.float64](rows, cols, data^)


def _assert_ints(actual: List[Int], expected: List[Int], what: String) raises:
    assert_equal(len(actual), len(expected), what + ": length")
    for i in range(len(expected)):
        assert_equal(actual[i], expected[i], what + "[" + String(i) + "]")


def _assert_floats(
    actual: List[Float64],
    expected: List[Float64],
    atol: Float64,
    what: String,
) raises:
    assert_equal(len(actual), len(expected), what + ": length")
    for i in range(len(expected)):
        var msg = (
            what
            + "["
            + String(i)
            + "]: got "
            + String(actual[i])
            + ", expected "
            + String(expected[i])
        )
        if isinf(expected[i]):
            assert_true(isinf(actual[i]) and actual[i] > 0.0, msg)
        else:
            assert_false(isinf(actual[i]) or isnan(actual[i]), msg)
            assert_true(abs(actual[i] - expected[i]) <= atol, msg)


def _assert_hier(actual: List[List[Int]], expected: List[List[Int]]) raises:
    assert_equal(len(actual), len(expected), "cluster_hierarchy_: length")
    for c in range(len(expected)):
        assert_equal(len(actual[c]), 2, "cluster_hierarchy_ entry size")
        assert_equal(
            actual[c][0], expected[c][0], "hierarchy[" + String(c) + "] start"
        )
        assert_equal(
            actual[c][1], expected[c][1], "hierarchy[" + String(c) + "] end"
        )


def _assert_graph[
    dt: DType
](
    opt: OPTICS[dt],
    ordering: List[Int],
    reach: List[Float64],
    core: List[Float64],
    pred: List[Int],
    atol: Float64,
) raises:
    _assert_ints(opt.ordering_, ordering, "ordering_")
    _assert_floats(opt.reachability_, reach, atol, "reachability_")
    _assert_floats(opt.core_distances_, core, atol, "core_distances_")
    _assert_ints(opt.predecessor_, pred, "predecessor_")


def _f(text: String) raises -> List[Float64]:
    """Parse whitespace-separated floats; "inf" is +infinity."""
    var out = List[Float64]()
    for tok in text.split():
        if tok == "inf":
            out.append(INF)
        else:
            out.append(atof(tok))
    return out^


def _i(text: String) raises -> List[Int]:
    """Parse whitespace-separated integers."""
    var out = List[Int]()
    for tok in text.split():
        out.append(atol(tok))
    return out^


def _h(text: String) raises -> List[List[Int]]:
    """Parse a cluster hierarchy written as flat `start end` pairs."""
    var flat = _i(text)
    var out = List[List[Int]]()
    for k in range(0, len(flat), 2):
        out.append([flat[k], flat[k + 1]])
    return out^


def _xmat(rows: Int, cols: Int, text: String) raises -> Matrix[DType.float64]:
    """Build a float64 matrix from row-major whitespace-separated values."""
    var data = _f(text)
    assert_equal(len(data), rows * cols, "fixture size")
    return Matrix[DType.float64](rows, cols, data^)


# ===----------------------------------------------------------------------=== #
# Datasets and their sklearn reference graphs
# ===----------------------------------------------------------------------=== #


def _nested() raises -> Matrix[DType.float64]:
    """24 points: a dense blob inside a looser blob (nested density levels),
    a separate compact cluster at x~40, and three far outliers."""
    return _xmat(
        24,
        2,
        (
            "-1 0 -2 1 1 0 0 0 0 -1 0 3 4 1 -3 7 -3 8 -8 12 0 -2 4 -4 4 -6 3 -5"
            " 36 -1 37 1 40 1 40 -1 40 2 40 -2 38 0 20 30 -30 25 60 -30"
        ),
    )


def _nested_ordering() raises -> List[Int]:
    return _i("0 1 3 2 4 10 5 6 13 11 12 7 8 9 22 21 14 15 20 16 17 18 19 23")


def _nested_reach() raises -> List[Float64]:
    return _f(
        "inf 1.414213562373095 1.0 1.414213562373095 1.0 2.82842712474619"
        " 3.16227766016838 5.0 5.0 6.403124237432849 1.0 1.414213562373095"
        " 1.414213562373095 4.242640687119285 32.0624390837628"
        " 2.23606797749979 2.23606797749979 2.0 2.0 2.0 2.23606797749979"
        " 31.827660925679098 25.553864678361276 34.40930106817051"
    )


def _nested_core() raises -> List[Float64]:
    return _f(
        "1.414213562373095 2.23606797749979 1.414213562373095 1.0 1.0 3.0"
        " 4.12310562561766 5.0 5.830951894845301 7.071067811865476 2.0 2.0"
        " 2.0 1.414213562373095 2.23606797749979 2.23606797749979 2.0 2.0"
        " 2.82842712474619 2.82842712474619 2.23606797749979"
        " 32.526911934581186 31.906112267087632 35.22782990761707"
    )


def _nested_pred() raises -> List[Int]:
    return _i("-1 0 3 0 3 1 2 5 7 8 4 13 13 10 6 14 20 16 16 17 14 8 9 19")


def _nested_xi_labels() raises -> List[Int]:
    return _i("0 0 0 0 0 0 0 -1 -1 -1 0 1 1 1 2 2 2 2 2 2 2 -1 -1 2")


def _nested_xi_hier() raises -> List[List[Int]]:
    # [16, 23] ends at the last ordering position: closed by the inf that is
    # appended to the reachability plot. [0, 23] spans everything, and
    # [0, 7] and [8, 10] sit inside [0, 14] (three hierarchy levels).
    return _h("0 7 8 10 0 14 16 23 0 23")


def _small() raises -> Matrix[DType.float64]:
    """11 points with coordinates < 10: a tight cluster, a looser cluster,
    and an outlier at (9, 0)."""
    return _xmat(11, 2, "0 0 1 0 0 1 1 1 2 1 7 7 8 7 7 9 9 8 4 9 9 0")


def _small_ordering() raises -> List[Int]:
    return _i("0 1 2 3 4 10 6 5 8 7 9")


def _small_reach() raises -> List[Float64]:
    return _f(
        "inf 1 1 1 1 1.414213562373095 7.071067811865476 2 1.414213562373095"
        " 3 7.071067811865476"
    )


def _small_core() raises -> List[Float64]:
    return _f(
        "1 1 1 1 1.414213562373095 2 1.414213562373095 2.23606797749979"
        " 2.23606797749979 3.605551275463989 7.071067811865476"
    )


def _small_pred() raises -> List[Int]:
    return _i("-1 0 0 1 3 6 10 5 6 7 4")


def _small_xi_labels() raises -> List[Int]:
    return _i("0 0 0 0 0 1 1 1 1 1 -1")


def _d1() raises -> Matrix[DType.float64]:
    """13 one-dimensional points with three groups of different spread."""
    return _xmat(13, 1, "0 1 2 3 10 11 12 30 31 32 34 37 60")


def _dup() raises -> Matrix[DType.float64]:
    """Exact duplicates: (0,0) x3, (1,0) x2, (5,5) x3, then (5,6), (20,20)."""
    return _xmat(10, 2, "0 0 0 0 0 0 1 0 1 0 5 5 5 5 5 5 5 6 20 20")


# ===----------------------------------------------------------------------=== #
# sklearn parity: graph, labels, hierarchy
# ===----------------------------------------------------------------------=== #


def test_optics_xi_graph_and_labels_match_sklearn() raises:
    var opt = OPTICS(min_samples=3)
    opt.fit(_nested())
    assert_true(opt.is_fitted)
    assert_equal(opt.n_features_in_, 2)
    _assert_graph(
        opt,
        _nested_ordering(),
        _nested_reach(),
        _nested_core(),
        _nested_pred(),
        F64_TOL,
    )
    _assert_ints(opt.labels_, _nested_xi_labels(), "labels_")
    _assert_hier(opt.cluster_hierarchy_, _nested_xi_hier())
    assert_equal(opt.n_clusters_, 3)
    # Distances are rounded to 15 decimals (numpy finfo(float64).precision),
    # so sqrt(2) is stored as 1.414213562373095, not 1.4142135623730951.
    assert_equal(opt.core_distances_[0], 1.414213562373095)
    assert_equal(opt.reachability_[1], 1.414213562373095)


def test_optics_dbscan_labels_match_sklearn() raises:
    var opt = OPTICS(min_samples=3, cluster_method="dbscan", eps=3.0)
    opt.fit(_nested())
    _assert_ints(
        opt.labels_,
        _i("0 0 0 0 0 0 -1 -1 -1 -1 0 1 1 1 2 2 2 2 2 2 2 -1 -1 -1"),
        "labels_",
    )
    assert_equal(len(opt.cluster_hierarchy_), 0)
    assert_equal(opt.n_clusters_, 3)


def test_optics_predecessor_correction_changes_clusters() raises:
    # Same graph as test_optics_xi_graph_and_labels_match_sklearn, where the
    # corrected run labels sample 7 as noise and closes cluster 1 at [8, 10].
    # Without correction the cluster keeps ordering position 11 (sample 7,
    # whose predecessor 5 lies outside the cluster).
    var without_pc = OPTICS(min_samples=3, predecessor_correction=False)
    without_pc.fit(_nested())
    _assert_ints(
        without_pc.labels_,
        _i("0 0 0 0 0 0 0 1 -1 -1 0 1 1 1 2 2 2 2 2 2 2 -1 -1 2"),
        "labels_ (pc=False)",
    )
    _assert_hier(without_pc.cluster_hierarchy_, _h("0 7 8 11 0 14 16 23 0 23"))
    assert_equal(_nested_xi_labels()[7], -1)


def test_optics_xi_extremes_match_sklearn() raises:
    # xi=0: every non-increasing step is steep down, every non-decreasing
    # step steep up; the middle cluster widens to [0, 15].
    var opt0 = OPTICS(min_samples=3, xi=0.0)
    opt0.fit(_nested())
    _assert_ints(opt0.labels_, _nested_xi_labels(), "labels_ (xi=0)")
    _assert_hier(opt0.cluster_hierarchy_, _h("0 7 8 10 0 15 16 23 0 23"))
    # xi=1: 1/(1-xi) = inf, so only inf-to-finite drops are steep downward
    # and no cluster survives. (Reference from sklearn with xi=np.float64(1.0);
    # a plain Python 1.0 makes sklearn raise ZeroDivisionError.)
    var opt1 = OPTICS(min_samples=3, xi=1.0)
    opt1.fit(_nested())
    for i in range(24):
        assert_equal(opt1.labels_[i], -1)
    assert_equal(len(opt1.cluster_hierarchy_), 0)
    assert_equal(opt1.n_clusters_, 0)


def test_optics_finite_max_eps_multiple_inf_jumps() raises:
    # max_eps=5 is attained exactly by several pairs (3-4-5 triangles), so the
    # neighbourhood test must be inclusive. Three components restart with inf.
    var ordering = _i(
        "0 1 3 2 4 10 5 6 13 11 12 7 8 9 14 15 20 16 17 18 19 21 22 23"
    )
    var reach = _f(
        "inf 1.414213562373095 1.0 1.414213562373095 1.0 2.82842712474619"
        " 3.16227766016838 5.0 5.0 inf 1.0 1.414213562373095"
        " 1.414213562373095 4.242640687119285 inf 2.23606797749979"
        " 2.23606797749979 2.0 2.0 2.0 2.23606797749979 inf inf inf"
    )
    var core = _f(
        "1.414213562373095 2.23606797749979 1.414213562373095 1.0 1.0 3.0"
        " 4.12310562561766 5.0 inf inf 2.0 2.0 2.0 1.414213562373095"
        " 2.23606797749979 2.23606797749979 2.0 2.0 2.82842712474619"
        " 2.82842712474619 2.23606797749979 inf inf inf"
    )
    var pred = _i(
        "-1 0 3 0 3 1 2 5 7 -1 4 13 13 10 -1 14 20 16 16 17 14 -1 -1 -1"
    )
    var algorithms: List[String] = ["auto", "kd_tree", "brute"]
    for a in range(len(algorithms)):
        var opt = OPTICS(min_samples=3, max_eps=5.0, algorithm=algorithms[a])
        opt.fit(_nested())
        _assert_graph(opt, ordering, reach, core, pred, F64_TOL)
        _assert_ints(
            opt.labels_,
            _i("0 0 0 0 0 0 0 -1 -1 -1 0 1 1 1 2 2 2 2 2 2 2 -1 -1 -1"),
            "labels_ (" + algorithms[a] + ")",
        )
        _assert_hier(opt.cluster_hierarchy_, _h("0 7 8 10 0 12 14 20"))
    # dbscan with eps unset (-1.0) cuts at max_eps.
    var unset = OPTICS(min_samples=3, max_eps=5.0, cluster_method="dbscan")
    unset.fit(_nested())
    _assert_ints(
        unset.labels_,
        _i("0 0 0 0 0 0 0 0 0 -1 0 0 0 0 1 1 1 1 1 1 1 -1 -1 -1"),
        "labels_ (dbscan, eps unset)",
    )


# ===----------------------------------------------------------------------=== #
# Public free functions
# ===----------------------------------------------------------------------=== #


def test_cluster_optics_dbscan_reextraction_without_refit() raises:
    var opt = OPTICS(min_samples=3, cluster_method="dbscan", eps=3.0)
    opt.fit(_nested())
    var at_fit_eps = cluster_optics_dbscan(
        opt.reachability_, opt.core_distances_, opt.ordering_, 3.0
    )
    _assert_ints(at_fit_eps, opt.labels_, "free function at fit eps")

    # eps=1.0 equals several reachability and core values exactly:
    # reach > eps is strict and core <= eps is inclusive.
    var eps_values: List[Float64] = [1.0, 1.5, 2.0, 2.5, 5.0, 40.0]
    var expected: List[String] = [
        "-1 -1 0 0 0 -1 -1 -1 -1 -1 0 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1",
        "0 0 0 0 0 -1 -1 -1 -1 -1 0 1 1 1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1",
        "0 0 0 0 0 -1 -1 -1 -1 -1 0 1 1 1 -1 -1 2 2 2 2 -1 -1 -1 -1",
        "0 0 0 0 0 -1 -1 -1 -1 -1 0 1 1 1 2 2 2 2 2 2 2 -1 -1 -1",
        "0 0 0 0 0 0 0 0 0 -1 0 0 0 0 1 1 1 1 1 1 1 -1 -1 -1",
        "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0",
    ]
    for k in range(len(eps_values)):
        var labels = cluster_optics_dbscan(
            opt.reachability_, opt.core_distances_, opt.ordering_, eps_values[k]
        )
        _assert_ints(labels, _i(expected[k]), "eps=" + String(eps_values[k]))
    # Re-extraction never mutates the fitted model.
    _assert_ints(opt.ordering_, _nested_ordering(), "ordering_ untouched")


def test_cluster_optics_xi_matches_fit() raises:
    var opt = OPTICS(min_samples=3)
    opt.fit(_nested())
    var res = cluster_optics_xi(
        opt.reachability_, opt.predecessor_, opt.ordering_, 3
    )
    _assert_ints(res[0], opt.labels_, "free xi labels == fit labels_")
    _assert_hier(res[1], opt.cluster_hierarchy_)
    # Re-extract with min_cluster_size=10 from the same graph (sklearn).
    var big = cluster_optics_xi(
        opt.reachability_,
        opt.predecessor_,
        opt.ordering_,
        3,
        min_cluster_size=10,
    )
    _assert_ints(
        big[0],
        _i("0 0 0 0 0 0 0 0 0 0 0 0 0 0 -1 -1 -1 -1 -1 -1 -1 -1 0 -1"),
        "min_cluster_size=10 labels",
    )
    _assert_hier(big[1], _h("0 14 0 23"))


def _check_xi_plot(
    what: String,
    reach: String,
    pred: String,
    ordering: String,
    min_samples: Int,
    xi: Float64,
    labels: String,
    hier: String,
    min_cluster_size: Int = -1,
) raises:
    var res = cluster_optics_xi(
        _f(reach),
        _i(pred),
        _i(ordering),
        min_samples,
        min_cluster_size=min_cluster_size,
        xi=xi,
    )
    _assert_ints(res[0], _i(labels), what + " labels")
    _assert_hier(res[1], _h(hier))


def test_cluster_optics_xi_steep_area_extension() raises:
    # Plots from sklearn's test_extend_downward: a steep down area may cross
    # at most min_samples consecutive non-steep, non-upward points. Two such
    # points (= min_samples) keep the area intact; three cut it at the start.
    _check_xi_plot(
        "run of min_samples",
        "10 8.9 8.8 8.7 7 10",
        "-1 0 1 2 3 4",
        "0 1 2 3 4 5",
        2,
        0.1,
        "0 0 0 0 0 0",
        "0 5",
    )
    _check_xi_plot(
        "run of min_samples + 1",
        "10 8.9 8.8 8.7 8.6 7 10",
        "-1 0 1 2 3 4 5",
        "0 1 2 3 4 5 6",
        2,
        0.1,
        "-1 -1 -1 -1 0 0 0",
        "4 6 0 6",
    )
    # sklearn's test_extend_upward plot [1, 2, 2.1, 2.2, 2.3, 4, 8, 8] behind
    # a steep drop: the 3-point non-steep run ends the upward area early, and
    # the cluster start moves right to the point level with its end.
    _check_xi_plot(
        "upward run of min_samples + 1",
        "inf 3 1 2 2.1 2.2 2.3 4 8 8",
        "-1 0 1 2 3 4 5 6 7 8",
        "0 1 2 3 4 5 6 7 8 9",
        2,
        0.1,
        "-1 0 0 -1 -1 -1 -1 -1 -1 -1",
        "1 2 0 9",
    )
    # Ratios exactly on the xi=0.5 bounds (16/8 = 2 = 1/(1-xi) down,
    # 4/8 = 0.5 = 1-xi up): both tests are inclusive.
    _check_xi_plot(
        "ratio exactly at the bound",
        "16 8 8 8 4 4 8 16",
        "-1 0 1 2 3 4 5 6",
        "0 1 2 3 4 5 6 7",
        2,
        0.5,
        "0 0 0 0 0 0 0 0",
        "0 7",
    )


def test_cluster_optics_xi_cluster_boundaries() raises:
    # Small integer plots (permuted orderings) where each boundary rule
    # matters: steep-down-area filtering against mib (inclusive, mib taken as
    # a running max), the mib skip test, start/end adjustment loops (strict
    # comparisons), and predecessor correction's height test.
    _check_xi_plot(
        "sda filter / mib / start adjustment",
        "inf 9 3 4 7 3 4 7 1 1 1 2",
        "-1 0 7 0 5 3 5 5 2 5 3 3",
        "0 3 5 1 7 2 8 11 9 10 6 4",
        2,
        0.5,
        "0 -1 1 0 -1 0 -1 -1 1 2 2 2",
        "0 2 5 6 7 9 4 10 0 11",
    )
    _check_xi_plot(
        "start adjustment stops on equal height",
        "inf 9 7 7 7 9 3",
        "-1 3 0 0 0 3 0",
        "0 2 6 4 3 5 1",
        2,
        0.5,
        "0 -1 0 -1 -1 -1 0",
        "0 2 0 6",
    )
    _check_xi_plot(
        "end adjustment stops on equal height",
        "6 9 6 5 inf 1 5 1 3 inf",
        "6 3 4 6 -1 7 4 6 4 -1",
        "4 8 6 7 3 0 2 1 5 9",
        2,
        0.25,
        "1 2 -1 1 0 2 1 1 0 -1",
        "0 1 2 5 0 6 7 8 0 8",
    )


def test_cluster_optics_xi_predecessor_correction_edges() raises:
    # xi=0 with a flat start: correction walks the end left past the start
    # of the upward area (the shrunk cluster [0, 2] must then be rejected)
    # and needs a strict height test to keep walking over equal heights.
    _check_xi_plot(
        "flat start, xi=0",
        "5 5 5 5 8",
        "-1 0 1 4 -1",
        "0 1 2 3 4",
        2,
        0.0,
        "-1 -1 -1 -1 -1",
        "",
        min_cluster_size=2,
    )
    # The predecessor array is free-form input: sample 4 names itself. The
    # search covers ordering[s:e] only, so the cluster end still shrinks.
    _check_xi_plot(
        "self predecessor",
        "inf 1 4 2 8",
        "-1 0 0 2 4",
        "0 1 2 3 4",
        2,
        0.5,
        "0 0 1 1 -1",
        "0 1 2 3 0 4",
    )


def test_optics_sklearn_regression_scenarios() raises:
    # Data and expected labels from sklearn's test_min_samples_edge_case.
    var X = _xmat(
        9, 2, "0 0 0 0.1 0 -0.1 10 10 10 9 10 11 100 100 100 96 100 106"
    )
    var wide = OPTICS(min_samples=3, max_eps=7.0, xi=0.04)
    wide.fit(X)
    _assert_ints(wide.labels_, _i("0 0 0 1 1 1 2 2 2"), "max_eps=7")
    var narrow = OPTICS(min_samples=3, max_eps=3.0, xi=0.04)
    narrow.fit(X)
    _assert_ints(narrow.labels_, _i("0 0 0 1 1 1 -1 -1 -1"), "max_eps=3")
    var none = OPTICS(min_samples=4, max_eps=3.0, xi=0.04)
    none.fit(X)
    _assert_ints(none.labels_, _i("-1 -1 -1 -1 -1 -1 -1 -1 -1"), "ms=4")

    # sklearn's test_optics_predecessor_correction_ordering: reordering the
    # samples permutes the labels and nothing else.
    var X1 = _xmat(8, 1, "1 2 3 1 8 8 7 100")
    var X2 = _xmat(8, 1, "1 2 3 8 8 7 100 1")
    var o1 = OPTICS(min_samples=3)
    o1.fit(X1)
    var o2 = OPTICS(min_samples=3)
    o2.fit(X2)
    _assert_ints(o1.labels_, _i("0 0 0 0 1 1 1 1"), "original order")
    _assert_ints(o2.labels_, _i("0 0 0 1 1 1 1 0"), "reordered")
    _assert_hier(o2.cluster_hierarchy_, _h("0 3 4 7 0 7"))


def test_optics_dbscan_matches_strata_dbscan_on_core_points() raises:
    # OPTICS-dbscan at eps reproduces DBSCAN(eps, min_samples) on core points
    # (border points may legitimately differ). No eps equals a distance here.
    var X = _nested()
    var n = X.rows
    var eps_values: List[Float64] = [1.5, 2.5, 4.5]
    for k in range(len(eps_values)):
        var e = eps_values[k]
        var opt = OPTICS(min_samples=3, cluster_method="dbscan", eps=e)
        opt.fit(X)
        var db = DBSCAN(eps=e, min_samples=3)
        db.fit(X)
        var is_core = List[Bool](capacity=n)
        for _ in range(n):
            is_core.append(False)
        for c in range(len(db.core_sample_indices_)):
            is_core[db.core_sample_indices_[c]] = True
        for i in range(n):
            assert_equal(opt.core_distances_[i] <= e, is_core[i])
        for i in range(n):
            if not is_core[i]:
                continue
            assert_true(opt.labels_[i] >= 0)
            for j in range(n):
                if is_core[j]:
                    assert_equal(
                        opt.labels_[i] == opt.labels_[j],
                        db.labels_[i] == db.labels_[j],
                        "core pair (" + String(i) + ", " + String(j) + ")",
                    )
        assert_equal(opt.n_clusters_, db.n_clusters_)


# ===----------------------------------------------------------------------=== #
# Algorithms and metrics
# ===----------------------------------------------------------------------=== #


def test_optics_brute_and_kdtree_identical() raises:
    # max_eps=2 splits the data into many components: the KDTree radius
    # query and the brute-force distance rows must give the same graph.
    var kd = OPTICS(min_samples=3, max_eps=2.0, algorithm="kd_tree")
    kd.fit(_nested())
    var brute = OPTICS(min_samples=3, max_eps=2.0, algorithm="brute")
    brute.fit(_nested())
    _assert_graph(
        kd,
        brute.ordering_,
        brute.reachability_,
        brute.core_distances_,
        brute.predecessor_,
        F64_TOL,
    )
    _assert_ints(kd.labels_, brute.labels_, "labels_ kd vs brute")
    _assert_hier(kd.cluster_hierarchy_, brute.cluster_hierarchy_)


def test_optics_manhattan_chebyshev_minkowski_match_sklearn() raises:
    var algorithms: List[String] = ["auto", "brute"]
    for a in range(len(algorithms)):
        var man = OPTICS(
            min_samples=3, metric="manhattan", algorithm=algorithms[a]
        )
        man.fit(_small())
        _assert_graph(
            man,
            _i("0 1 2 3 4 10 6 5 7 8 9"),
            _f("inf 1 1 1 1 2 8 2 2 3 8"),
            _f("1 1 1 1 2 2 2 3 3 5 8"),
            _i("-1 0 0 1 3 6 10 5 6 7 1"),
            F64_TOL,
        )
        _assert_ints(man.labels_, _small_xi_labels(), "manhattan labels_")
        _assert_hier(man.cluster_hierarchy_, _h("0 4 6 10 0 10"))

        var cheb = OPTICS(
            min_samples=3, metric="chebyshev", algorithm=algorithms[a]
        )
        cheb.fit(_small())
        _assert_graph(
            cheb,
            _i("0 1 2 3 4 5 6 8 7 9 10"),
            _f("inf 1 1 1 1 6 2 2 1 3 7"),
            _f("1 1 1 1 1 2 1 2 2 3 7"),
            _i("-1 0 0 0 1 3 5 5 6 5 4"),
            F64_TOL,
        )
        _assert_ints(cheb.labels_, _small_xi_labels(), "chebyshev labels_")
        _assert_hier(cheb.cluster_hierarchy_, _h("0 4 5 9 0 10"))

        var mink = OPTICS(
            min_samples=3, metric="minkowski", p=3.0, algorithm=algorithms[a]
        )
        mink.fit(_small())
        _assert_graph(
            mink,
            _i("0 1 2 3 4 5 6 8 7 9 10"),
            _f(
                "inf 1 1 1 1 6.986368027818105 2 2 1.259921049894873 3"
                " 7.006796120773448"
            ),
            _f(
                "1 1 1 1 1.259921049894873 2 1.259921049894873"
                " 2.080083823051904 2.080083823051904 3.27106631018859"
                " 7.006796120773448"
            ),
            _i("-1 0 0 1 3 4 5 5 6 7 4"),
            POW_TOL,
        )
        _assert_ints(mink.labels_, _small_xi_labels(), "minkowski labels_")
        _assert_hier(mink.cluster_hierarchy_, _h("0 4 5 9 0 10"))


def _cos_data() raises -> Matrix[DType.float64]:
    """10 directions forming a near-horizontal and a near-vertical group."""
    return _xmat(
        10,
        2,
        (
            "1.0 0.1 1.0 0.25 0.9 0.0 2.0 0.3 0.1 1.0 0.3 1.1 0.0 2.0 0.2 0.9"
            " 1.0 1.05 -1.0 0.4"
        ),
    )


def test_optics_cosine_matches_sklearn() raises:
    # 'auto' must route cosine to brute force (the KDTree cannot serve it).
    var algorithms: List[String] = ["auto", "brute"]
    for a in range(len(algorithms)):
        var opt = OPTICS(
            min_samples=3, metric="cosine", algorithm=algorithms[a]
        )
        opt.fit(_cos_data())
        _assert_graph(
            opt,
            _i("0 2 3 1 8 5 4 6 7 9"),
            _f(
                "inf 0.004612969674134 0.004962809790011 0.004962809790011"
                " 0.013842957683882 0.14349870964703 0.007072183193326"
                " 0.007072183193326 0.155306961080358 0.628609323645896"
            ),
            _f(
                "0.004962809790011 0.010538935865897 0.011063647131702"
                " 0.004612969674134 0.007072183193326 0.013842957683882"
                " 0.023812939816047 0.007072183193326 0.14349870964703"
                " 0.722839348697819"
            ),
            _i("-1 3 0 0 5 8 4 4 1 6"),
            F64_TOL,
        )
        _assert_ints(opt.labels_, _i("0 0 0 0 1 1 1 1 1 1"), "cosine labels_")
        _assert_hier(opt.cluster_hierarchy_, _h("0 3 4 9 0 9"))


def test_optics_cosine_self_distance_is_zero() raises:
    # Strata's cosine kernel leaves d(v, v) = 1.1e-16 for v = (16, 38) but
    # gives exactly 0 against w = 3v. With max_eps=0 a sample must still be
    # its own neighbour at distance 0, so both samples are core.
    var X = _xmat(2, 2, "16 38 48 114")
    var opt = OPTICS(min_samples=2, max_eps=0.0, metric="cosine")
    opt.fit(X)
    _assert_graph(opt, _i("0 1"), _f("inf 0"), _f("0 0"), _i("-1 0"), F64_TOL)
    _assert_ints(opt.labels_, _i("0 0"), "labels_")


# ===----------------------------------------------------------------------=== #
# Boundaries and degenerate inputs
# ===----------------------------------------------------------------------=== #


def test_optics_min_samples_equals_n_samples() raises:
    # Default min_cluster_size resolves to min_samples == n: one full cluster.
    var xi_opt = OPTICS(min_samples=11)
    xi_opt.fit(_small())
    _assert_graph(
        xi_opt,
        _i("0 1 2 3 4 5 6 7 8 9 10"),
        _f(
            "inf 12.041594578792296 11.313708498984761 11.313708498984761"
            " 10.63014581273465 9.899494936611665 9.899494936611665"
            " 9.899494936611665 9.899494936611665 9.899494936611665"
            " 9.899494936611665"
        ),
        _f(
            "12.041594578792296 11.313708498984761 11.40175425099138"
            " 10.63014581273465 9.899494936611665 9.899494936611665"
            " 10.63014581273465 11.40175425099138 12.041594578792296"
            " 10.295630140987 10.295630140987"
        ),
        _i("-1 0 1 1 3 4 4 4 4 4 4"),
        F64_TOL,
    )
    _assert_ints(xi_opt.labels_, _i("0 0 0 0 0 0 0 0 0 0 0"), "labels_ (xi)")
    _assert_hier(xi_opt.cluster_hierarchy_, _h("0 10"))
    # dbscan at 12: sample 0 has reach inf and core 12.04 > 12 -> noise,
    # while the cluster starts at sample 1.
    var db_opt = OPTICS(min_samples=11, cluster_method="dbscan", eps=12.0)
    db_opt.fit(_small())
    _assert_ints(
        db_opt.labels_, _i("-1 0 0 0 0 0 0 0 0 0 0"), "labels_ (dbscan)"
    )


def test_optics_single_feature() raises:
    var opt = OPTICS(min_samples=2)
    opt.fit(_d1())
    assert_equal(opt.n_features_in_, 1)
    _assert_graph(
        opt,
        _i("0 1 2 3 4 5 6 7 8 9 10 11 12"),
        _f("inf 1 1 1 7 1 1 18 1 1 2 3 23"),
        _f("1 1 1 1 1 1 1 1 1 1 2 3 23"),
        _i("-1 0 1 2 3 4 5 6 7 8 9 10 11"),
        F64_TOL,
    )
    _assert_ints(opt.labels_, _i("0 0 0 0 1 1 1 2 2 2 2 2 2"), "labels_")
    # [7, 12] ends at the final ordering position (steep up into the
    # appended inf); [0, 3] and [4, 6] nest inside [0, 6].
    _assert_hier(opt.cluster_hierarchy_, _h("0 3 4 6 0 6 7 12 0 12"))


def test_optics_duplicates_and_ties() raises:
    # Zero core distances, zero reachabilities and many exact ties: the next
    # point is the smallest sample index among equal reachabilities, and only
    # strict improvements update reachability / predecessor.
    var opt = OPTICS(min_samples=3)
    opt.fit(_dup())
    _assert_graph(
        opt,
        _i("0 1 2 3 4 5 6 7 8 9"),
        _f("inf 0 0 1 1 6.403124237432849 0 0 1 20.518284528683193"),
        _f("0 0 0 1 1 0 0 0 1 21.213203435596427"),
        _i("-1 0 0 0 0 3 5 5 5 8"),
        F64_TOL,
    )
    _assert_ints(opt.labels_, _i("0 0 0 0 0 1 1 1 1 1"), "labels_")
    _assert_hier(opt.cluster_hierarchy_, _h("0 4 5 9 0 9"))


def test_optics_constant_data() raises:
    var X = Matrix[DType.float64](5, 2, 0)
    for i in range(5):
        X[i, 0] = 2.5
        X[i, 1] = -1.0
    var ordering: List[Int] = [0, 1, 2, 3, 4]
    var reach: List[Float64] = [INF, 0.0, 0.0, 0.0, 0.0]
    var core: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0]
    var pred: List[Int] = [-1, 0, 0, 0, 0]
    # xi: inf/0 = inf (steep down), 0/0 = NaN (never steep), 0/inf = 0 at the
    # end (steep up) -> one cluster covering everything.
    var xi_opt = OPTICS(min_samples=3)
    xi_opt.fit(X)
    _assert_graph(xi_opt, ordering, reach, core, pred, F64_TOL)
    _assert_ints(xi_opt.labels_, [0, 0, 0, 0, 0], "labels_ (xi)")
    _assert_hier(xi_opt.cluster_hierarchy_, [[0, 4]])
    # dbscan with eps=0.0 (allowed boundary): core 0 <= 0 is near.
    var db_opt = OPTICS(min_samples=3, cluster_method="dbscan", eps=0.0)
    db_opt.fit(X)
    _assert_ints(db_opt.labels_, [0, 0, 0, 0, 0], "labels_ (dbscan eps=0)")


def test_optics_max_eps_zero() raises:
    # Only exact duplicates are neighbours at radius 0: duplicate groups of
    # size >= min_samples are core (distance 0); the rest is inf.
    var expected_labels = _i("0 0 0 -1 -1 1 1 1 -1 -1")
    var algorithms: List[String] = ["kd_tree", "brute"]
    for a in range(len(algorithms)):
        var xi_opt = OPTICS(min_samples=3, max_eps=0.0, algorithm=algorithms[a])
        xi_opt.fit(_dup())
        _assert_graph(
            xi_opt,
            _i("0 1 2 3 4 5 6 7 8 9"),
            _f("inf 0 0 inf inf inf 0 0 inf inf"),
            _f("0 0 0 inf inf 0 0 0 inf inf"),
            _i("-1 0 0 -1 -1 -1 5 5 -1 -1"),
            F64_TOL,
        )
        _assert_ints(xi_opt.labels_, expected_labels, "labels_ (xi)")
        _assert_hier(xi_opt.cluster_hierarchy_, _h("0 2 5 7"))
    var db_opt = OPTICS(min_samples=3, max_eps=0.0, cluster_method="dbscan")
    db_opt.fit(_dup())
    _assert_ints(db_opt.labels_, expected_labels, "labels_ (dbscan)")
    # min_cluster_size above the largest cluster (3 members) rejects all.
    var big = OPTICS(min_samples=3, max_eps=0.0, min_cluster_size=4)
    big.fit(_dup())
    _assert_ints(big.labels_, _i("-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"), "mcs=4")
    assert_equal(len(big.cluster_hierarchy_), 0)
    assert_equal(big.n_clusters_, 0)


def test_optics_large_offset_shift_invariance() raises:
    # An integer offset keeps coordinate differences exact; a Gram-matrix
    # (|x|^2 + |y|^2 - 2xy) formulation would lose every digit here.
    var X = _nested()
    var shifted = X.copy()
    for i in range(shifted.rows):
        for j in range(shifted.cols):
            shifted[i, j] = shifted[i, j] + 123456789.0
    var opt = OPTICS(min_samples=3)
    opt.fit(shifted)
    _assert_graph(
        opt,
        _nested_ordering(),
        _nested_reach(),
        _nested_core(),
        _nested_pred(),
        F64_TOL,
    )
    _assert_ints(opt.labels_, _nested_xi_labels(), "labels_ (shifted)")
    _assert_hier(opt.cluster_hierarchy_, _nested_xi_hier())


# ===----------------------------------------------------------------------=== #
# Dtypes
# ===----------------------------------------------------------------------=== #


def test_optics_float32_compute() raises:
    var X = _small().cast[DType.float32]()
    var opt = OPTICS[DType.float32](min_samples=3)
    opt.fit(X)
    _assert_graph(
        opt,
        _small_ordering(),
        _small_reach(),
        _small_core(),
        _small_pred(),
        F32_TOL,
    )
    _assert_ints(opt.labels_, _small_xi_labels(), "labels_ (float32)")
    _assert_hier(opt.cluster_hierarchy_, [[0, 4], [6, 10], [0, 10]])
    # float32 rounds to numpy finfo(float32).precision = 6 decimals:
    # float32(sqrt(2)) = 1.41421353... -> 1.414214 exactly.
    assert_equal(opt.core_distances_[4], 1.414214)
    for i in range(len(opt.reachability_)):
        var values: List[Float64] = [
            opt.reachability_[i],
            opt.core_distances_[i],
        ]
        for k in range(2):
            if isinf(values[k]):
                continue
            var scaled = values[k] * 1e6
            assert_true(
                abs(scaled - floor(scaled + 0.5)) < 1e-6,
                "not rounded to 6 decimals: " + String(values[k]),
            )
    # predict runs in float32 as well.
    var q = Matrix[DType.float32](2, 2, 0)
    q[1, 0] = 8.0
    q[1, 1] = 8.0
    var preds = opt.predict(q)
    _assert_ints(preds, [0, 1], "float32 predict")


def test_optics_rounding_is_half_to_even() raises:
    # 2^-16 * 1e15 = 15258789062.5 exactly: numpy around (rint) gives the
    # even 15258789062, i.e. 1.5258789062e-05 (half-up would end in ...063).
    var X = _xmat(
        6,
        1,
        (
            "0 1.52587890625e-05 3.0517578125e-05 1 1.0000152587890625"
            " 1.000030517578125"
        ),
    )
    var opt = OPTICS(min_samples=2)
    opt.fit(X)
    for i in range(6):
        assert_equal(opt.core_distances_[i], 1.5258789062e-05)
    assert_equal(opt.reachability_[1], 1.5258789062e-05)
    assert_equal(opt.reachability_[3], 0.999969482421875)
    _assert_ints(opt.labels_, _i("0 0 0 1 1 1"), "labels_")
    # float32 analogue at 6 decimals: 2^-7 * 1e6 = 7812.5 -> 7812.
    var opt32 = OPTICS[DType.float32](min_samples=2)
    opt32.fit(_xmat(6, 1, "0 0.0078125 0.015625 1 1.0078125 1.015625"))
    for i in range(6):
        assert_equal(opt32.core_distances_[i], 0.007812)
    assert_equal(opt32.reachability_[3], 0.984375)


def test_optics_float32_finite_max_eps_kdtree_matches_brute() raises:
    # max_eps is float32(sqrt(2)) exactly. The float64 distance between
    # (0,0) and (1,1) is a hair above it, the float32-cast distance equals
    # it, so both neighbour sources must agree that (1,1) is in range.
    var X = Matrix[DType.float32](3, 2, 0)
    X[1, 0] = 1.0
    X[1, 1] = 1.0
    X[2, 0] = 5.0
    X[2, 1] = 5.0
    var algorithms: List[String] = ["kd_tree", "brute"]
    for a in range(len(algorithms)):
        var opt = OPTICS[DType.float32](
            min_samples=2,
            max_eps=1.4142135381698608,
            algorithm=algorithms[a],
        )
        opt.fit(X)
        _assert_graph(
            opt,
            _i("0 1 2"),
            _f("inf 1.414214 inf"),
            _f("1.414214 1.414214 inf"),
            _i("-1 0 -1"),
            F32_TOL,
        )
        _assert_ints(opt.labels_, _i("0 0 -1"), algorithms[a] + " labels_")


def test_optics_integer_input() raises:
    var X_int = _nested().cast[DType.int64]()
    var opt = OPTICS(min_samples=3)
    opt.fit(X_int)
    _assert_graph(
        opt,
        _nested_ordering(),
        _nested_reach(),
        _nested_core(),
        _nested_pred(),
        F64_TOL,
    )
    _assert_ints(opt.labels_, _nested_xi_labels(), "labels_ (int64 input)")
    var q = Matrix[DType.int32](1, 2, 0)
    _assert_ints(opt.predict(q), [0], "int32 predict")


# ===----------------------------------------------------------------------=== #
# predict
# ===----------------------------------------------------------------------=== #


def test_optics_predict_dbscan_rules() raises:
    # Labels [0,0,0,0,0,1,1,-1,1,-1,-1]; candidates are core at e=1.5 with a
    # label: samples 0-4 (cluster 0) and 6 (cluster 1). Sample 8 is a border
    # point of cluster 1 and is NOT a candidate.
    var opt = OPTICS(min_samples=3, cluster_method="dbscan", eps=1.5)
    opt.fit(_small())
    _assert_ints(opt.labels_, [0, 0, 0, 0, 0, 1, 1, -1, 1, -1, -1], "labels_")
    var q = _mat(
        6,
        2,
        [
            8.0,
            7.0,  # equal to fitted core sample 6 -> its label
            8.0,
            8.0,  # distance 1 to sample 6
            9.0,
            9.0,  # 1 from border sample 8, 2.236 from core 6 -> noise
            2.0,
            2.5,  # exactly e = 1.5 from sample 4 -> inclusive
            2.0,
            2.6,  # 1.6 > e -> noise
            0.5,
            0.5,
        ],
    )
    _assert_ints(opt.predict(q), [1, 1, -1, 0, -1, 0], "dbscan predict")

    # Tie: query 4 is at distance 2 from sample 0 (x=6) and sample 5 (x=2);
    # the smallest fitted index wins.
    var T = _mat(6, 1, [6.0, 7.0, 8.0, 0.0, 1.0, 2.0])
    var tie = OPTICS(min_samples=2, cluster_method="dbscan", eps=2.0)
    tie.fit(T)
    _assert_ints(tie.labels_, [0, 0, 0, 1, 1, 1], "tie labels_")
    var tq = _mat(4, 1, [4.0, 5.0, -2.0, 10.5])
    _assert_ints(tie.predict(tq), [0, 0, 1, -1], "tie predict")

    # eps unset: the cut height is max_eps (1.5); candidates 0-4 and 6.
    var unset = OPTICS(min_samples=3, max_eps=1.5, cluster_method="dbscan")
    unset.fit(_small())
    _assert_ints(
        unset.labels_, _i("0 0 0 0 0 -1 1 -1 1 -1 -1"), "eps unset labels_"
    )
    var uq = _xmat(4, 2, "2 2.5 2 2.6 8 8 9 9")
    _assert_ints(unset.predict(uq), _i("0 -1 1 -1"), "eps unset predict")


def test_optics_predict_xi_rules() raises:
    # Thresholds: cluster 0 = max reach of samples 1-4 = 1.0 (sample 0 is
    # first in the ordering); cluster 1 = max reach of 5, 7, 8, 9 = 3.0
    # (sample 6 opens the cluster with reach 7.07 and is excluded).
    var opt = OPTICS(min_samples=3)
    opt.fit(_small())
    _assert_ints(opt.labels_, _small_xi_labels(), "labels_")
    var q = _mat(
        8,
        2,
        [
            0.0,
            0.0,  # fitted core sample 0: r = core = 1.0 <= 1.0
            0.5,
            0.5,  # r = max(1.0, 0.707) = 1.0
            8.0,
            8.0,  # best r = 1.414 via sample 6
            4.5,
            4.5,  # best r = 3.536 via sample 5 > 3.0 -> noise
            7.0,
            12.0,  # r = 3.0 via sample 7: equal to threshold -> accepted
            7.0,
            12.5,  # r = 3.5 -> noise
            4.0,
            9.0,  # fitted sample 9 (core 3.606 > thr): wins via sample 7
            9.0,
            0.0,  # the fitted outlier: nearest candidate too far -> noise
        ],
    )
    _assert_ints(opt.predict(q), [0, 0, 1, -1, 1, -1, 1, -1], "xi predict")
    # Fitted points map back to their own labels.
    _assert_ints(opt.predict(_small()), opt.labels_, "predict(X_fit)")

    # Tie on r: query 16 has r = 3 via sample 0 (x=14, core 3, cluster 0) and
    # via sample 1 (x=19, core 2, cluster 1); the smaller index wins.
    var T = _mat(8, 1, [14.0, 19.0, 21.0, 25.0, 0.0, 4.0, 8.0, 11.0])
    var tie = OPTICS(min_samples=2)
    tie.fit(T)
    _assert_ints(tie.labels_, [0, 1, 1, 1, 0, 0, 0, 0], "tie labels_")
    _assert_floats(
        tie.core_distances_,
        [3.0, 2.0, 2.0, 4.0, 4.0, 4.0, 3.0, 3.0],
        F64_TOL,
        "tie core",
    )
    var tq = _mat(1, 1, [16.0])
    _assert_ints(tie.predict(tq), [0], "xi tie predict")


def _blobs() raises -> Matrix[DType.float64]:
    """45 points from sklearn make_blobs(centers=3, random_state=15), rounded
    to one decimal."""
    return _xmat(
        45,
        2,
        (
            "-9.2 -1.4 -9.1 -1.5 -5.1 0.9 5.8 -5.0 -9.7 -3.0 -5.5 0.9 7.2 -6.9"
            " -9.7 -0.7 6.9 -7.4 -7.0 -4.1 -6.9 -2.5 -8.3 -4.5 -9.3 -3.5 7.7"
            " -6.0 -8.9 -3.3 -4.7 1.2 -2.9 -1.1 5.9 -7.5 -8.3 -3.8 -3.5 0.8"
            " -8.7 -4.3 5.5 -8.1 -3.3 1.3 -4.0 2.5 -5.3 1.8 -7.7 -3.4 -3.9 0.8"
            " 6.8 -4.8 -4.8 -0.7 7.1 -7.6 6.7 -6.9 -4.2 0.7 5.2 -7.9 6.8 -6.1"
            " 7.7 -6.4 -4.4 -0.5 -5.1 -0.6 -8.7 -2.1 7.3 -8.3 8.5 -5.1 -4.5"
            " -2.1 -9.2 -1.0 6.4 -5.8 -9.2 -2.4 -4.1 3.0"
        ),
    )


def test_optics_predict_exact_match_override() raises:
    var X = _blobs()
    var expected = _i(
        "0 0 1 2 0 1 2 0 2 0 0 0 0 2 0 1 1 2 0 1 0 2 1 1 1 0 1 2 1 2 2 1 2"
        " 2 2 1 1 0 2 2 0 0 2 0 1"
    )
    # xi: sample 40 is in cluster 0, but the plain reachability rule would
    # send it to cluster 1. Coinciding with a clustered training sample wins.
    var xi_opt = OPTICS(min_samples=8)
    xi_opt.fit(X)
    _assert_ints(xi_opt.labels_, expected, "xi labels_")
    _assert_ints(xi_opt.predict(X), expected, "xi predict(X_fit)")
    # dbscan at eps=2.45 (no distance within 0.008 of it): sample 40 is a
    # NON-core member of cluster 0 (core 2.96) whose nearest core sample is
    # in cluster 1; its own coordinates still map to cluster 0.
    var db_opt = OPTICS(min_samples=8, cluster_method="dbscan", eps=2.45)
    db_opt.fit(X)
    _assert_ints(db_opt.labels_, expected, "dbscan labels_")
    assert_true(db_opt.core_distances_[40] > 2.45)
    _assert_ints(db_opt.predict(_xmat(1, 2, "-4.5 -2.1")), [0], "sample 40")
    _assert_ints(db_opt.predict(X), expected, "dbscan predict(X_fit)")


def test_optics_predict_non_euclidean_metrics() raises:
    # Manhattan model on SMALL: thresholds 1.0 (cluster 0) and 3.0
    # (cluster 1). (5, 5) is 3.6 from (7, 7) in L2 (would be accepted with
    # core 3) but 4 in L1, so it is noise.
    var man = OPTICS(min_samples=3, metric="manhattan")
    man.fit(_small())
    var qm = _xmat(5, 2, "0.5 0.5 5 5 8 9 7 10.5 2 2")
    _assert_ints(man.predict(qm), _i("0 -1 1 1 -1"), "manhattan predict")
    # Cosine model: only directions matter; (0.1, 3) joins the vertical
    # cluster although it is far from every sample in L2.
    var cos = OPTICS(min_samples=3, metric="cosine")
    cos.fit(_cos_data())
    var qc = _xmat(6, 2, "3.0 0.2 0.1 3.0 1.0 0.8 -2.0 1.5 1.0 -1.0 0.2 1.2")
    _assert_ints(cos.predict(qc), _i("0 1 -1 1 -1 1"), "cosine predict")


def test_optics_predict_no_candidates() raises:
    # max_eps=0.5 leaves every core distance inf: all noise, no candidates,
    # even a query sitting exactly on a fitted point is noise.
    var q = _mat(2, 2, [0.0, 0.0, 7.0, 7.0])
    var xi_opt = OPTICS(min_samples=3, max_eps=0.5)
    xi_opt.fit(_small())
    assert_equal(xi_opt.n_clusters_, 0)
    _assert_ints(xi_opt.predict(q), [-1, -1], "xi, no candidates")
    var db_opt = OPTICS(min_samples=3, max_eps=0.5, cluster_method="dbscan")
    db_opt.fit(_small())
    _assert_ints(db_opt.predict(q), [-1, -1], "dbscan, no candidates")
    # Finite cores but no clustered sample (xi=1 yields no clusters).
    var none_opt = OPTICS(min_samples=3, xi=1.0)
    none_opt.fit(_nested())
    var q2 = _mat(1, 2, [0.0, 0.0])
    _assert_ints(none_opt.predict(q2), [-1], "xi=1, no candidates")


def test_optics_predict_edge_inputs() raises:
    var unfitted = OPTICS(min_samples=3)
    with assert_raises(contains="NotFittedError"):
        _ = unfitted.predict(_small())

    var opt = OPTICS(min_samples=3)
    opt.fit(_small())
    var empty = Matrix[DType.float64](0, 2, 0)
    assert_equal(len(opt.predict(empty)), 0)
    # Zero rows: a mismatched column count still raises; a bare (0, 0)
    # matrix carries no width and returns an empty list.
    with assert_raises(contains="DimensionMismatchError"):
        _ = opt.predict(Matrix[DType.float64](0, 3, 0))
    assert_equal(len(opt.predict(Matrix[DType.float64](0, 0, 0))), 0)

    var wrong_dim = Matrix[DType.float64](2, 3, 0)
    with assert_raises(contains="DimensionMismatchError"):
        _ = opt.predict(wrong_dim)

    var with_nan = Matrix[DType.float64](2, 2, 0)
    with_nan[1, 0] = nan[DType.float64]()
    with assert_raises(contains="NaN"):
        _ = opt.predict(with_nan)
    var with_inf = Matrix[DType.float64](1, 2, 0)
    with_inf[0, 1] = inf[DType.float64]()
    with assert_raises(contains="NaN or infinity"):
        _ = opt.predict(with_inf)


# ===----------------------------------------------------------------------=== #
# Integration: fit_predict, Dataset, trait, copies
# ===----------------------------------------------------------------------=== #


def test_optics_fit_predict_equals_labels() raises:
    var opt = OPTICS(min_samples=3)
    var labels = opt.fit_predict(_nested())
    _assert_ints(labels, opt.labels_, "fit_predict == labels_")
    _assert_ints(labels, _nested_xi_labels(), "fit_predict vs sklearn")
    # The returned list is a copy, not an alias of labels_.
    labels[0] = 42
    assert_equal(opt.labels_[0], 0)


def _generic_fit_predict[
    K: Clusterer
](mut model: K, X: Matrix[DType.float64]) raises -> List[Int]:
    return model.fit_predict(X)


def test_optics_dataset_interop_and_clusterer_trait() raises:
    var records = _small()
    var targets = List[Scalar[DType.float64]](capacity=11)
    for _ in range(11):
        targets.append(0.0)
    var ds = Dataset[DType.float64, DType.float64](records^, targets^)
    var opt = OPTICS(min_samples=3)
    fit_dataset[OPTICS[DType.float64], DType.float64, DType.float64](opt, ds)
    assert_true(opt.is_fitted)
    _assert_ints(opt.labels_, _small_xi_labels(), "labels_ via Dataset")
    var preds = predict_dataset[
        OPTICS[DType.float64], DType.float64, DType.float64
    ](opt, ds)
    _assert_ints(preds, _small_xi_labels(), "predict via Dataset")

    var generic = OPTICS(min_samples=3)
    var labels = _generic_fit_predict(generic, _small())
    _assert_ints(labels, _small_xi_labels(), "generic Clusterer fit_predict")


def _assert_nested_state(model: OPTICS[DType.float64]) raises:
    assert_true(model.is_fitted)
    assert_equal(model.n_features_in_, 2)
    assert_equal(model.n_clusters_, 3)
    assert_equal(model.min_samples, 3)
    assert_equal(model.xi, 0.05)
    _assert_graph(
        model,
        _nested_ordering(),
        _nested_reach(),
        _nested_core(),
        _nested_pred(),
        F64_TOL,
    )
    _assert_ints(model.labels_, _nested_xi_labels(), "labels_")
    _assert_hier(model.cluster_hierarchy_, _nested_xi_hier())


def test_optics_copy_isolation_across_refit() raises:
    var opt = OPTICS(min_samples=3)
    opt.fit(_nested())
    var q = _mat(3, 2, [0.0, 0.0, 39.0, 0.0, 20.0, 30.0])
    var before = opt.predict(q)

    var via_method = opt.copy()
    var via_ctor = OPTICS[DType.float64](copy=opt)

    # Refit the original with a different n and d.
    opt.fit(_d1())
    assert_equal(opt.n_features_in_, 1)
    assert_equal(len(opt.labels_), 13)

    _assert_nested_state(via_method)
    _assert_nested_state(via_ctor)
    # The copies kept their own fitted samples, so 2-D predict still works.
    _assert_ints(via_method.predict(q), before, "copy() predict")
    _assert_ints(via_ctor.predict(q), before, "copy ctor predict")

    # Copies are independent of each other too (nested lists included).
    via_method.labels_[0] = 99
    via_method.cluster_hierarchy_[0][0] = 99
    assert_equal(via_ctor.labels_[0], 0)
    assert_equal(via_ctor.cluster_hierarchy_[0][0], 0)

    var moved = via_ctor^
    _assert_nested_state(moved)


# ===----------------------------------------------------------------------=== #
# Validation and exception safety
# ===----------------------------------------------------------------------=== #


def test_optics_init_parameter_validation() raises:
    var defaults = OPTICS()
    assert_equal(defaults.min_samples, 5)
    assert_true(isinf(defaults.max_eps))
    assert_equal(defaults.metric, "euclidean")
    assert_equal(defaults.p, 2.0)
    assert_equal(defaults.cluster_method, "xi")
    assert_equal(defaults.eps, -1.0)
    assert_equal(defaults.xi, 0.05)
    assert_true(defaults.predecessor_correction)
    assert_equal(defaults.min_cluster_size, -1)
    assert_equal(defaults.algorithm, "auto")
    assert_false(defaults.is_fitted)

    # Accepted boundaries.
    _ = OPTICS(min_samples=2, max_eps=0.0, eps=0.0, xi=0.0, min_cluster_size=2)
    _ = OPTICS(xi=1.0, eps=INF)
    _ = OPTICS(max_eps=3.0, eps=3.0, cluster_method="dbscan")
    _ = OPTICS(algorithm="kd_tree", metric="chebyshev")
    _ = OPTICS(algorithm="brute", metric="cosine")

    with assert_raises(contains="Parameter 'min_samples'"):
        _ = OPTICS(min_samples=1)
    with assert_raises(contains="Parameter 'min_samples'"):
        _ = OPTICS(min_samples=0)
    with assert_raises(contains="Parameter 'max_eps'"):
        _ = OPTICS(max_eps=nan[DType.float64]())
    with assert_raises(contains="Parameter 'max_eps'"):
        _ = OPTICS(max_eps=-0.5)
    with assert_raises(contains="Parameter 'metric'"):
        _ = OPTICS(metric="hamming")
    with assert_raises(contains="Parameter 'p'"):
        _ = OPTICS(metric="minkowski", p=0.5)
    with assert_raises(contains="Parameter 'cluster_method'"):
        _ = OPTICS(cluster_method="kmeans")
    with assert_raises(contains="Parameter 'eps'"):
        _ = OPTICS(eps=-0.5)
    with assert_raises(contains="Parameter 'eps'"):
        _ = OPTICS(eps=-2.0)
    with assert_raises(contains="Parameter 'eps'"):
        _ = OPTICS(eps=nan[DType.float64]())
    with assert_raises(contains="Parameter 'eps'"):
        _ = OPTICS(max_eps=2.0, eps=3.0)
    with assert_raises(contains="Parameter 'xi'"):
        _ = OPTICS(xi=-0.01)
    with assert_raises(contains="Parameter 'xi'"):
        _ = OPTICS(xi=1.01)
    with assert_raises(contains="Parameter 'xi'"):
        _ = OPTICS(xi=nan[DType.float64]())
    with assert_raises(contains="Parameter 'min_cluster_size'"):
        _ = OPTICS(min_cluster_size=1)
    with assert_raises(contains="Parameter 'min_cluster_size'"):
        _ = OPTICS(min_cluster_size=0)
    with assert_raises(contains="Parameter 'min_cluster_size'"):
        _ = OPTICS(min_cluster_size=-2)
    with assert_raises(contains="Parameter 'algorithm'"):
        _ = OPTICS(algorithm="ball_tree")
    with assert_raises(contains="Parameter 'metric'"):
        _ = OPTICS(algorithm="kd_tree", metric="cosine")
    with assert_raises(contains="Parameter 'metric'"):
        _ = OPTICS(algorithm="kd_tree", metric="minkowski", p=3.0)


def test_optics_fit_errors() raises:
    # min_samples == n is fine (see above); n + 1 is not.
    var too_many = OPTICS(min_samples=12)
    with assert_raises(contains="Parameter 'min_samples'"):
        too_many.fit(_small())
    assert_false(too_many.is_fitted)

    # min_cluster_size > n only matters for xi extraction.
    var big_mcs = OPTICS(min_samples=3, min_cluster_size=12)
    with assert_raises(contains="Parameter 'min_cluster_size'"):
        big_mcs.fit(_small())
    var big_mcs_dbscan = OPTICS(
        min_samples=3, min_cluster_size=12, cluster_method="dbscan", eps=1.5
    )
    big_mcs_dbscan.fit(_small())
    assert_true(big_mcs_dbscan.is_fitted)

    var opt = OPTICS(min_samples=2)
    with assert_raises(contains="DimensionMismatchError"):
        opt.fit(Matrix[DType.float64](0, 2, 0))
    with assert_raises(contains="DimensionMismatchError"):
        opt.fit(Matrix[DType.float64](3, 0, 0))
    var X_nan = Matrix[DType.float64](3, 2, 0)
    X_nan[2, 1] = nan[DType.float64]()
    with assert_raises(contains="NaN"):
        opt.fit(X_nan)
    var X_inf = Matrix[DType.float64](3, 2, 0)
    X_inf[0, 0] = -inf[DType.float64]()
    with assert_raises(contains="NaN or infinity"):
        opt.fit(X_inf)
    assert_false(opt.is_fitted)


def test_optics_free_function_validation() raises:
    var reach: List[Float64] = [INF, 1.0, 1.0, 2.0]
    var core: List[Float64] = [1.0, 1.0, 1.0, 2.0]
    var pred: List[Int] = [-1, 0, 0, 1]
    var ordering: List[Int] = [0, 1, 2, 3]
    var short_f: List[Float64] = [INF, 1.0, 1.0]
    var short_i: List[Int] = [0, 1, 2]

    _ = cluster_optics_dbscan(reach, core, ordering, 0.0)
    with assert_raises(contains="DimensionMismatchError"):
        _ = cluster_optics_dbscan(short_f, core, ordering, 1.0)
    with assert_raises(contains="DimensionMismatchError"):
        _ = cluster_optics_dbscan(reach, short_f, ordering, 1.0)
    with assert_raises(contains="DimensionMismatchError"):
        _ = cluster_optics_dbscan(reach, core, short_i, 1.0)
    with assert_raises(contains="Parameter 'eps'"):
        _ = cluster_optics_dbscan(reach, core, ordering, -0.1)
    with assert_raises(contains="Parameter 'eps'"):
        _ = cluster_optics_dbscan(reach, core, ordering, nan[DType.float64]())
    var out_of_range = _i("0 1 2 4")
    var negative = _i("0 -1 2 3")
    with assert_raises(contains="Parameter 'ordering'"):
        _ = cluster_optics_dbscan(reach, core, out_of_range, 1.0)
    with assert_raises(contains="Parameter 'ordering'"):
        _ = cluster_optics_dbscan(reach, core, negative, 1.0)

    _ = cluster_optics_xi(reach, pred, ordering, 4, min_cluster_size=4, xi=1.0)
    with assert_raises(contains="DimensionMismatchError"):
        _ = cluster_optics_xi(short_f, pred, ordering, 2)
    with assert_raises(contains="DimensionMismatchError"):
        _ = cluster_optics_xi(reach, short_i, ordering, 2)
    with assert_raises(contains="DimensionMismatchError"):
        _ = cluster_optics_xi(reach, pred, short_i, 2)
    with assert_raises(contains="Parameter 'min_samples'"):
        _ = cluster_optics_xi(reach, pred, ordering, 1)
    with assert_raises(contains="Parameter 'min_samples'"):
        _ = cluster_optics_xi(reach, pred, ordering, 5)
    with assert_raises(contains="Parameter 'min_cluster_size'"):
        _ = cluster_optics_xi(reach, pred, ordering, 2, min_cluster_size=1)
    with assert_raises(contains="Parameter 'min_cluster_size'"):
        _ = cluster_optics_xi(reach, pred, ordering, 2, min_cluster_size=5)
    with assert_raises(contains="Parameter 'xi'"):
        _ = cluster_optics_xi(reach, pred, ordering, 2, xi=-0.1)
    with assert_raises(contains="Parameter 'xi'"):
        _ = cluster_optics_xi(reach, pred, ordering, 2, xi=1.5)
    with assert_raises(contains="Parameter 'xi'"):
        _ = cluster_optics_xi(reach, pred, ordering, 2, xi=nan[DType.float64]())
    with assert_raises(contains="Parameter 'ordering'"):
        _ = cluster_optics_xi(reach, pred, out_of_range, 2)
    with assert_raises(contains="Parameter 'ordering'"):
        _ = cluster_optics_xi(reach, pred, negative, 2)


def _assert_state_unchanged(
    model: OPTICS[DType.float64],
    labels: List[Int],
    hier: List[List[Int]],
    n_clusters: Int,
) raises:
    assert_true(model.is_fitted)
    assert_equal(model.n_features_in_, 2)
    assert_equal(model.n_clusters_, n_clusters)
    _assert_graph(
        model,
        _nested_ordering(),
        _nested_reach(),
        _nested_core(),
        _nested_pred(),
        F64_TOL,
    )
    _assert_ints(model.labels_, labels, "labels_ after failed fit")
    _assert_hier(model.cluster_hierarchy_, hier)


def test_optics_failed_refit_preserves_state() raises:
    # min_cluster_size=20 fits n=24 but not n=11. Each failing refit below
    # (size check, NaN input, min_samples > n, a hyperparameter field set to
    # an invalid value after construction) must leave the first fit intact.
    var opt = OPTICS(min_samples=3, min_cluster_size=20)
    opt.fit(_nested())
    var labels = opt.labels_.copy()
    var hier = opt.cluster_hierarchy_.copy()
    var n_clusters = opt.n_clusters_

    with assert_raises(contains="Parameter 'min_cluster_size'"):
        opt.fit(_small())
    _assert_state_unchanged(opt, labels, hier, n_clusters)

    var X_nan = Matrix[DType.float64](4, 5, 0)
    X_nan[3, 4] = nan[DType.float64]()
    with assert_raises(contains="NaN"):
        opt.fit(X_nan)
    _assert_state_unchanged(opt, labels, hier, n_clusters)

    with assert_raises(contains="Parameter 'min_samples'"):
        opt.fit(Matrix[DType.float64](2, 4, 0))
    _assert_state_unchanged(opt, labels, hier, n_clusters)

    # Fields are public, so fit re-validates them.
    opt.xi = 2.0
    with assert_raises(contains="Parameter 'xi'"):
        opt.fit(_nested())
    _assert_state_unchanged(opt, labels, hier, n_clusters)
    opt.xi = 0.05
    opt.min_samples = 1
    with assert_raises(contains="Parameter 'min_samples'"):
        opt.fit(_nested())
    _assert_state_unchanged(opt, labels, hier, n_clusters)

    # The preserved model still predicts in its original 2-D space.
    _ = opt.predict(_mat(1, 2, [0.0, 0.0]))


def test_optics_large_scale_distances_no_round_overflow() raises:
    # Regression test: finite distances near Float64 max (~1e295) previously
    # overflowed `_np_round` (`x * 1e15 -> inf`) and `max_eps * 1.01 -> inf`.
    var X_huge = _mat(
        6,
        1,
        [
            1.0e295,
            1.0e295 + 1.0e285,
            1.0e295 + 2.0e285,
            5.0e295,
            5.0e295 + 1.0e285,
            5.0e295 + 2.0e285,
        ],
    )
    var opt_huge = OPTICS(
        min_samples=2,
        metric="manhattan",
        cluster_method="dbscan",
        eps=2.0e285,
        max_eps=1.79e308,
    )
    opt_huge.fit(X_huge)
    for i in range(6):
        assert_false(isinf(opt_huge.core_distances_[i]))
    for i in range(1, 6):
        assert_false(isinf(opt_huge.reachability_[opt_huge.ordering_[i]]))
    assert_equal(opt_huge.n_clusters_, 2)
    _assert_ints(opt_huge.labels_, _i("0 0 0 1 1 1"), "huge scale dbscan")


def test_optics_minkowski_nan_inf_p_rejected() raises:
    with assert_raises(contains="Parameter 'p'"):
        _ = OPTICS(metric="minkowski", p=nan[DType.float64]())
    with assert_raises(contains="Parameter 'p'"):
        _ = OPTICS(metric="minkowski", p=inf[DType.float64]())
    with assert_raises(contains="Parameter 'p'"):
        _ = OPTICS(metric="minkowski", p=-inf[DType.float64]())


def test_optics_free_function_corrupt_inputs_rejected() raises:
    var reach: List[Float64] = [INF, 1.0, 1.0, 2.0]
    var core: List[Float64] = [1.0, 1.0, 1.0, 2.0]
    var pred: List[Int] = [-1, 0, 0, 1]
    var ordering: List[Int] = [0, 1, 2, 3]

    var dup_ordering: List[Int] = [0, 0, 2, 3]
    with assert_raises(contains="Parameter 'ordering'"):
        _ = cluster_optics_dbscan(reach, core, dup_ordering, 1.5)
    with assert_raises(contains="Parameter 'ordering'"):
        _ = cluster_optics_xi(reach, pred, dup_ordering, 2)

    var neg_reach: List[Float64] = [INF, -0.5, 1.0, 2.0]
    var nan_core: List[Float64] = [1.0, nan[DType.float64](), 1.0, 2.0]
    with assert_raises(contains="Parameter 'reachability'"):
        _ = cluster_optics_dbscan(neg_reach, core, ordering, 1.5)
    with assert_raises(contains="Parameter 'core_distances'"):
        _ = cluster_optics_dbscan(reach, nan_core, ordering, 1.5)
    with assert_raises(contains="Parameter 'reachability'"):
        _ = cluster_optics_xi(neg_reach, pred, ordering, 2)

    var bad_pred_low: List[Int] = [-2, 0, 0, 1]
    var bad_pred_high: List[Int] = [4, 0, 0, 1]
    with assert_raises(contains="Parameter 'predecessor'"):
        _ = cluster_optics_xi(reach, bad_pred_low, ordering, 2)
    with assert_raises(contains="Parameter 'predecessor'"):
        _ = cluster_optics_xi(reach, bad_pred_high, ordering, 2)


def test_optics_serialization_roundtrip_and_errors() raises:
    var opt_xi = OPTICS(min_samples=3)
    opt_xi.fit(_nested())
    var raw_xi = dumps(opt_xi)
    var restored_xi = loads[OPTICS[DType.float64]](raw_xi)
    assert_true(restored_xi.is_fitted)
    assert_equal(restored_xi.n_features_in_, opt_xi.n_features_in_)
    assert_equal(restored_xi.n_clusters_, opt_xi.n_clusters_)
    _assert_graph(
        restored_xi,
        opt_xi.ordering_,
        opt_xi.reachability_,
        opt_xi.core_distances_,
        opt_xi.predecessor_,
        0.0,
    )
    _assert_ints(restored_xi.labels_, opt_xi.labels_, "restored xi labels")
    _assert_hier(restored_xi.cluster_hierarchy_, opt_xi.cluster_hierarchy_)
    var queries = _mat(3, 2, [0.0, 0.0, 40.0, 0.0, 100.0, 100.0])
    _assert_ints(
        restored_xi.predict(queries),
        opt_xi.predict(queries),
        "restored xi predict",
    )

    var opt_db = OPTICS(min_samples=3, cluster_method="dbscan", eps=3.0)
    opt_db.fit(_nested())
    var restored_db = loads[OPTICS[DType.float64]](dumps(opt_db))
    assert_equal(restored_db.cluster_method, "dbscan")
    assert_equal(restored_db.eps, 3.0)
    _assert_ints(restored_db.labels_, opt_db.labels_, "restored db labels")
    _assert_ints(
        restored_db.predict(queries),
        opt_db.predict(queries),
        "restored db predict",
    )

    var opt_f32 = OPTICS[DType.float32](min_samples=2, algorithm="brute")
    opt_f32.fit(_small().cast[DType.float32]())
    var restored_f32 = loads[OPTICS[DType.float32]](dumps(opt_f32))
    assert_true(restored_f32.is_fitted)
    _assert_ints(restored_f32.labels_, opt_f32.labels_, "restored f32 labels")

    var opt_unfitted = OPTICS(
        min_samples=4, metric="manhattan", algorithm="brute"
    )
    var restored_unfitted = loads[OPTICS[DType.float64]](dumps(opt_unfitted))
    assert_false(restored_unfitted.is_fitted)
    assert_equal(restored_unfitted.min_samples, 4)
    assert_equal(restored_unfitted.metric, "manhattan")
    restored_unfitted.fit(_small())
    assert_true(restored_unfitted.is_fitted)

    with assert_raises():
        _ = loads[OPTICS[DType.float64]](List[UInt8]())
    var truncated = List[UInt8](capacity=len(raw_xi) // 2)
    for i in range(len(raw_xi) // 2):
        truncated.append(raw_xi[i])
    with assert_raises():
        _ = loads[OPTICS[DType.float64]](truncated)
    var bad_header = raw_xi.copy()
    bad_header[0] = UInt8(0)
    with assert_raises(contains="magic header mismatch"):
        _ = loads[OPTICS[DType.float64]](bad_header)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
