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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
