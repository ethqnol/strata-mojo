from std.math import log, log2, nan, inf
from std.testing import (
    TestSuite,
    assert_equal,
    assert_true,
    assert_false,
    assert_almost_equal,
    assert_raises,
)

from strata import (
    Matrix,
    OutlierDetector,
    RandomForestRegressor,
    dumps,
    loads,
)
from strata.core.dataset import Dataset
from strata.base.estimator import (
    fit as fit_dataset,
    predict as predict_dataset,
)
from strata.ensemble import IsolationForest
from strata.ensemble._isolation_tree import (
    average_path_length,
    depth_limit,
    percentile,
)

comptime F64 = DType.float64
comptime F32 = DType.float32
comptime IF = IsolationForest[F64]

comptime EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------------------
# Oracles
# ---------------------------------------------------------------------------


def _c(n: Int) -> Float64:
    """Closed-form average path length of an unsuccessful BST search, c(n)."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    var nf = Float64(n)
    return 2.0 * (log(nf - 1.0) + EULER_GAMMA) - 2.0 * (nf - 1.0) / nf


def _score_from_path(h: Float64, n: Int) -> Float64:
    """Score of a sample whose mean path length is `h` with max_samples_=n."""
    return -(Float64(2.0) ** (-h / _c(n)))


def _path_from_score(s: Float64, n: Int) -> Float64:
    """Inverts `_score_from_path`: mean path length behind a score."""
    return -log2(-s) * _c(n)


def _percentile_linear(vals: List[Float64], q: Float64) -> Float64:
    """numpy.percentile(vals, q) with the default linear interpolation."""
    var s = vals.copy()
    sort(s)
    var n = len(s)
    var pos = q / 100.0 * Float64(n - 1)
    var lo = Int(pos)
    var hi = lo + 1 if lo + 1 < n else n - 1
    var t = pos - Float64(lo)
    return s[lo] + (s[hi] - s[lo]) * t


def _assert_close(a: Float64, b: Float64, atol: Float64) raises:
    """`assert_almost_equal` with rtol=0, so `atol` is the whole tolerance."""
    assert_almost_equal(a, b, atol=atol, rtol=0.0)


def _assert_lists_equal(a: List[Int], b: List[Int]) raises:
    assert_equal(len(a), len(b))
    for i in range(len(a)):
        assert_equal(a[i], b[i])


def _assert_scores_equal(a: List[Float64], b: List[Float64]) raises:
    assert_equal(len(a), len(b))
    for i in range(len(a)):
        assert_equal(a[i], b[i])


def _sorted_copy(xs: List[Int]) -> List[Int]:
    var s = xs.copy()
    sort(s)
    return s^


def _has_duplicate(xs: List[Int]) -> Bool:
    var s = _sorted_copy(xs)
    for k in range(1, len(s)):
        if s[k] == s[k - 1]:
            return True
    return False


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


comptime OUTLIER_ROW = 17


def _blob_with_outlier() -> Matrix[F64]:
    """41 x 2: a jittered 5 x 8 grid in [0, 4]^2 plus one point at (50, 50).

    The outlier sits at row 17 so no test can rely on it being first or last.
    """
    var X = Matrix[F64](41, 2, 0.0)
    var k = 0
    for i in range(41):
        if i == OUTLIER_ROW:
            X[i, 0] = 50.0
            X[i, 1] = 50.0
            continue
        X[i, 0] = Float64(k % 8) * 0.5 + 0.01 * Float64((k * 7) % 5)
        X[i, 1] = Float64(k // 8) * 0.5 + 0.01 * Float64((k * 3) % 7)
        k += 1
    return X^


def _two_groups() -> Matrix[F64]:
    """6 x 2: column 0 takes two values (three rows each, interleaved),
    column 1 is constant."""
    var X = Matrix[F64](6, 2, 3.0)
    var col0: List[Float64] = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]
    for i in range(6):
        X[i, 0] = col0[i]
    return X^


def _grid(n: Int, d: Int) -> Matrix[F64]:
    var X = Matrix[F64](n, d, 0.0)
    for i in range(n):
        for j in range(d):
            X[i, j] = Float64((i * (j + 3) + j * j) % 17) + 0.1 * Float64(i)
    return X^


# ---------------------------------------------------------------------------
# Path length: hand-computable trees
# ---------------------------------------------------------------------------


def test_path_length_helpers_closed_form() raises:
    # c(n): piecewise definition plus reference values from Python's math.log
    # (c(3) = 2 (ln 2 + gamma) - 4/3, c(256) = 2 (ln 255 + gamma) - 255/128).
    assert_equal(average_path_length(0), 0.0)
    assert_equal(average_path_length(1), 0.0)
    assert_equal(average_path_length(2), 1.0)
    _assert_close(average_path_length(3), 1.207392357589623, atol=1e-12)
    _assert_close(average_path_length(256), 10.244770920119917, atol=1e-12)
    for n in range(3, 40):
        _assert_close(average_path_length(n), _c(n), atol=1e-12)
        # c(n) grows strictly with n.
        assert_true(average_path_length(n) > average_path_length(n - 1))

    # Depth limit ceil(log2(max(n, 2))), including exact powers of two.
    var ns: List[Int] = [1, 2, 3, 4, 5, 8, 9, 255, 256, 257]
    var depths: List[Int] = [1, 1, 2, 2, 3, 3, 4, 8, 8, 9]
    for k in range(len(ns)):
        assert_equal(depth_limit(ns[k]), depths[k])

    # Percentile vs numpy.percentile (default "linear") on unsorted values
    # with a tie; 13 and 62.5 hit fractions below and above 0.5.
    var v: List[Float64] = [3.0, 1.0, 4.0, 1.0, 5.0, -2.5]
    var qs: List[Float64] = [0.0, 13.0, 40.0, 62.5, 100.0]
    var expected: List[Float64] = [-2.5, -0.22499999999999987, 1.0, 3.125, 5.0]
    for k in range(len(qs)):
        _assert_close(percentile(v, qs[k]), expected[k], atol=1e-15)
    var single: List[Float64] = [7.25]
    assert_equal(percentile(single, 37.0), 7.25)


def test_path_length_two_points_depth_one_exact() raises:
    # auto max_samples = min(256, 2) = 2 -> depth limit ceil(log2 2) = 1. The
    # root splits the two points (column 1 is constant, so it must split on
    # column 0) into two 1-sample leaves: every path is 1 + c(1) = 1, and
    # score = -2^(-1 / c(2)) = -0.5 for any x, inside or outside the range.
    var X = Matrix[F64](2, 2, 3.0)
    X[0, 0] = 0.0
    X[1, 0] = 1.0
    var m = IF(n_estimators=10, random_state=3)
    m.fit(X)
    assert_equal(m.max_samples_, 2)

    var Q = Matrix[F64](5, 2, 0.0)
    Q[0, 0] = -1e6
    Q[1, 0] = 0.5
    Q[1, 1] = 100.0
    Q[2, 0] = 1e6
    Q[2, 1] = -1e6
    Q[3, 0] = 0.0
    Q[3, 1] = 3.0
    Q[4, 0] = 1.0
    Q[4, 1] = 3.0
    var s = m.score_samples(Q)
    assert_equal(len(s), 5)
    for i in range(5):
        _assert_close(s[i], -0.5, atol=1e-12)


def test_path_length_depth_limit_uses_max_samples() raises:
    # N=5 distinct 1D points but max_samples=2: the depth limit comes from
    # max_samples_ (= 1), not N. A drawn pair is either split into two
    # singletons (path 1) or, under bootstrap, a duplicated row that is a
    # constant 2-sample leaf (path c(2) = 1). Either way every score is -0.5.
    var X = Matrix[F64](5, 1, 0.0)
    var vals: List[Float64] = [3.0, -1.0, 8.0, 0.5, 2.0]
    for i in range(5):
        X[i, 0] = vals[i]
    var Q = Matrix[F64](3, 1, 0.0)
    Q[0, 0] = -50.0
    Q[1, 0] = 1.0
    Q[2, 0] = 1e9
    var boots: List[Bool] = [False, True]
    for b in range(2):
        var m = IF(n_estimators=12, max_samples=2, bootstrap=boots[b])
        m.fit(X)
        assert_equal(m.max_samples_, 2)
        for t in range(12):
            assert_equal(len(m.estimators_samples_[t]), 2)
        var s_train = m.score_samples(X)
        var s_q = m.score_samples(Q)
        for i in range(5):
            _assert_close(s_train[i], -0.5, atol=1e-12)
        for i in range(3):
            _assert_close(s_q[i], -0.5, atol=1e-12)


def test_path_length_constant_data_is_c_of_max_samples() raises:
    # No feature varies at the root, so every tree is a single leaf holding
    # max_samples_ rows: path = c(max_samples_) and score = -2^-1 = -0.5,
    # whatever the subsample size, bootstrap or feature subset.
    var X = Matrix[F64](10, 3, 0.0)
    for i in range(10):
        X[i, 0] = 2.5
        X[i, 1] = -1.0
        X[i, 2] = 7.0
    var Q = Matrix[F64](2, 3, 0.0)
    Q[0, 0] = 1e8
    Q[1, 1] = -3.0
    Q[1, 2] = 7.0

    var cfg_ms: List[Int] = [0, 4, 0]
    var cfg_boot: List[Bool] = [False, False, True]
    var cfg_mf: List[Float64] = [1.0, 0.34, 0.67]
    var cfg_n: List[Int] = [10, 4, 10]
    for c in range(3):
        var m = IF(
            n_estimators=6,
            max_samples=cfg_ms[c],
            max_features=cfg_mf[c],
            bootstrap=cfg_boot[c],
            random_state=c,
        )
        m.fit(X)
        assert_equal(m.max_samples_, cfg_n[c])
        var s = m.score_samples(X)
        for i in range(10):
            _assert_close(s[i], -0.5, atol=1e-12)
        var sq = m.score_samples(Q)
        for i in range(2):
            _assert_close(sq[i], -0.5, atol=1e-12)


def test_path_length_constant_child_leaf_adds_c_of_leaf_size() raises:
    # Column 0 has two values (three rows each), column 1 is constant. The
    # root can only split column 0 and any threshold in [0, 1) separates the
    # groups; both depth-1 children are constant 3-row leaves even though the
    # depth limit is ceil(log2 6) = 3. Every path is 1 + c(3), so every score
    # is -2^(-(1 + c(3)) / c(6)) for training rows and arbitrary queries.
    var X = _two_groups()
    var m = IF(n_estimators=20, random_state=5)
    m.fit(X)
    assert_equal(m.max_samples_, 6)
    var expected = _score_from_path(1.0 + _c(3), 6)

    var Q = Matrix[F64](3, 2, 0.0)
    Q[0, 0] = -1e6
    Q[1, 0] = 0.5
    Q[1, 1] = -9.0
    Q[2, 0] = 42.0
    var s = m.score_samples(X)
    var sq = m.score_samples(Q)
    for i in range(6):
        _assert_close(s[i], expected, atol=1e-12)
    for i in range(3):
        _assert_close(sq[i], expected, atol=1e-12)


def test_path_length_three_points_middle_always_depth_two() raises:
    # Three distinct 1D values {0, 1, 5}, max_samples = 3, depth limit 2. The
    # root split isolates either the min or the max at depth 1 and the other
    # pair splits at depth 2, so per tree the paths are {1, 2} for the
    # extremes (summing to 3) and always 2 for the middle point.
    var X = Matrix[F64](3, 1, 0.0)
    X[0, 0] = 5.0
    X[1, 0] = 0.0
    X[2, 0] = 1.0
    var middle = _score_from_path(2.0, 3)
    var counts: List[Int] = [1, 25]
    for k in range(2):
        var m = IF(n_estimators=counts[k], random_state=11)
        m.fit(X)
        var s = m.score_samples(X)
        _assert_close(s[2], middle, atol=1e-12)
        # Inverting the score through std.math.log2 costs ~3e-10 in the
        # recovered path length, hence 1e-9 on the path checks below.
        var h_max = _path_from_score(s[0], 3)
        var h_min = _path_from_score(s[1], 3)
        _assert_close(h_max + h_min, 3.0, atol=1e-9)
        assert_true(h_max >= 1.0 - 1e-9 and h_max <= 2.0 + 1e-9)
        assert_true(h_min >= 1.0 - 1e-9 and h_min <= 2.0 + 1e-9)
        if counts[k] == 1:
            # A single tree isolates exactly one extreme at depth 1.
            var low = min(h_max, h_min)
            var high = max(h_max, h_min)
            _assert_close(low, 1.0, atol=1e-9)
            _assert_close(high, 2.0, atol=1e-9)


def _assert_thresholds_inside_nodes(m: IF, X: Matrix[F64]) raises:
    """Routes each tree's drawn rows through it and checks every node.

    Each node's count must equal `n_node_samples`, and each internal node's
    threshold must lie in (node_min, node_max] of its split column over the
    rows that reach it, so both children are non-empty.
    """
    for t in range(len(m._trees)):
        var tree = m._trees[t].copy()
        var feats = m.estimators_features_[t].copy()
        var n_nodes = tree.n_nodes()
        var lo = List[Float64]()
        var hi = List[Float64]()
        var cnt = List[Int]()
        for _ in range(n_nodes):
            lo.append(inf[F64]())
            hi.append(-inf[F64]())
            cnt.append(0)
        var smp = m.estimators_samples_[t].copy()
        for q in range(len(smp)):
            var node = 0
            while True:
                cnt[node] += 1
                if tree.feature[node] < 0:
                    break
                var x = X[smp[q], feats[tree.feature[node]]]
                lo[node] = min(lo[node], x)
                hi[node] = max(hi[node], x)
                if x < tree.threshold[node]:
                    node = tree.left[node]
                else:
                    node = tree.right[node]
        for node in range(n_nodes):
            assert_equal(cnt[node], tree.n_node_samples[node])
            if tree.feature[node] >= 0:
                assert_true(lo[node] < tree.threshold[node])
                assert_true(tree.threshold[node] <= hi[node])


def test_split_threshold_is_uniform_over_node_range() raises:
    # Points {0, 1, 5}, max_samples = 3: the root threshold t is uniform over
    # the node range, so t in (0, 1] isolates 0 at depth 1 (probability 1/5)
    # and t in (1, 5] isolates 5 at depth 1 (probability 4/5). A fixed rule
    # (midpoint, min + eps, ...) gives 0 or 1, not 4/5. Over 4 seeds x 250
    # trees the frequency has sigma sqrt(0.16 / 1000) ~ 0.0126, so +-0.065
    # is about 5 sigma.
    var X = Matrix[F64](3, 1, 0.0)
    X[0, 0] = 0.0
    X[1, 0] = 1.0
    X[2, 0] = 5.0
    var n_iso_0 = 0
    var n_iso_5 = 0
    var total = 0
    for seed in range(4):
        var m = IF(n_estimators=250, max_samples=3, random_state=seed + 100)
        m.fit(X)
        assert_equal(m.max_samples_, 3)
        for t in range(250):
            var feats = m.estimators_features_[t].copy()
            # A singleton leaf adds c(1) = 0, so the path is the exact depth.
            var h0 = m._trees[t].path_length(X, 0, feats)
            var h5 = m._trees[t].path_length(X, 2, feats)
            if h0 == 1.0:
                n_iso_0 += 1
            if h5 == 1.0:
                n_iso_5 += 1
            # Exactly one extreme is isolated at depth 1; the other is at 2.
            assert_equal(h0 + h5, 3.0)
            total += 1
        _assert_thresholds_inside_nodes(m, X)
    assert_equal(n_iso_0 + n_iso_5, total)
    _assert_close(Float64(n_iso_5) / Float64(total), 0.8, atol=0.065)
    _assert_close(Float64(n_iso_0) / Float64(total), 0.2, atol=0.065)

    # The same node-range invariant on richer forests (bootstrap duplicates,
    # feature subsets, ties, a far outlier).
    var Xg = _grid(40, 3)
    var mg = IF(
        n_estimators=30, max_features=0.67, bootstrap=True, random_state=5
    )
    mg.fit(Xg)
    _assert_thresholds_inside_nodes(mg, Xg)
    var Xb = _blob_with_outlier()
    var mb = IF(n_estimators=30, max_samples=20, random_state=6)
    mb.fit(Xb)
    _assert_thresholds_inside_nodes(mb, Xb)


def test_path_length_out_of_range_follows_extreme_training_point() raises:
    # Thresholds lie in [node_min, node_max) and left is x < threshold, so a
    # 1D query below every training value follows the min point to its leaf at
    # every node, and one above every value follows the max point.
    var X = Matrix[F64](20, 1, 0.0)
    var i_min = 0
    var i_max = 0
    for i in range(20):
        X[i, 0] = Float64((i * 7) % 20) * 0.37 - 2.0
        if X[i, 0] < X[i_min, 0]:
            i_min = i
        if X[i, 0] > X[i_max, 0]:
            i_max = i
    var m = IF(n_estimators=40, random_state=2)
    m.fit(X)
    var Q = Matrix[F64](2, 1, 0.0)
    Q[0, 0] = -1e9
    Q[1, 0] = 1e9
    var s = m.score_samples(X)
    var sq = m.score_samples(Q)
    assert_equal(sq[0], s[i_min])
    assert_equal(sq[1], s[i_max])


# ---------------------------------------------------------------------------
# Scores: ranking and invariants
# ---------------------------------------------------------------------------


def test_scores_rank_obvious_outlier_lowest() raises:
    var X = _blob_with_outlier()
    var m = IF(random_state=0)
    m.fit(X)
    assert_true(m.is_fitted)
    assert_equal(m.n_features_in_, 2)
    assert_equal(m.max_samples_, 41)
    assert_equal(len(m.estimators_samples_), 100)
    assert_equal(len(m.estimators_features_), 100)

    var s = m.score_samples(X)
    assert_equal(len(s), 41)
    var inlier_mean = 0.0
    for i in range(41):
        # -2^(-h/c) with 0 < h < inf lies strictly inside (-1, 0).
        assert_true(s[i] > -1.0 and s[i] < 0.0)
        if i != OUTLIER_ROW:
            assert_true(s[i] > s[OUTLIER_ROW])
            inlier_mean += s[i]
    inlier_mean /= 40.0
    assert_true(inlier_mean > s[OUTLIER_ROW])

    # Unseen points: far away scores below a point in the blob's centre.
    var Q = Matrix[F64](2, 2, 0.0)
    Q[0, 0] = 2.0
    Q[0, 1] = 1.0
    Q[1, 0] = -40.0
    Q[1, 1] = 30.0
    var sq = m.score_samples(Q)
    assert_true(sq[1] < sq[0])
    assert_true(sq[0] > -1.0 and sq[0] < 0.0)
    assert_true(sq[1] > -1.0 and sq[1] < 0.0)

    var pred = m.predict(X)
    assert_equal(pred[OUTLIER_ROW], -1)
    _assert_lists_equal(m.predict(Q), [1 if sq[0] >= -0.5 else -1, -1])


def test_scores_auto_offset_and_decision_function() raises:
    # contamination "auto": offset_ = -0.5, decision = score + 0.5 exactly,
    # predict = -1 iff decision < 0.
    var X = _blob_with_outlier()
    var m = IF(n_estimators=30, random_state=8)
    m.fit(X)
    assert_equal(m.offset_, -0.5)
    var s = m.score_samples(X)
    var d = m.decision_function(X)
    var p = m.predict(X)
    assert_equal(len(d), 41)
    assert_equal(len(p), 41)
    for i in range(41):
        assert_equal(d[i], s[i] + 0.5)
        assert_equal(p[i], -1 if d[i] < 0.0 else 1)


def test_scores_shift_and_scale_invariant() raises:
    # Uniform thresholds in [min, max) commute with x -> a x + b (a > 0), so
    # identical draws give identical trees and scores even at a 1e6 offset.
    var X = _blob_with_outlier()
    var Xt = Matrix[F64](41, 2, 0.0)
    for i in range(41):
        for j in range(2):
            Xt[i, j] = 1000.0 * X[i, j] + 1e6
    var a = IF(n_estimators=25, max_samples=16, random_state=4)
    var b = IF(n_estimators=25, max_samples=16, random_state=4)
    a.fit(X)
    b.fit(Xt)
    var sa = a.score_samples(X)
    var sb = b.score_samples(Xt)
    for i in range(41):
        _assert_close(sa[i], sb[i], atol=1e-12)


def test_scores_tree_sees_only_its_feature_subset() raises:
    # One tree on 2 of 5 features: changing the other 3 columns of a query
    # cannot change its score.
    var X = _grid(30, 5)
    var m = IF(n_estimators=1, max_features=0.4, random_state=6)
    m.fit(X)
    var feats = m.estimators_features_[0].copy()
    assert_equal(len(feats), 2)

    var Q = _grid(30, 5)
    var Q2 = Q.copy()
    for i in range(30):
        for j in range(5):
            var used = j == feats[0] or j == feats[1]
            if not used:
                Q2[i, j] = -1e5 * Float64(j + 1) + Float64(i)
    _assert_scores_equal(m.score_samples(Q), m.score_samples(Q2))


# ---------------------------------------------------------------------------
# Contamination: percentile offset
# ---------------------------------------------------------------------------


def test_contamination_offset_is_linear_percentile_of_train_scores() raises:
    # c = 0.13 puts the percentile at fractional rank 0.13 * 40 = 5.2 (true
    # interpolation); c = 0.5 is the upper bound and lands on the median.
    var X = _blob_with_outlier()
    var cs: List[Float64] = [0.13, 0.5]
    for k in range(2):
        var m = IF(n_estimators=50, contamination=cs[k], random_state=13)
        m.fit(X)
        var s = m.score_samples(X)
        var expected = _percentile_linear(s, 100.0 * cs[k])
        _assert_close(m.offset_, expected, atol=1e-12)

        var d = m.decision_function(X)
        var p = m.predict(X)
        var n_below = 0
        var n_out = 0
        for i in range(41):
            assert_equal(d[i], s[i] - m.offset_)
            assert_equal(p[i], -1 if d[i] < 0.0 else 1)
            if s[i] < m.offset_:
                n_below += 1
            if p[i] == -1:
                n_out += 1
        assert_equal(n_out, n_below)
        # The percentile sits at or above sorted rank floor(c * 40), so at
        # most floor(c * 40) + 1 rows lie strictly below it.
        var rank_lo = Int(cs[k] * 40.0)
        assert_true(n_out >= 1 and n_out <= rank_lo + 1)
        assert_equal(p[OUTLIER_ROW], -1)


def test_contamination_ties_at_offset_are_inliers() raises:
    # Constant data: every score equals the offset, so decision is 0 for all
    # rows and nothing is flagged even with contamination = 0.25.
    var X = Matrix[F64](8, 2, 4.0)
    var m = IF(n_estimators=7, contamination=0.25)
    m.fit(X)
    _assert_close(m.offset_, -0.5, atol=1e-12)
    var s = m.score_samples(X)
    var d = m.decision_function(X)
    var p = m.predict(X)
    for i in range(8):
        assert_equal(s[i], m.offset_)
        assert_equal(d[i], 0.0)
        assert_equal(p[i], 1)


# ---------------------------------------------------------------------------
# Hyperparameter resolution and draw bookkeeping
# ---------------------------------------------------------------------------


def test_params_max_samples_resolution() raises:
    var X300 = _grid(300, 2)
    var X50 = _grid(50, 2)

    # auto -> min(256, N)
    var auto300 = IF(n_estimators=2)
    auto300.fit(X300)
    assert_equal(auto300.max_samples_, 256)
    var auto50 = IF(n_estimators=2)
    auto50.fit(X50)
    assert_equal(auto50.max_samples_, 50)

    # count > N clamps to N; count <= N is taken as is.
    var big = IF(n_estimators=2, max_samples=1000)
    big.fit(X50)
    assert_equal(big.max_samples_, 50)
    var seven = IF(n_estimators=2, max_samples=7)
    seven.fit(X50)
    assert_equal(seven.max_samples_, 7)

    # ratio -> int(ratio * N): 0.39 * 50 = 19.5 truncates to 19; 1.0 -> N.
    var r39 = IF(n_estimators=2, max_samples_ratio=0.39)
    r39.fit(X50)
    assert_equal(r39.max_samples_, 19)
    var r1 = IF(n_estimators=2, max_samples_ratio=1.0)
    r1.fit(X50)
    assert_equal(r1.max_samples_, 50)

    var ms = [auto300^, auto50^, big^, seven^, r39^, r1^]
    var ns: List[Int] = [300, 50, 50, 50, 50, 50]
    for k in range(len(ms)):
        assert_equal(len(ms[k].estimators_samples_), 2)
        for t in range(2):
            var smp = ms[k].estimators_samples_[t].copy()
            assert_equal(len(smp), ms[k].max_samples_)
            assert_false(_has_duplicate(smp))
            for q in range(len(smp)):
                assert_true(smp[q] >= 0 and smp[q] < ns[k])


def test_params_max_features_subsets() raises:
    # D=5: ratio r gives max(1, int(5 r)) distinct features stored ascending.
    var X = _grid(12, 5)
    var ratios: List[Float64] = [1.0, 0.99, 0.5, 0.1]
    var sizes: List[Int] = [5, 4, 2, 1]
    for k in range(4):
        var m = IF(n_estimators=15, max_features=ratios[k], random_state=k)
        m.fit(X)
        assert_equal(len(m.estimators_features_), 15)
        for t in range(15):
            var f = m.estimators_features_[t].copy()
            assert_equal(len(f), sizes[k])
            for q in range(len(f)):
                assert_true(f[q] >= 0 and f[q] < 5)
                if q > 0:
                    assert_true(f[q] > f[q - 1])
            if sizes[k] == 5:
                _assert_lists_equal(f, [0, 1, 2, 3, 4])


def test_params_bootstrap_controls_duplicate_rows() raises:
    # max_samples = N = 20. Without replacement each tree holds a permutation
    # of all rows; with replacement P(no duplicate in a tree) = 20!/20^20
    # ~ 2e-8, so 10 duplicate-free trees mean no replacement happened.
    var X = _grid(20, 2)
    var all_rows = List[Int]()
    for i in range(20):
        all_rows.append(i)

    var plain = IF(n_estimators=10, max_samples=20, bootstrap=False)
    plain.fit(X)
    for t in range(10):
        _assert_lists_equal(
            _sorted_copy(plain.estimators_samples_[t]), all_rows
        )

    var boot = IF(n_estimators=10, max_samples=20, bootstrap=True)
    boot.fit(X)
    var any_dup = False
    for t in range(10):
        var smp = boot.estimators_samples_[t].copy()
        assert_equal(len(smp), 20)
        for q in range(20):
            assert_true(smp[q] >= 0 and smp[q] < 20)
        if _has_duplicate(smp):
            any_dup = True
    assert_true(any_dup)


def test_params_random_state_determinism_and_refit() raises:
    var X = _grid(40, 3)
    var cfg = IF(
        n_estimators=8,
        max_samples=15,
        max_features=0.67,
        contamination=0.1,
        random_state=42,
    )
    var a = cfg.copy()
    var b = cfg.copy()
    a.fit(X)
    b.fit(X)
    for t in range(8):
        _assert_lists_equal(a.estimators_samples_[t], b.estimators_samples_[t])
        _assert_lists_equal(
            a.estimators_features_[t], b.estimators_features_[t]
        )
    var sa = a.score_samples(X)
    _assert_scores_equal(sa, b.score_samples(X))
    assert_equal(a.offset_, b.offset_)

    # Refitting the same object reseeds: identical draws and scores again.
    a.fit(X)
    for t in range(8):
        _assert_lists_equal(a.estimators_samples_[t], b.estimators_samples_[t])
    _assert_scores_equal(a.score_samples(X), sa)

    # A different seed draws different subsamples (15 of 40, 8 trees).
    var c = IF(
        n_estimators=8,
        max_samples=15,
        max_features=0.67,
        contamination=0.1,
        random_state=43,
    )
    c.fit(X)
    var differs = False
    for t in range(8):
        var x1 = _sorted_copy(a.estimators_samples_[t])
        var x2 = _sorted_copy(c.estimators_samples_[t])
        for q in range(15):
            if x1[q] != x2[q]:
                differs = True
    assert_true(differs)


# ---------------------------------------------------------------------------
# Dtypes and trait conformance
# ---------------------------------------------------------------------------


def test_dtypes_float32_and_integer_inputs_match_float64() raises:
    # Integer and float32 inputs are cast to the float64 compute dtype, so a
    # model fit on them matches one fit on the exactly-cast float64 matrix.
    var Xi = Matrix[DType.int32](24, 2, 0)
    var Xf = Matrix[F32](24, 2, 0.0)
    for i in range(24):
        Xi[i, 0] = Int32((i * 5) % 11 - 4)
        Xi[i, 1] = Int32((i * i) % 7)
        Xf[i, 0] = Float32(i) * 0.25 - 3.0
        Xf[i, 1] = Float32((i * 3) % 8) * 0.5
    Xi[9, 0] = 90
    Xf[9, 1] = 40.0

    var m_i = IF(n_estimators=20, contamination=0.1, random_state=1)
    var m_i64 = IF(n_estimators=20, contamination=0.1, random_state=1)
    m_i.fit(Xi)
    m_i64.fit(Xi.cast[F64]())
    _assert_scores_equal(
        m_i.score_samples(Xi), m_i64.score_samples(Xi.cast[F64]())
    )
    assert_equal(m_i.offset_, m_i64.offset_)
    _assert_lists_equal(m_i.predict(Xi), m_i64.predict(Xi.cast[F64]()))
    assert_equal(m_i.predict(Xi)[9], -1)

    var m_f = IF(n_estimators=20, contamination=0.1, random_state=1)
    var m_f64 = IF(n_estimators=20, contamination=0.1, random_state=1)
    m_f.fit(Xf)
    m_f64.fit(Xf.cast[F64]())
    _assert_scores_equal(
        m_f.score_samples(Xf), m_f64.score_samples(Xf.cast[F64]())
    )
    _assert_scores_equal(
        m_f.decision_function(Xf), m_f64.decision_function(Xf.cast[F64]())
    )
    assert_equal(m_f.predict(Xf)[9], -1)


def test_dtypes_float32_compute_matches_closed_form() raises:
    # float32 compute precision on the two-group tree: same 1 + c(3) paths;
    # c(n) and the power are float32, so ~1e-7 relative error is expected.
    var X = _two_groups()
    var m = IsolationForest[F32](n_estimators=9, contamination=0.2)
    m.fit(X.cast[F32]())
    var expected = _score_from_path(1.0 + _c(3), 6)
    var s = m.score_samples(X.cast[F32]())
    for i in range(6):
        _assert_close(s[i], expected, atol=1e-6)
    _assert_close(m.offset_, expected, atol=1e-6)
    # Float64 queries against a float32-compute model.
    var s64 = m.score_samples(X)
    for i in range(6):
        _assert_close(s64[i], expected, atol=1e-6)


def _run_detector[
    O: OutlierDetector
](mut o: O, X: Matrix[F64]) raises -> Tuple[List[Int], List[Int]]:
    o.fit(X)
    var p = o.predict(X)
    var s = o.score_samples(X)
    var d = o.decision_function(X)
    for i in range(len(p)):
        assert_equal(p[i], -1 if d[i] < 0.0 else 1)
        assert_true(s[i] < 0.0)
    return (p^, o.fit_predict(X))


def test_trait_outlier_detector_generic_usage() raises:
    var X = _blob_with_outlier()
    var m = IF(n_estimators=20, contamination=0.05, random_state=9)
    var res = _run_detector(m, X)
    assert_equal(len(res[0]), 41)
    # fit_predict refits with the same seed: identical labels.
    _assert_lists_equal(res[1], res[0])
    _assert_lists_equal(res[1], m.predict(X))
    for i in range(41):
        assert_true(res[0][i] == 1 or res[0][i] == -1)
    assert_equal(res[0][OUTLIER_ROW], -1)


def test_dataset_fit_predict_match_matrix_api() raises:
    # The Dataset overloads fit/predict on the records and ignore targets.
    var X = _blob_with_outlier()
    var y = List[Scalar[F64]]()
    for i in range(41):
        y.append(Float64(i % 3))
    var ds = Dataset[F64, F64](X.copy(), y^)
    var a = IF(n_estimators=15, contamination=0.1, random_state=4)
    var b = IF(n_estimators=15, contamination=0.1, random_state=4)
    fit_dataset(a, ds)
    b.fit(X)
    assert_true(a.is_fitted)
    assert_equal(a.n_features_in_, 2)
    assert_equal(a.offset_, b.offset_)
    _assert_scores_equal(a.score_samples(X), b.score_samples(X))
    var p = predict_dataset(a, ds)
    _assert_lists_equal(p, b.predict(X))
    _assert_lists_equal(predict_dataset(b, ds), b.predict(X))
    assert_equal(p[OUTLIER_ROW], -1)

    # float32 records with integer targets go through the same path.
    var X32 = X.cast[F32]()
    var y32 = List[Scalar[DType.int32]]()
    for _ in range(41):
        y32.append(Int32(0))
    var ds32 = Dataset[F32, DType.int32](X32.copy(), y32^)
    var c = IF(n_estimators=15, contamination=0.1, random_state=4)
    var d = IF(n_estimators=15, contamination=0.1, random_state=4)
    fit_dataset(c, ds32)
    d.fit(X32)
    assert_equal(c.offset_, d.offset_)
    _assert_lists_equal(predict_dataset(c, ds32), d.predict(X32))


# ---------------------------------------------------------------------------
# Copy isolation and strong exception safety
# ---------------------------------------------------------------------------


def test_state_copy_isolation_across_refit() raises:
    var X2 = _blob_with_outlier()
    var X3 = _grid(30, 3)
    var m = IF(n_estimators=12, contamination=0.1, random_state=7)
    m.fit(X2)
    var before = m.score_samples(X2)
    var offset_before = m.offset_
    var samples_before = m.estimators_samples_.copy()
    var snap = m.copy()
    var snap2 = IF(copy=m)

    m.fit(X3)
    assert_equal(m.n_features_in_, 3)
    assert_equal(m.max_samples_, 30)

    var snaps = [snap^, snap2^]
    for k in range(2):
        assert_true(snaps[k].is_fitted)
        assert_equal(snaps[k].n_features_in_, 2)
        assert_equal(snaps[k].max_samples_, 41)
        assert_equal(snaps[k].offset_, offset_before)
        for t in range(12):
            _assert_lists_equal(
                snaps[k].estimators_samples_[t], samples_before[t]
            )
        _assert_scores_equal(snaps[k].score_samples(X2), before)
        with assert_raises(contains="DimensionMismatchError"):
            _ = snaps[k].score_samples(X3)


def test_state_failing_refit_preserves_fit() raises:
    var X = _blob_with_outlier()
    var m = IF(n_estimators=10, contamination=0.1, random_state=3)
    m.fit(X)
    var s_before = m.score_samples(X)
    var offset_before = m.offset_
    var feats_before = m.estimators_features_.copy()

    # Non-finite data, a single row (c(1) = 0), wrong-width empty input and a
    # parameter invalidated after construction must all fail cleanly.
    var X_nan = _grid(10, 4)
    X_nan[3, 1] = nan[F64]()
    with assert_raises(contains="InvalidParameterError"):
        m.fit(X_nan)
    var X1 = Matrix[F64](1, 4, 1.0)
    with assert_raises(contains="InvalidParameterError"):
        m.fit(X1)
    var X_empty = Matrix[F64](0, 4, 0.0)
    with assert_raises(contains="DimensionMismatchError"):
        m.fit(X_empty)
    m.n_estimators = 0
    with assert_raises(contains="InvalidParameterError"):
        m.fit(_grid(10, 4))
    m.n_estimators = 10

    assert_true(m.is_fitted)
    assert_equal(m.n_features_in_, 2)
    assert_equal(m.max_samples_, 41)
    assert_equal(m.offset_, offset_before)
    assert_equal(len(m.estimators_features_), 10)
    for t in range(10):
        _assert_lists_equal(m.estimators_features_[t], feats_before[t])
    _assert_scores_equal(m.score_samples(X), s_before)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_serialize_fitted_round_trip() raises:
    var X = _blob_with_outlier()
    var m = IF(
        n_estimators=9,
        max_samples_ratio=0.6,
        contamination=0.13,
        max_features=0.5,
        bootstrap=True,
        random_state=21,
    )
    m.fit(X)
    var r = loads[IF](dumps(m))

    assert_true(r.is_fitted)
    assert_equal(r.n_estimators, 9)
    assert_equal(r.max_samples, 0)
    assert_equal(r.max_samples_ratio, 0.6)
    assert_equal(r.contamination, 0.13)
    assert_equal(r.max_features, 0.5)
    assert_true(r.bootstrap)
    assert_equal(r.random_state, 21)
    assert_equal(r.n_features_in_, 2)
    assert_equal(r.max_samples_, m.max_samples_)
    assert_equal(r.max_samples_, 24)
    assert_equal(r.offset_, m.offset_)
    for t in range(9):
        _assert_lists_equal(
            r.estimators_features_[t], m.estimators_features_[t]
        )
        _assert_lists_equal(r.estimators_samples_[t], m.estimators_samples_[t])

    var Q = _grid(15, 2)
    _assert_scores_equal(r.score_samples(X), m.score_samples(X))
    _assert_scores_equal(r.score_samples(Q), m.score_samples(Q))
    _assert_scores_equal(r.decision_function(Q), m.decision_function(Q))
    _assert_lists_equal(r.predict(X), m.predict(X))

    # A second dump of the restored model is byte-identical.
    var b1 = dumps(m)
    var b2 = dumps(r)
    assert_equal(len(b1), len(b2))
    for i in range(len(b1)):
        assert_equal(b1[i], b2[i])


def test_serialize_unfitted_round_trip_then_fit() raises:
    var u = IF(
        n_estimators=7,
        max_samples=11,
        contamination=0.2,
        max_features=0.5,
        bootstrap=True,
        random_state=99,
    )
    var r = loads[IF](dumps(u))
    assert_false(r.is_fitted)
    assert_equal(r.n_estimators, 7)
    assert_equal(r.max_samples, 11)
    assert_equal(r.max_samples_ratio, 0.0)
    assert_equal(r.contamination, 0.2)
    assert_equal(r.max_features, 0.5)
    assert_true(r.bootstrap)
    assert_equal(r.random_state, 99)

    var X = _grid(25, 4)
    with assert_raises(contains="NotFittedError"):
        _ = r.score_samples(X)

    # The restored hyperparameters (seed included) reproduce the original fit.
    u.fit(X)
    r.fit(X)
    _assert_scores_equal(r.score_samples(X), u.score_samples(X))
    assert_equal(r.offset_, u.offset_)


def test_serialize_truncated_buffers_raise() raises:
    # Every strict prefix of a fitted model's bytes must be rejected.
    var m = IF(n_estimators=2, contamination=0.1, random_state=1)
    m.fit(_grid(8, 2))
    var full = dumps(m)
    assert_true(len(full) > 0)
    for cut in range(len(full)):
        var part = List[UInt8](capacity=cut)
        for i in range(cut):
            part.append(full[i])
        with assert_raises():
            _ = loads[IF](part)


def test_serialize_corrupted_or_foreign_buffers_raise() raises:
    var X = _grid(12, 3)
    var m = IF(n_estimators=4, max_features=0.67, random_state=2)
    m.fit(X)

    # A feature index outside [0, n_features_in_) would read out of bounds.
    var bad_feat = m.copy()
    bad_feat.estimators_features_[1][0] = 3
    with assert_raises():
        _ = loads[IF](dumps(bad_feat))

    # Each tree's subsample must hold max_samples_ rows.
    var long_draw = m.copy()
    long_draw.estimators_samples_[2].append(0)
    with assert_raises():
        _ = loads[IF](dumps(long_draw))

    # A fitted model with max_samples_ < 2 would normalise by c(1) = 0.
    var tiny = m.copy()
    tiny.max_samples_ = 1
    with assert_raises():
        _ = loads[IF](dumps(tiny))

    # Another model's bytes are rejected by the header, both ways round.
    var y: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var rf = RandomForestRegressor(n_estimators=2, max_depth=2)
    rf.fit(_grid(6, 3), y)
    with assert_raises():
        _ = loads[IF](dumps(rf))
    with assert_raises():
        _ = loads[RandomForestRegressor[F64]](dumps(m))


def _assert_loads_rejects(m: IF) raises:
    with assert_raises(contains="DataConversionError"):
        _ = loads[IF](dumps(m))


def test_serialize_corrupted_tree_nodes_raise() raises:
    # Each case breaks exactly one tree-level invariant and leaves every other
    # check satisfied, so it is caught only by the guard it targets.
    var X = _grid(12, 3)
    var m = IF(n_estimators=3, max_features=0.67, random_state=2)
    m.fit(X)
    var ok = loads[IF](dumps(m))
    _assert_scores_equal(ok.score_samples(X), m.score_samples(X))

    # Tree 0 uses 2 of 3 columns, so feature index 2 is in range for X but
    # not for the tree's subset.
    assert_equal(len(m.estimators_features_[0]), 2)
    var tree = m._trees[0].copy()
    var n_nodes = tree.n_nodes()
    assert_true(tree.feature[0] >= 0)
    # An internal node and a leaf below the root.
    var inner = -1
    var leaf = -1
    for i in range(1, n_nodes):
        if tree.feature[i] >= 0 and inner < 0:
            inner = i
        if tree.feature[i] < 0 and leaf < 0:
            leaf = i
    assert_true(inner > 0 and leaf > 0)

    # Child ids must point strictly forward and inside the node list.
    var self_ref = m.copy()
    self_ref._trees[0].left[0] = 0
    _assert_loads_rejects(self_ref)
    var backward = m.copy()
    backward._trees[0].right[inner] = 0
    _assert_loads_rejects(backward)
    var dangling = m.copy()
    dangling._trees[0].left[0] = n_nodes
    _assert_loads_rejects(dangling)

    # Both children the same node.
    var same = m.copy()
    same._trees[0].right[0] = same._trees[0].left[0]
    _assert_loads_rejects(same)

    # Feature index at the subset size (still < n_features_in_).
    var feat = m.copy()
    feat._trees[0].feature[0] = 2
    _assert_loads_rejects(feat)

    # Node sample counts outside [1, max_samples_] below the root.
    var empty_leaf = m.copy()
    empty_leaf._trees[0].n_node_samples[leaf] = 0
    _assert_loads_rejects(empty_leaf)
    var big_node = m.copy()
    big_node._trees[0].n_node_samples[inner] = m.max_samples_ + 1
    _assert_loads_rejects(big_node)

    # Root count in range but different from max_samples_.
    var root = m.copy()
    root._trees[0].n_node_samples[0] = m.max_samples_ - 1
    _assert_loads_rejects(root)

    # Non-finite thresholds would route every query the same way.
    var bad_t: List[Float64] = [nan[F64](), inf[F64](), -inf[F64]()]
    for k in range(3):
        var thr = m.copy()
        thr._trees[0].threshold[0] = bad_t[k]
        _assert_loads_rejects(thr)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_errors_invalid_constructor_params() raises:
    var bad_counts: List[Int] = [0, -1]
    for k in range(2):
        with assert_raises(contains="InvalidParameterError"):
            _ = IF(n_estimators=bad_counts[k])
    with assert_raises(contains="InvalidParameterError"):
        _ = IF(max_samples=-1)

    var bad_ratio: List[Float64] = [-0.1, 1.5, nan[F64](), inf[F64]()]
    for k in range(len(bad_ratio)):
        with assert_raises(contains="InvalidParameterError"):
            _ = IF(max_samples_ratio=bad_ratio[k])

    # Both max_samples forms at once are ambiguous.
    with assert_raises(contains="InvalidParameterError"):
        _ = IF(max_samples=10, max_samples_ratio=0.5)

    var bad_cont: List[Float64] = [
        -0.1,
        0.5000001,
        1.0,
        nan[F64](),
        inf[F64](),
    ]
    for k in range(len(bad_cont)):
        with assert_raises(contains="InvalidParameterError"):
            _ = IF(contamination=bad_cont[k])

    var bad_feat: List[Float64] = [0.0, -0.5, 1.5, nan[F64](), inf[F64]()]
    for k in range(len(bad_feat)):
        with assert_raises(contains="InvalidParameterError"):
            _ = IF(max_features=bad_feat[k])

    # Boundary values are accepted.
    _ = IF(contamination=0.5, max_features=1.0, max_samples_ratio=1.0)
    _ = IF(contamination=1e-9, max_features=1e-9, max_samples=1)


def test_errors_too_few_samples_per_tree() raises:
    # max_samples_ = 1 makes c(max_samples_) = 0 (score undefined); 0 rows
    # per tree cannot build a tree. Both are rejected at fit.
    var X1 = Matrix[F64](1, 2, 1.0)
    var m = IF()
    with assert_raises(contains="InvalidParameterError"):
        m.fit(X1)
    assert_false(m.is_fitted)

    var X = _grid(10, 2)
    var one = IF(max_samples=1)
    with assert_raises(contains="InvalidParameterError"):
        one.fit(X)
    # int(0.15 * 10) = 1 and int(0.05 * 10) = 0.
    var r_one = IF(max_samples_ratio=0.15)
    with assert_raises(contains="InvalidParameterError"):
        r_one.fit(X)
    var r_zero = IF(max_samples_ratio=0.05)
    with assert_raises(contains="InvalidParameterError"):
        r_zero.fit(X)
    assert_false(one.is_fitted)
    assert_false(r_one.is_fitted)
    assert_false(r_zero.is_fitted)

    # Two rows is the minimum that works.
    var X2 = _grid(2, 2)
    var ok = IF(n_estimators=3)
    ok.fit(X2)
    assert_equal(ok.max_samples_, 2)


def test_errors_unfitted_estimator() raises:
    var X = _grid(5, 2)
    var m = IF()
    with assert_raises(contains="NotFittedError: This IsolationForest"):
        _ = m.predict(X)
    with assert_raises(contains="NotFittedError: This IsolationForest"):
        _ = m.score_samples(X)
    with assert_raises(contains="NotFittedError: This IsolationForest"):
        _ = m.decision_function(X)


def test_errors_dimension_mismatch_and_empty_input() raises:
    var m = IF(n_estimators=5)
    m.fit(_grid(10, 3))
    var X_wide = _grid(4, 4)
    var X_narrow = _grid(4, 2)
    var X_empty = Matrix[F64](0, 3, 0.0)
    var bad = [X_wide^, X_narrow^, X_empty^]
    for k in range(3):
        with assert_raises(contains="DimensionMismatchError"):
            _ = m.predict(bad[k])
        with assert_raises(contains="DimensionMismatchError"):
            _ = m.score_samples(bad[k])
        with assert_raises(contains="DimensionMismatchError"):
            _ = m.decision_function(bad[k])


def test_errors_non_finite_input() raises:
    var vals: List[Float64] = [nan[F64](), inf[F64](), -inf[F64]()]
    var m = IF(n_estimators=5)
    for k in range(3):
        var X = _grid(10, 2)
        X[4, 1] = vals[k]
        with assert_raises(contains="InvalidParameterError"):
            m.fit(X)
    assert_false(m.is_fitted)

    m.fit(_grid(10, 2))
    for k in range(3):
        var Q = _grid(3, 2)
        Q[2, 0] = vals[k]
        with assert_raises(contains="InvalidParameterError"):
            _ = m.predict(Q)
        with assert_raises(contains="InvalidParameterError"):
            _ = m.score_samples(Q)
        with assert_raises(contains="InvalidParameterError"):
            _ = m.decision_function(Q)
    var Q32 = Matrix[F32](2, 2, 1.0)
    Q32[1, 1] = nan[F32]()
    with assert_raises(contains="InvalidParameterError"):
        _ = m.score_samples(Q32)


def test_errors_values_overflowing_compute_dtype() raises:
    # 1e39 is finite in float64 but becomes +inf when cast to float32, which
    # would give infinite thresholds; it must be rejected like NaN/Inf input.
    var X = _grid(10, 2)
    X[3, 0] = 1e39
    var m = IsolationForest[F32](n_estimators=5)
    with assert_raises(contains="Input contains NaN or infinity"):
        m.fit(X)
    assert_false(m.is_fitted)
    var fp = IsolationForest[F32](n_estimators=5)
    with assert_raises(contains="InvalidParameterError"):
        _ = fp.fit_predict(X)
    assert_false(fp.is_fitted)

    m.fit(_grid(10, 2))
    var Q = _grid(3, 2)
    Q[1, 1] = -1e39
    with assert_raises(contains="InvalidParameterError"):
        _ = m.score_samples(Q)
    with assert_raises(contains="InvalidParameterError"):
        _ = m.decision_function(Q)
    with assert_raises(contains="Input contains NaN or infinity"):
        _ = m.predict(Q)

    # The same values are fine at float64 compute precision.
    var m64 = IF(n_estimators=5)
    m64.fit(X)
    _ = m64.predict(Q)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
