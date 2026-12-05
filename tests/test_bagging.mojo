from std.math import isnan, isinf, nan, inf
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
    Dataset,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GaussianNB,
    LinearRegression,
    StandardScaler,
    PipelineClassifier,
    cross_val_score,
)
from strata.base import (
    fit as ds_fit,
    predict as ds_predict,
    predict_proba as ds_predict_proba,
)
from strata.ensemble import BaggingClassifier, BaggingRegressor
    PipelineRegressor,
    cross_val_score,
)
from strata.base import fit as ds_fit, predict as ds_predict
from strata.ensemble import BaggingRegressor

comptime F64 = DType.float64
comptime F32 = DType.float32
comptime TreeC = DecisionTreeClassifier[F64]
comptime TreeR = DecisionTreeRegressor[F64]
comptime NB = GaussianNB[F64]
comptime TreeR32 = DecisionTreeRegressor[F32]
comptime LinReg = LinearRegression[F64]


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def _rare_class_data() -> Tuple[Matrix[F64], List[Scalar[DType.int32]]]:
    """13 x 4 data, labels {-1, 5, 10} with a single sample of class 10.

    Column 3 is constant; labels are interleaved so the first label seen is 5.
    """
    var X = Matrix[F64](13, 4, 0.0)
    var y = List[Scalar[DType.int32]](capacity=13)
    for i in range(12):
        var label = 5 if i % 2 == 0 else -1
        var offset = 10.0 if label == 5 else 0.0
        X[i, 0] = offset + Float64(i) * 0.25
        X[i, 1] = Float64((i * 7) % 5)
        X[i, 2] = Float64(i % 3) - 1.0
        X[i, 3] = 2.0
        y.append(Int32(label))
    X[12, 0] = 30.0
    X[12, 1] = 4.0
    X[12, 2] = 1.0
    X[12, 3] = 2.0
    y.append(Int32(10))
    return (X^, y^)


def _rare_class_test_points() -> Matrix[F64]:
    var X = Matrix[F64](6, 4, 2.0)
    X[0, 0] = -3.0
    X[1, 0] = 5.0
    X[2, 0] = 11.0
    X[3, 0] = 20.0
    X[4, 0] = 29.0
    X[5, 0] = 100.0
    for i in range(6):
        X[i, 1] = Float64(i % 5)
        X[i, 2] = Float64(i % 3) - 1.0
    return X^


def _reg_data() -> Tuple[Matrix[F64], List[Float64]]:
    """15 x 3 nonlinear regression data with non-constant targets."""
    var X = Matrix[F64](15, 3, 0.0)
    var y = List[Float64](capacity=15)
    for i in range(15):
        X[i, 0] = Float64(i)
        X[i, 1] = Float64((i * 7) % 5)
        X[i, 2] = Float64((i * 3) % 4)
        var bump = 1.0 if i % 4 == 0 else 0.0
        y.append(0.1 * X[i, 0] * X[i, 0] + 2.0 * X[i, 1] - X[i, 2] + bump)
    return (X^, y^)


def _linear_data(n: Int, start: Float64) -> Tuple[Matrix[F64], List[Float64]]:
    """Noiseless y = 3 x0 - 2 x1 + 0.5 on non-collinear points."""
    var X = Matrix[F64](n, 2, 0.0)
    var y = List[Float64](capacity=n)
    for i in range(n):
        var t = start + Float64(i)
        X[i, 0] = t
        X[i, 1] = Float64((i * i) % 11) + 0.1 * t
        y.append(3.0 * X[i, 0] - 2.0 * X[i, 1] + 0.5)
    return (X^, y^)


# ---------------------------------------------------------------------------
# Oracles: recompute ensemble outputs from fitted members and bookkeeping
# ---------------------------------------------------------------------------


def _encode(y: List[Scalar[DType.int32]], classes: List[Int]) -> List[Int]:
    var out = List[Int](capacity=len(y))
    for i in range(len(y)):
        for k in range(len(classes)):
            if classes[k] == Int(y[i]):
                out.append(k)
                break
    return out^


def _member_aligned_proba(
    bag: BaggingClassifier[TreeC],
    m: Int,
    X: Matrix[F64],
    y_enc: List[Int],
) raises -> Matrix[F64]:
    """Member `m`'s proba on X widened to K columns by the classes it drew."""
    var K = bag.n_classes_
    var present = List[Bool](capacity=K)
    for _ in range(K):
        present.append(False)
    for s in range(len(bag.estimators_samples_[m])):
        present[y_enc[bag.estimators_samples_[m][s]]] = True
    var seen = List[Int]()
    for k in range(K):
        if present[k]:
            seen.append(k)

    # Members must be trained on encoded labels 0..K-1.
    assert_equal(len(bag.estimators_[m].classes_), len(seen))
    for j in range(len(seen)):
        assert_equal(bag.estimators_[m].classes_[j], seen[j])

    var Xs = X.select_columns(bag.estimators_features_[m])
    var p = bag.estimators_[m].predict_proba(Xs)
    assert_equal(p.cols, len(seen))
    var out = Matrix[F64](X.rows, K, 0.0)
    for i in range(X.rows):
        for j in range(len(seen)):
            out[i, seen[j]] = p[i, j]
    return out^


def _member_pred(
    bag: BaggingRegressor[TreeR], m: Int, X: Matrix[F64]
) raises -> List[Float64]:
    var Xs = X.select_columns(bag.estimators_features_[m])
    return bag.estimators_[m].predict(Xs)


def _contains(xs: List[Int], v: Int) -> Bool:
    for i in range(len(xs)):
        if xs[i] == v:
            return True
    return False


def _argmax_row(P: Matrix[F64], i: Int) -> Int:
    var best = 0
    for k in range(1, P.cols):
        if P[i, k] > P[i, best]:
            best = k
    return best


def _assert_lists_equal(a: List[Int], b: List[Int]) raises:
    assert_equal(len(a), len(b))
    for i in range(len(a)):
        assert_equal(a[i], b[i])


# ---------------------------------------------------------------------------
# Parity with the base estimator when nothing is resampled
# ---------------------------------------------------------------------------


def test_classifier_no_resampling_matches_base_tree() raises:
    var data = _rare_class_data()
    var X_test = _rare_class_test_points()

    var base = TreeC(max_depth=2, random_state=7)
    base.fit(data[0], data[1])

    var bag = BaggingClassifier[TreeC](
        TreeC(max_depth=2, random_state=7),
        n_estimators=4,
        bootstrap=False,
    )
    bag.fit(data[0], data[1])

    assert_true(bag.is_fitted)
    assert_equal(bag.n_features_in_, 4)
    assert_equal(bag.n_classes_, 3)
    _assert_lists_equal(bag.classes_, [-1, 5, 10])
    assert_equal(len(bag.estimators_), 4)

    # Without replacement at max_samples=1.0: every row exactly once, all cols.
    for m in range(4):
        var s = bag.estimators_samples_[m].copy()
        sort(s)
        _assert_lists_equal(s, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        _assert_lists_equal(bag.estimators_features_[m], [0, 1, 2, 3])

    # oob_score=False: NaN score and empty OOB container.
    assert_true(isnan(bag.oob_score_))
    assert_equal(bag.oob_decision_function_.rows, 0)

    var Xs = [data[0].copy(), X_test.copy()]
    for t in range(2):
        var p_base = base.predict_proba(Xs[t])
        var p_bag = bag.predict_proba(Xs[t])
        assert_equal(p_bag.rows, p_base.rows)
        assert_equal(p_bag.cols, 3)
        for i in range(p_base.rows):
            for k in range(3):
                # Mean of 4 identical values: only summation rounding.
                assert_almost_equal(p_bag[i, k], p_base[i, k], atol=1e-12)
        _assert_lists_equal(bag.predict(Xs[t]), base.predict(Xs[t]))


def test_classifier_no_resampling_matches_gaussian_nb() raises:
    var data = _rare_class_data()
    var X_test = _rare_class_test_points()
    # Drop the constant column: GaussianNB is fine with it, but keep the
    # comparison about bagging rather than variance smoothing.
    var cols: List[Int] = [0, 1, 2]
    var X = data[0].select_columns(cols)
    var Xt = X_test.select_columns(cols)

    var base = NB()
    base.fit(X, data[1])
    var bag = BaggingClassifier[NB](NB(), n_estimators=3, bootstrap=False)
    bag.fit(X, data[1])

    var p_base = base.predict_proba(Xt)
    var p_bag = bag.predict_proba(Xt)
    assert_equal(p_bag.cols, 3)
    for i in range(Xt.rows):
        for k in range(3):
            # Members see rows in a different order, so per-class sums differ
            # by a few ulps before exp(); 1e-10 bounds that, not a model gap.
            assert_almost_equal(p_bag[i, k], p_base[i, k], atol=1e-10)
    _assert_lists_equal(bag.predict(Xt), base.predict(Xt))
    _assert_lists_equal(bag.predict(X), base.predict(X))


def test_regressor_no_resampling_matches_base_tree() raises:
    var data = _reg_data()
    var base = TreeR(max_depth=3, random_state=3)
    base.fit(data[0], data[1])
    var bag = BaggingRegressor[TreeR](
        TreeR(max_depth=3, random_state=3), n_estimators=3, bootstrap=False
    )
    bag.fit(data[0], data[1])

    assert_true(bag.is_fitted)
    assert_equal(bag.n_features_in_, 3)
    assert_true(isnan(bag.oob_score_))
    assert_equal(len(bag.oob_prediction_), 0)

    var pb = base.predict(data[0])
    var pg = bag.predict(data[0])
    assert_equal(len(pg), 15)
    for i in range(15):
        assert_almost_equal(pg[i], pb[i], atol=1e-12)


def test_regressor_linear_base_exact_under_resampling() raises:
    # Every subsample of noiseless planar data recovers the same plane, so any
    # bootstrap / subsample ensemble of LinearRegression is exact.
    var train = _linear_data(20, 0.0)
    var test = _linear_data(7, 40.0)
    var boots: List[Bool] = [True, False]
    var ratios: List[Float64] = [1.0, 0.5]
    for c in range(2):
        var bag = BaggingRegressor[LinReg](
            LinReg(),
            n_estimators=6,
            max_samples=ratios[c],
            bootstrap=boots[c],
            random_state=11,
        )
        bag.fit(train[0], train[1])
        var pred = bag.predict(test[0])
        for i in range(7):
            assert_almost_equal(pred[i], test[1][i], atol=1e-8)


# ---------------------------------------------------------------------------
# Ensemble aggregation oracles
# ---------------------------------------------------------------------------


def test_classifier_proba_aligns_members_missing_classes() raises:
    # max_samples=0.5 -> 6 draws of 13: most members miss the single class-10
    # row, so their proba has fewer columns and must be re-aligned.
    var data = _rare_class_data()
    var X_test = _rare_class_test_points()
    var bag = BaggingClassifier[TreeC](
        TreeC(random_state=5),
        n_estimators=7,
        max_samples=0.5,
        max_features=0.5,
        bootstrap=True,
        bootstrap_features=True,
        random_state=3,
    )
    bag.fit(data[0], data[1])
    _assert_lists_equal(bag.classes_, [-1, 5, 10])
    var y_enc = _encode(data[1], bag.classes_)

    var missed = 0
    for m in range(7):
        if not _contains(bag.estimators_samples_[m], 12):
            missed += 1
    assert_true(missed > 0)

    var Xs = [data[0].copy(), X_test.copy()]
    for t in range(2):
        var expected = Matrix[F64](Xs[t].rows, 3, 0.0)
        for m in range(7):
            var pm = _member_aligned_proba(bag, m, Xs[t], y_enc)
            for i in range(Xs[t].rows):
                for k in range(3):
                    expected[i, k] += pm[i, k]
        var proba = bag.predict_proba(Xs[t])
        var pred = bag.predict(Xs[t])
        assert_equal(proba.rows, Xs[t].rows)
        assert_equal(proba.cols, 3)
        for i in range(Xs[t].rows):
            var row_sum = 0.0
            for k in range(3):
                assert_almost_equal(
                    proba[i, k], expected[i, k] / 7.0, atol=1e-12
                )
                row_sum += proba[i, k]
            assert_almost_equal(row_sum, 1.0, atol=1e-12)
            assert_equal(pred[i], bag.classes_[_argmax_row(proba, i)])


def test_regressor_predict_is_member_mean_with_feature_subsets() raises:
    var data = _reg_data()
    var X_test = Matrix[F64](5, 3, 0.0)
    for i in range(5):
        X_test[i, 0] = Float64(i) * 3.5 - 1.0
        X_test[i, 1] = Float64(4 - i)
        X_test[i, 2] = Float64(i % 4)

    var bag = BaggingRegressor[TreeR](
        TreeR(max_depth=3, random_state=1),
        n_estimators=6,
        max_samples=0.8,
        max_features=0.67,
        bootstrap=True,
        bootstrap_features=True,
        random_state=9,
    )
    bag.fit(data[0], data[1])

    var n_draw = Int(Float64(0.8) * 15.0)
    for m in range(6):
        assert_equal(len(bag.estimators_samples_[m]), n_draw)
        assert_equal(len(bag.estimators_features_[m]), 2)
        assert_equal(bag.estimators_[m].n_features_in_, 2)

    var pred = bag.predict(X_test)
    assert_equal(len(pred), 5)
    for i in range(5):
        var acc = 0.0
        for m in range(6):
            acc += _member_pred(bag, m, X_test)[i]
        assert_almost_equal(pred[i], acc / 6.0, atol=1e-12)


def test_single_draw_members_average_drawn_targets() raises:
    # n_draw = Int(0.39 * 5) = 1 (truncation): each member is a one-row tree
    # that predicts its drawn target everywhere.
    var X = Matrix[F64](5, 2, 0.0)
    var y: List[Float64] = [1.0, 2.0, 4.0, 8.0, 16.0]
    for i in range(5):
        X[i, 0] = Float64(i)
        X[i, 1] = Float64(i * i)
    var bag = BaggingRegressor[TreeR](
        TreeR(), n_estimators=9, max_samples=0.39, random_state=4
    )
    bag.fit(X, y)

    var expected = 0.0
    for m in range(9):
        assert_equal(len(bag.estimators_samples_[m]), 1)
        expected += y[bag.estimators_samples_[m][0]]
    expected /= 9.0
    var X_new = Matrix[F64](3, 2, -50.0)
    X_new[1, 0] = 2.0
    X_new[2, 1] = 99.0
    var pred = bag.predict(X_new)
    for i in range(3):
        assert_almost_equal(pred[i], expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Draw bookkeeping invariants
# ---------------------------------------------------------------------------


def test_draw_invariants_all_bootstrap_modes() raises:
    # N=8, D=6, max_samples=0.75 -> n_draw=6; max_features=0.5 -> n_feat=3.
    var X = Matrix[F64](8, 6, 0.0)
    var y = List[Float64](capacity=8)
    for i in range(8):
        for j in range(6):
            X[i, j] = Float64((i + 1) * (j + 2) % 7)
        y.append(Float64(i))

    for mode in range(4):
        var boot = mode % 2 == 0
        var boot_feat = mode >= 2
        var bag = BaggingRegressor[TreeR](
            TreeR(),
            n_estimators=20,
            max_samples=0.75,
            max_features=0.5,
            bootstrap=boot,
            bootstrap_features=boot_feat,
            random_state=21,
        )
        bag.fit(X, y)
        assert_equal(len(bag.estimators_), 20)
        assert_equal(len(bag.estimators_samples_), 20)
        assert_equal(len(bag.estimators_features_), 20)

        var any_dup_sample = False
        var any_dup_feat = False
        for m in range(20):
            var s = bag.estimators_samples_[m].copy()
            var f = bag.estimators_features_[m].copy()
            assert_equal(len(s), 6)
            assert_equal(len(f), 3)
            assert_equal(bag.estimators_[m].n_features_in_, 3)
            for k in range(6):
                assert_true(s[k] >= 0 and s[k] < 8)
            for k in range(3):
                assert_true(f[k] >= 0 and f[k] < 6)
                if k > 0:
                    # Stored ascending; strictly so without replacement.
                    assert_true(f[k] >= f[k - 1])
                    if f[k] == f[k - 1]:
                        any_dup_feat = True
            sort(s)
            for k in range(1, 6):
                if s[k] == s[k - 1]:
                    any_dup_sample = True
        # Without replacement: never a duplicate. With replacement: P(no
        # duplicate in any of 20 members) is ~1e-22 for samples, ~8e-6 for
        # features, so a duplicate-free result means no replacement happened.
        assert_equal(any_dup_sample, boot)
        assert_equal(any_dup_feat, boot_feat)


def test_random_state_determinism_and_refit() raises:
    var data = _rare_class_data()
    var make = BaggingClassifier[TreeC](
        TreeC(random_state=2),
        n_estimators=5,
        max_samples=0.7,
        max_features=0.75,
        bootstrap_features=True,
        random_state=42,
    )
    var a = make.copy()
    var b = make.copy()
    a.fit(data[0], data[1])
    b.fit(data[0], data[1])
    for m in range(5):
        _assert_lists_equal(a.estimators_samples_[m], b.estimators_samples_[m])
        _assert_lists_equal(
            a.estimators_features_[m], b.estimators_features_[m]
        )
    var pa = a.predict_proba(data[0])
    var pb = b.predict_proba(data[0])
    for i in range(13):
        for k in range(3):
            assert_equal(pa[i, k], pb[i, k])

    # Refitting the same object reseeds: identical draws again.
    var first = a.estimators_samples_.copy()
    a.fit(data[0], data[1])
    for m in range(5):
        _assert_lists_equal(a.estimators_samples_[m], first[m])

    # A different seed changes the draws.
    var c = BaggingClassifier[TreeC](
        TreeC(random_state=2),
        n_estimators=5,
        max_samples=0.7,
        max_features=0.75,
        bootstrap_features=True,
        random_state=43,
    )
    c.fit(data[0], data[1])
    var differs = False
    for m in range(5):
        var sa = a.estimators_samples_[m].copy()
        var sc = c.estimators_samples_[m].copy()
        for k in range(len(sa)):
            if sa[k] != sc[k]:
                differs = True
    assert_true(differs)


# ---------------------------------------------------------------------------
# Out-of-bag estimates
# ---------------------------------------------------------------------------


def test_classifier_oob_matches_hand_computation() raises:
    var data = _rare_class_data()
    var bag = BaggingClassifier[TreeC](
        TreeC(max_depth=2, random_state=8),
        n_estimators=8,
        max_features=0.75,
        oob_score=True,
        random_state=17,
    )
    bag.fit(data[0], data[1])
    var y_enc = _encode(data[1], bag.classes_)

    var expected = Matrix[F64](13, 3, 0.0)
    var counts = List[Int](capacity=13)
    for _ in range(13):
        counts.append(0)
    for m in range(8):
        var pm = _member_aligned_proba(bag, m, data[0], y_enc)
        for i in range(13):
            if not _contains(bag.estimators_samples_[m], i):
                counts[i] += 1
                for k in range(3):
                    expected[i, k] += pm[i, k]

    var oob = bag.oob_decision_function_.copy()
    assert_equal(oob.rows, 13)
    assert_equal(oob.cols, 3)
    var covered = 0
    var correct = 0
    for i in range(13):
        if counts[i] == 0:
            for k in range(3):
                assert_true(isnan(oob[i, k]))
            continue
        covered += 1
        var row_sum = 0.0
        for k in range(3):
            expected[i, k] /= Float64(counts[i])
            assert_almost_equal(oob[i, k], expected[i, k], atol=1e-12)
            row_sum += oob[i, k]
        assert_almost_equal(row_sum, 1.0, atol=1e-12)
        if _argmax_row(expected, i) == y_enc[i]:
            correct += 1
    assert_true(covered > 0)
    assert_almost_equal(
        bag.oob_score_, Float64(correct) / Float64(covered), atol=1e-12
    )
    assert_true(bag.oob_score_ >= 0.0 and bag.oob_score_ <= 1.0)


def test_regressor_oob_matches_hand_computation() raises:
    var data = _reg_data()
    var bag = BaggingRegressor[TreeR](
        TreeR(max_depth=2, random_state=6),
        n_estimators=10,
        max_features=0.67,
        bootstrap_features=True,
        oob_score=True,
        random_state=5,
    )
    bag.fit(data[0], data[1])

    var sums = List[Float64](capacity=15)
    var counts = List[Int](capacity=15)
    for _ in range(15):
        sums.append(0.0)
        counts.append(0)
    for m in range(10):
        var pm = _member_pred(bag, m, data[0])
        for i in range(15):
            if not _contains(bag.estimators_samples_[m], i):
                sums[i] += pm[i]
                counts[i] += 1

    assert_equal(len(bag.oob_prediction_), 15)
    var covered = List[Int]()
    var y_mean = 0.0
    for i in range(15):
        if counts[i] == 0:
            assert_true(isnan(bag.oob_prediction_[i]))
        else:
            assert_almost_equal(
                bag.oob_prediction_[i], sums[i] / Float64(counts[i]), atol=1e-12
            )
            covered.append(i)
            y_mean += data[1][i]
    assert_true(len(covered) >= 2)
    y_mean /= Float64(len(covered))
    var ss_res = 0.0
    var ss_tot = 0.0
    for c in range(len(covered)):
        var i = covered[c]
        var r = data[1][i] - sums[i] / Float64(counts[i])
        var d = data[1][i] - y_mean
        ss_res += r * r
        ss_tot += d * d
    assert_almost_equal(bag.oob_score_, 1.0 - ss_res / ss_tot, atol=1e-10)


def test_classifier_single_sample_single_feature_oob_uncovered() raises:
    # N=1, D=1: every bootstrap contains the only row, so no OOB coverage.
    # max_features=0.5 with D=1 still keeps one feature (floor to 1).
    var X = Matrix[F64](1, 1, 3.0)
    var y_c: List[Scalar[DType.int32]] = [7]
    var clf = BaggingClassifier[TreeC](
        TreeC(), n_estimators=4, max_features=0.5, oob_score=True
    )
    clf.fit(X, y_c)
    assert_equal(clf.n_classes_, 1)
    _assert_lists_equal(clf.classes_, [7])
    for m in range(4):
        _assert_lists_equal(clf.estimators_samples_[m], [0])
        _assert_lists_equal(clf.estimators_features_[m], [0])
    var X_new = Matrix[F64](2, 1, 3.0)
    X_new[1, 0] = 100.0
    _assert_lists_equal(clf.predict(X_new), [7, 7])
    var p = clf.predict_proba(X_new)
    assert_equal(p.cols, 1)
    assert_equal(p[0, 0], 1.0)
    assert_equal(p[1, 0], 1.0)
    assert_true(isnan(clf.oob_score_))
    assert_equal(clf.oob_decision_function_.rows, 1)
    assert_true(isnan(clf.oob_decision_function_[0, 0]))


def test_regressor_single_sample_single_feature_oob_uncovered() raises:
    # N=1, D=1: every bootstrap contains the only row, so no OOB coverage.
    # max_features=0.5 with D=1 still keeps one feature (floor to 1).
    var X = Matrix[F64](1, 1, 3.0)
    var X_new = Matrix[F64](2, 1, 3.0)
    X_new[1, 0] = 100.0
    var y_r: List[Float64] = [2.5]
    var reg = BaggingRegressor[TreeR](
        TreeR(), n_estimators=3, max_features=0.5, oob_score=True
    )
    reg.fit(X, y_r)
    assert_almost_equal(reg.predict(X_new)[1], 2.5, atol=1e-12)
    assert_equal(len(reg.oob_prediction_), 1)
    assert_true(isnan(reg.oob_prediction_[0]))
    assert_true(isnan(reg.oob_score_))


def test_regressor_oob_constant_targets_and_single_covered_row() raises:
    # Constant targets with at least 2 OOB-covered rows: perfect predictions
    # must give oob_score_ == 1.0 (not 0.0).
    var X = Matrix[F64](12, 2, 0.0)
    var y_const = List[Float64](capacity=12)
    for i in range(12):
        X[i, 0] = Float64(i)
        X[i, 1] = Float64((i * 3) % 5)
        y_const.append(7.5)
    var bag_const = BaggingRegressor[TreeR](
        TreeR(), n_estimators=10, oob_score=True, random_state=5
    )
    bag_const.fit(X, y_const)
    assert_almost_equal(bag_const.oob_score_, 1.0, atol=1e-12)

    # Search for a seed with N=2, n_estimators=1 where one sample is drawn twice
    # so exactly 1 row is OOB-covered (< 2 needed for R^2) -> oob_score_ is NaN.
    var X2 = Matrix[F64](2, 1, 0.0)
    X2[0, 0] = 1.0
    X2[1, 0] = 2.0
    var y2: List[Float64] = [10.0, 20.0]
    var found_single_oob = False
    for seed in range(20):
        var b = BaggingRegressor[TreeR](
            TreeR(), n_estimators=1, oob_score=True, random_state=seed
        )
        b.fit(X2, y2)
        var s = b.estimators_samples_[0].copy()
        if s[0] == s[1]:
            found_single_oob = True
            var oob_idx = 1 - s[0]
            assert_true(isnan(b.oob_prediction_[s[0]]))
            assert_false(isnan(b.oob_prediction_[oob_idx]))
            assert_true(isnan(b.oob_score_))
            break
    assert_true(found_single_oob)

    # Disabling oob_score and refitting clears prior OOB artifacts.
    bag_const.oob_score = False
    bag_const.fit(X, y_const)
    assert_true(isnan(bag_const.oob_score_))
    assert_equal(len(bag_const.oob_prediction_), 0)


# ---------------------------------------------------------------------------
# Dtypes
# ---------------------------------------------------------------------------


def test_classifier_float32_features_and_integer_labels() raises:
    # Classifier: float32 X, int64 labels, default float64 compute.
    var X = Matrix[F32](8, 1, 0.0)
    var y = List[Scalar[DType.int64]](capacity=8)
    for i in range(8):
        X[i, 0] = Float32(i)
        y.append(Int64(-3 if i < 3 else 7))
    var base = TreeC(random_state=1)
    base.fit(X, y)
    var clf = BaggingClassifier[TreeC](
        TreeC(random_state=1), n_estimators=3, bootstrap=False
    )
    clf.fit(X, y)
    _assert_lists_equal(clf.classes_, [-3, 7])
    var p: Matrix[F32] = clf.predict_proba(X)
    var pb = base.predict_proba(X)
    for i in range(8):
        for k in range(2):
            assert_almost_equal(p[i, k], pb[i, k], atol=1e-6)
    _assert_lists_equal(clf.predict(X), base.predict(X))

    # Same classifier with float32 compute precision and OOB enabled.
    var clf32 = BaggingClassifier[GaussianNB[F32], F32](
        GaussianNB[F32](),
        n_estimators=8,
        bootstrap=True,
        oob_score=True,
        random_state=19,
    )
    clf32.fit(X, y)
    _assert_lists_equal(clf32.classes_, [-3, 7])
    assert_false(isnan(clf32.oob_score_))
    assert_equal(clf32.oob_decision_function_.rows, 8)
    assert_equal(clf32.oob_decision_function_.cols, 2)
    for i in range(8):
        var d0 = clf32.oob_decision_function_[i, 0]
        var d1 = clf32.oob_decision_function_[i, 1]
        if not isnan(d0):
            assert_false(isinf(d0))
            assert_false(isinf(d1))
            assert_almost_equal(d0 + d1, Float32(1.0), atol=1e-5)

    # Disabling oob_score and refitting clears prior OOB artifacts.
    clf32.oob_score = False
    clf32.fit(X, y)
    assert_true(isnan(clf32.oob_score_))
    assert_equal(clf32.oob_decision_function_.rows, 0)
    assert_equal(clf32.oob_decision_function_.cols, 0)


def test_classifier_int_matrix_and_floating_labels() raises:
    var X_int = Matrix[DType.int32](8, 2, 0)
    var y_flt: List[Float64] = [-1.0, -1.0, -1.0, -1.0, 5.0, 5.0, 5.0, 5.0]
    for i in range(8):
        X_int[i, 0] = Int32(i)
        X_int[i, 1] = Int32(i % 2)

    var clf = BaggingClassifier[TreeC](TreeC(), n_estimators=3, random_state=7)
    clf.fit(X_int, y_flt)
    _assert_lists_equal(clf.classes_, [-1, 5])
    var preds = clf.predict(X_int)
    assert_equal(len(preds), 8)
    _assert_lists_equal(preds, [-1, -1, -1, -1, 5, 5, 5, 5])

    # predict_proba rejects integer input matrices cleanly.
    with assert_raises(contains="DataConversionError"):
        _ = clf.predict_proba(X_int)

    # Fractional floating-point labels raise InvalidParameterError and keep prior fit.
    var y_frac: List[Float64] = [0.0, 0.5, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    with assert_raises(contains="InvalidParameterError"):
        clf.fit(X_int, y_frac)
    assert_true(clf.is_fitted)
    _assert_lists_equal(clf.classes_, [-1, 5])


def test_regressor_float32_features_and_integer_targets() raises:
    # Regressor: float32 X, int32 targets on an exact line y = 2 x + 1.
    var X = Matrix[F32](8, 1, 0.0)
    for i in range(8):
        X[i, 0] = Float32(i)
    var yi = List[Scalar[DType.int32]](capacity=8)
    for i in range(8):
        yi.append(Int32(2 * i + 1))
    var reg = BaggingRegressor[LinReg](
        LinReg(), n_estimators=4, random_state=13
    )
    reg.fit(X, yi)
    var pred: List[Float32] = reg.predict(X)
    for i in range(8):
        # float32 output: ~1e-6 relative rounding on values up to 15.
        assert_almost_equal(pred[i], Float32(2 * i + 1), atol=1e-4)


def test_regressor_float32_compute_dtype_with_oob() raises:
    var X = Matrix[F32](16, 2, 0.0)
    var y = List[Float32](capacity=16)
    for i in range(16):
        X[i, 0] = Float32(i)
        X[i, 1] = Float32((i * 5) % 4)
        y.append(Float32(1.5 * Float64(i) + 2.0 * Float64((i * 5) % 4)))

    var bag = BaggingRegressor[TreeR32, F32](
        TreeR32(max_depth=4), n_estimators=12, oob_score=True, random_state=7
    )
    bag.fit(X, y)
    var preds: List[Float32] = bag.predict(X)
    assert_equal(len(preds), 16)
    for i in range(16):
        assert_false(isnan(preds[i]))
        assert_false(isinf(preds[i]))
    assert_false(isnan(bag.oob_score_))
    assert_equal(len(bag.oob_prediction_), 16)


# ---------------------------------------------------------------------------
# Copy isolation & strong exception safety
# ---------------------------------------------------------------------------


def test_classifier_copy_isolation_across_refit() raises:
    var X2 = Matrix[F64](6, 2, 0.0)
    var y2: List[Scalar[DType.int32]] = [0, 0, 0, 1, 1, 1]
    for i in range(6):
        X2[i, 0] = Float64(i)
        X2[i, 1] = Float64(i % 2)
    var data3 = _rare_class_data()

    var clf = BaggingClassifier[TreeC](TreeC(), n_estimators=3, random_state=1)
    clf.fit(X2, y2)
    var before = clf.predict_proba(X2)
    var snap = clf.copy()
    var snap2 = BaggingClassifier[TreeC](copy=clf)
    clf.fit(data3[0], data3[1])
    assert_equal(clf.n_classes_, 3)
    assert_equal(clf.n_features_in_, 4)

    var snaps = [snap^, snap2^]
    for s in range(2):
        assert_equal(snaps[s].n_classes_, 2)
        assert_equal(snaps[s].n_features_in_, 2)
        _assert_lists_equal(snaps[s].classes_, [0, 1])
        assert_equal(len(snaps[s].estimators_samples_[0]), 6)
        var after = snaps[s].predict_proba(X2)
        for i in range(6):
            for k in range(2):
                assert_equal(after[i, k], before[i, k])


def test_regressor_copy_isolation_across_refit() raises:
    var X2 = Matrix[F64](6, 2, 0.0)
    for i in range(6):
        X2[i, 0] = Float64(i)
        X2[i, 1] = Float64(i % 2)
    var rdata = _reg_data()
    var ry: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var reg = BaggingRegressor[TreeR](TreeR(), n_estimators=3, random_state=1)
    reg.fit(X2, ry)
    var rbefore = reg.predict(X2)
    var rsnap = reg.copy()
    reg.fit(rdata[0], rdata[1])
    assert_equal(reg.n_features_in_, 3)
    assert_equal(rsnap.n_features_in_, 2)
    var rafter = rsnap.predict(X2)
    for i in range(6):
        assert_equal(rafter[i], rbefore[i])


def test_classifier_failing_refit_preserves_fitted_state() raises:
    # Classifier: GaussianNB with 2 fixed priors fails inside member fitting
    # once the refit data has 3 classes.
    var X = Matrix[F64](6, 1, 0.0)
    var y: List[Scalar[DType.int32]] = [0, 0, 0, 1, 1, 1]
    for i in range(6):
        X[i, 0] = Float64(i) + (5.0 if i >= 3 else 0.0)
    var priors = List[Scalar[F64]]()
    priors.append(0.5)
    priors.append(0.5)
    var clf = BaggingClassifier[NB](
        NB(priors=priors^), n_estimators=3, bootstrap=False
    )
    clf.fit(X, y)
    var before = clf.predict_proba(X)
    var samples_before = clf.estimators_samples_.copy()

    var X3 = Matrix[F64](9, 2, 0.0)
    var y3 = List[Scalar[DType.int32]](capacity=9)
    for i in range(9):
        X3[i, 0] = Float64(i * 4)
        X3[i, 1] = Float64(i % 2)
        y3.append(Int32(i // 3))
    with assert_raises(contains="InvalidParameterError"):
        clf.fit(X3, y3)
    var X_nan = Matrix[F64](6, 1, 1.0)
    X_nan[2, 0] = nan[F64]()
    with assert_raises(contains="InvalidParameterError"):
        clf.fit(X_nan, y)

    assert_true(clf.is_fitted)
    assert_equal(clf.n_classes_, 2)
    assert_equal(clf.n_features_in_, 1)
    _assert_lists_equal(clf.classes_, [0, 1])
    assert_equal(len(clf.estimators_), 3)
    for m in range(3):
        _assert_lists_equal(clf.estimators_samples_[m], samples_before[m])
    var after = clf.predict_proba(X)
    for i in range(6):
        for k in range(2):
            assert_equal(after[i, k], before[i, k])
def test_regressor_determinism_and_template_isolation() raises:
    var rdata = _reg_data()
    var template = TreeR(max_depth=3, random_state=5)
    var b1 = BaggingRegressor(
        template,
        n_estimators=6,
        max_samples=0.8,
        max_features=0.67,
        random_state=17,
    )
    var b2 = BaggingRegressor[TreeR](
        TreeR(max_depth=3, random_state=5),
        n_estimators=6,
        max_samples=0.8,
        max_features=0.67,
        random_state=17,
    )
    var b3 = BaggingRegressor[TreeR](
        TreeR(max_depth=3, random_state=5),
        n_estimators=6,
        max_samples=0.8,
        max_features=0.67,
        random_state=18,
    )

    # Mutating or fitting caller template after construction does not touch bag.
    template.fit(rdata[0], rdata[1])
    assert_false(b1.estimator.is_fitted)

    b1.fit(rdata[0], rdata[1])
    b2.fit(rdata[0], rdata[1])
    b3.fit(rdata[0], rdata[1])
    assert_false(b1.estimator.is_fitted)

    var p1 = b1.predict(rdata[0])
    var p2 = b2.predict(rdata[0])
    for i in range(15):
        assert_equal(p1[i], p2[i])

    var any_diff = False
    for m in range(6):
        for k in range(len(b1.estimators_samples_[m])):
            if b1.estimators_samples_[m][k] != b3.estimators_samples_[m][k]:
                any_diff = True
                break
    assert_true(any_diff)


def test_regressor_failing_refit_preserves_fitted_state() raises:
    # Regressor: refit where n_draw = Int(0.5 * 1) = 0 or mutated bad param must
    # fail at fit time and leave the earlier fit (and its OOB results) untouched.
    var rdata = _reg_data()
    var reg = BaggingRegressor[TreeR](
        TreeR(), n_estimators=4, max_samples=0.5, oob_score=True
    )
    reg.fit(rdata[0], rdata[1])
    var rbefore = reg.predict(rdata[0])
    var oob_before = reg.oob_score_
    var X1 = Matrix[F64](1, 2, 1.0)
    var y1: List[Float64] = [3.0]
    with assert_raises(contains="InvalidParameterError"):
        reg.fit(X1, y1)

    # Post-construction invalidation caught in fit() without corrupting state.
    reg.n_estimators = 0
    with assert_raises(contains="InvalidParameterError"):
        reg.fit(rdata[0], rdata[1])
    reg.n_estimators = 4

    assert_true(reg.is_fitted)
    assert_equal(reg.n_features_in_, 3)
    assert_equal(len(reg.oob_prediction_), 15)
    assert_equal(reg.oob_score_, oob_before)
    var rafter = reg.predict(rdata[0])
    for i in range(15):
        assert_equal(rafter[i], rbefore[i])


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_classifier_invalid_hyperparameters_raise() raises:
    var bad_ratios: List[Float64] = [
        0.0,
        -0.5,
        1.5,
        nan[F64](),
        inf[F64](),
        -inf[F64](),
    ]
    for r in range(len(bad_ratios)):
        with assert_raises(contains="InvalidParameterError"):
            _ = BaggingClassifier[TreeC](TreeC(), max_samples=bad_ratios[r])
        with assert_raises(contains="InvalidParameterError"):
            _ = BaggingClassifier[TreeC](TreeC(), max_features=bad_ratios[r])

    var bad_counts: List[Int] = [0, -1]
    for r in range(len(bad_counts)):
        with assert_raises(contains="InvalidParameterError"):
            _ = BaggingClassifier[TreeC](TreeC(), n_estimators=bad_counts[r])

    # OOB needs bootstrap.
    with assert_raises(contains="InvalidParameterError"):
        _ = BaggingClassifier[TreeC](TreeC(), bootstrap=False, oob_score=True)

    # Post-construction parameter mutation is caught in fit() without losing prior fit.
    var data = _rare_class_data()
    var clf = BaggingClassifier[TreeC](TreeC(), n_estimators=3, random_state=4)
    clf.fit(data[0], data[1])
    clf.n_estimators = 0
    with assert_raises(contains="InvalidParameterError"):
        clf.fit(data[0], data[1])
    clf.n_estimators = 3
    assert_true(clf.is_fitted)
    assert_equal(len(clf.estimators_), 3)


def test_regressor_invalid_hyperparameters_raise() raises:
    var bad_ratios: List[Float64] = [
        0.0,
        -0.5,
        1.5,
        nan[F64](),
        inf[F64](),
        -inf[F64](),
    ]
    for r in range(len(bad_ratios)):
        with assert_raises(contains="InvalidParameterError"):
            _ = BaggingRegressor[TreeR](TreeR(), max_features=bad_ratios[r])
        with assert_raises(contains="InvalidParameterError"):
            _ = BaggingRegressor[TreeR](TreeR(), max_samples=bad_ratios[r])

    var bad_counts: List[Int] = [0, -1]
    for r in range(len(bad_counts)):
        with assert_raises(contains="InvalidParameterError"):
            _ = BaggingRegressor[TreeR](TreeR(), n_estimators=bad_counts[r])

    # OOB needs bootstrap.
    with assert_raises(contains="InvalidParameterError"):
        _ = BaggingRegressor[TreeR](TreeR(), bootstrap=False, oob_score=True)

    # n_draw = Int(0.19 * 5) = 0 < 1 is rejected at fit.
    var X5 = Matrix[F64](5, 1, 0.0)
    var y5: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0]
    var small = BaggingRegressor[TreeR](TreeR(), max_samples=0.19)
    with assert_raises(contains="InvalidParameterError"):
        small.fit(X5, y5)
    assert_false(small.is_fitted)


def test_classifier_unfitted_dimension_and_input_errors() raises:
    var data = _rare_class_data()
    var clf = BaggingClassifier[TreeC](TreeC(), n_estimators=2)
    assert_false(clf.is_fitted)

    with assert_raises(contains="BaggingClassifier"):
        _ = clf.predict(data[0])
    with assert_raises(contains="NotFittedError"):
        _ = clf.predict_proba(data[0])

    # X / y length mismatch, empty X, and NaN in y at fit.
    var y_short: List[Scalar[DType.int32]] = [0, 1]
    with assert_raises(contains="DimensionMismatchError"):
        clf.fit(data[0], y_short)

    var X_empty = Matrix[F64](0, 4, 0.0)
    var y_empty = List[Scalar[DType.int32]]()
    with assert_raises(contains="DimensionMismatchError"):
        clf.fit(X_empty, y_empty)

    var y_nan = List[Float64](capacity=13)
    for i in range(13):
        y_nan.append(Float64(data[1][i]))
    y_nan[4] = nan[F64]()
    with assert_raises(contains="InvalidParameterError"):
        clf.fit(data[0], y_nan)

    clf.fit(data[0], data[1])
    var X_wide = Matrix[F64](2, 5, 0.0)
    with assert_raises(contains="DimensionMismatchError"):
        _ = clf.predict(X_wide)
    with assert_raises(contains="DimensionMismatchError"):
        _ = clf.predict_proba(X_wide)
    with assert_raises(contains="DimensionMismatchError"):
        _ = clf.predict(X_empty)
    with assert_raises(contains="DimensionMismatchError"):
        _ = clf.predict_proba(X_empty)
    var X_nan = Matrix[F64](2, 4, 0.0)
    X_nan[1, 2] = nan[F64]()
    with assert_raises(contains="InvalidParameterError"):
        _ = clf.predict(X_nan)
    with assert_raises(contains="InvalidParameterError"):
        _ = clf.predict_proba(X_nan)


def test_classifier_ecosystem_integration() raises:
    # Linearly separable 2-class problem (12 samples, 2 features).
    var X = Matrix[F64](12, 2, 0.0)
    var y = List[Scalar[DType.int32]](capacity=12)
    var y_int = List[Int](capacity=12)
    for i in range(12):
        var cls = 1 if i >= 6 else 0
        X[i, 0] = Float64(i) + (10.0 if cls == 1 else 0.0)
        X[i, 1] = Float64((i * 3) % 5)
        y.append(Int32(cls))
        y_int.append(cls)

    var ds = Dataset[F64, DType.int32](X.copy(), y.copy())
    # Exercises implicit E type parameter deduction matching the docstring example.
    var bag = BaggingClassifier(
        TreeC(max_depth=2, random_state=3), n_estimators=5
    )
    ds_fit(bag, ds)
    _assert_lists_equal(ds_predict(bag, ds), y_int)
    var ds_probs = ds_predict_proba(bag, ds)
    assert_equal(ds_probs.rows, 12)
    assert_equal(ds_probs.cols, 2)

    var pipe = PipelineClassifier[StandardScaler[F64], BaggingClassifier[NB]](
        StandardScaler[F64](),
        BaggingClassifier[NB](NB(), n_estimators=4, random_state=3),
    )
    pipe.fit(X, y)
    _assert_lists_equal(pipe.predict(X), y_int)

    var scores = cross_val_score(
        BaggingClassifier[NB](NB(), n_estimators=4, random_state=3),
        X,
        y,
        cv=3,
    )
    assert_equal(len(scores), 3)
    for k in range(3):
        assert_almost_equal(scores[k], 1.0, atol=1e-12)


def test_regressor_unfitted_dimension_and_input_errors() raises:
    var rdata = _reg_data()
    var reg = BaggingRegressor[TreeR](TreeR(), n_estimators=2)

    with assert_raises(contains="BaggingRegressor"):
        _ = reg.predict(rdata[0])

    # Non-finite X and y, empty X, and length mismatch at fit.
    var X_inf = rdata[0].copy()
    X_inf[4, 1] = inf[F64]()
    with assert_raises(contains="InvalidParameterError"):
        reg.fit(X_inf, rdata[1])

    var y_nan = rdata[1].copy()
    y_nan[3] = nan[F64]()
    with assert_raises(contains="InvalidParameterError"):
        reg.fit(rdata[0], y_nan)

    var y_short: List[Float64] = [1.0, 2.0]
    with assert_raises(contains="DimensionMismatchError"):
        reg.fit(rdata[0], y_short)

    var X_empty = Matrix[F64](0, 3, 0.0)
    var y_empty = List[Float64]()
    with assert_raises(contains="DimensionMismatchError"):
        reg.fit(X_empty, y_empty)

    reg.fit(rdata[0], rdata[1])
    var X_wide = Matrix[F64](2, 5, 0.0)
    with assert_raises(contains="DimensionMismatchError"):
        _ = reg.predict(X_wide)

    var X_pred_nan = rdata[0].copy()
    X_pred_nan[0, 0] = nan[F64]()
    with assert_raises(contains="InvalidParameterError"):
        _ = reg.predict(X_pred_nan)

    with assert_raises(contains="DimensionMismatchError"):
        _ = reg.predict(X_empty)


def test_regressor_ecosystem_integration() raises:
    var data = _linear_data(20, 0.0)
    var ds = Dataset[F64, F64](data[0].copy(), data[1].copy())
    var bag = BaggingRegressor[LinReg](LinReg(), n_estimators=5, random_state=3)
    ds_fit(bag, ds)
    var ds_preds = ds_predict(bag, ds)
    assert_equal(len(ds_preds), 20)
    for i in range(20):
        assert_almost_equal(ds_preds[i], data[1][i], atol=1e-8)

    var pipe = PipelineRegressor[StandardScaler[F64], BaggingRegressor[LinReg]](
        StandardScaler[F64](),
        BaggingRegressor[LinReg](LinReg(), n_estimators=5, random_state=3),
    )
    pipe.fit(data[0], data[1])
    var pipe_preds = pipe.predict(data[0])
    for i in range(20):
        assert_almost_equal(pipe_preds[i], data[1][i], atol=1e-8)

    var scores = cross_val_score(
        BaggingRegressor[LinReg](LinReg(), n_estimators=4, random_state=3),
        data[0],
        data[1],
        cv=4,
    )
    assert_equal(len(scores), 4)
    for k in range(4):
        assert_almost_equal(scores[k], 1.0, atol=1e-6)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
