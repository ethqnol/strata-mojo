from std.math import nan, inf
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
    DecisionTreeRegressor,
    LinearRegression,
)
from strata.ensemble import BaggingRegressor

comptime F64 = DType.float64
comptime TreeR = DecisionTreeRegressor[F64]
comptime LinReg = LinearRegression[F64]


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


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


def _member_pred(
    bag: BaggingRegressor[TreeR], m: Int, X: Matrix[F64]
) raises -> List[Float64]:
    var Xs = X.select_columns(bag.estimators_features_[m])
    return bag.estimators_[m].predict(Xs)


# ---------------------------------------------------------------------------
# Parity with the base estimator when nothing is resampled
# ---------------------------------------------------------------------------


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
# Errors
# ---------------------------------------------------------------------------


def test_regressor_invalid_hyperparameters_raise() raises:
    var rdata = _reg_data()

    var bad_ratios: List[Float64] = [
        0.0,
        -0.5,
        1.5,
        nan[F64](),
        inf[F64](),
    ]
    for r in range(len(bad_ratios)):
        with assert_raises(contains="InvalidParameterError"):
            var b = BaggingRegressor[TreeR](TreeR(), max_features=bad_ratios[r])
            b.fit(rdata[0], rdata[1])

    var bad_counts: List[Int] = [0, -1]
    for r in range(len(bad_counts)):
        with assert_raises(contains="InvalidParameterError"):
            var b = BaggingRegressor[TreeR](TreeR(), n_estimators=bad_counts[r])
            b.fit(rdata[0], rdata[1])

    # OOB needs bootstrap.
    with assert_raises(contains="InvalidParameterError"):
        var b = BaggingRegressor[TreeR](
            TreeR(), bootstrap=False, oob_score=True
        )
        b.fit(rdata[0], rdata[1])

    # n_draw = Int(0.19 * 5) = 0 < 1 is rejected at fit.
    var X5 = Matrix[F64](5, 1, 0.0)
    var y5: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0]
    var small = BaggingRegressor[TreeR](TreeR(), max_samples=0.19)
    with assert_raises(contains="InvalidParameterError"):
        small.fit(X5, y5)
    assert_false(small.is_fitted)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
