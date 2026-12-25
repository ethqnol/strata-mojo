from std.testing import (
    TestSuite,
    assert_equal,
    assert_almost_equal,
    assert_raises,
    assert_false,
)
from strata import (
    Matrix,
    Classifier,
    VotingClassifier,
    VotingRegressor,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    dumps,
    loads,
    Dataset,
    PipelineClassifier,
    StandardScaler,
)
from strata.base import fit
from std.math import nan, inf


@fieldwise_init
struct Fixed(Classifier):
    var positive: Float64

    def fit[
        feat_dtype: DType, target_dtype: DType
    ](mut self, X: Matrix[feat_dtype], y: List[Scalar[target_dtype]]) raises:
        if self.positive < 0:
            raise Error("member failure")
        assert_equal(Int(y[0]), 1)

    def predict[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> List[Int]:
        return List[Int](length=X.rows, fill=Int(self.positive > 0.5))

    def predict_proba[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> Matrix[feat_dtype]:
        var result = Matrix[feat_dtype](X.rows, 2, 0)
        for r in range(X.rows):
            result[r, 1] = Scalar[feat_dtype](self.positive)
            result[r, 0] = Scalar[feat_dtype](1 - self.positive)
        return result^


def test_voting_modes_and_atomic_refit() raises:
    var model = VotingClassifier((Fixed(0.51), Fixed(0.51), Fixed(0.01)))
    var X = Matrix[DType.float64](2, 1, 0)
    var y: List[Int64] = [9, -4]
    model.fit(X, y)
    assert_equal(model.predict(X)[0], 9)
    with assert_raises(contains="soft voting"):
        _ = model.predict_proba(X)
    model.voting = "soft"
    assert_equal(model.predict(X.cast[DType.int32]())[0], -4)
    assert_almost_equal(model.predict_proba(X)[0, 1], 1.03 / 3)
    var clone = model.copy()
    model.estimators[1].positive = -1
    with assert_raises(contains="member failure"):
        var new_y: List[Int64] = [100, -100]
        model.fit(X, new_y)
    assert_equal(model.predict(X)[0], -4)
    assert_equal(clone.estimators[1].positive, 0.51)
    model.voting = "hard"
    model.weights = [1e308, 0, 1e308]
    assert_equal(model.predict(X)[0], -4)


def test_voting_validation() raises:
    var model = VotingClassifier((Fixed(0.7),))
    var X = Matrix[DType.float32](2, 1, 0)
    var y: List[Int64] = [9, -4]
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    for bad in [
        Float64(-1),
        Float64(0),
        nan[DType.float64](),
        inf[DType.float64](),
    ]:
        model.weights = [bad]
        with assert_raises(contains="weights"):
            model.fit(X, y)
    model.weights = []
    with assert_raises(contains="weights"):
        model.fit(X, y)
    model.weights = [1]
    with assert_raises(contains="integral"):
        var fractional: List[Float64] = [0.5, 1]
        model.fit(X, fractional)
    model.voting = "invalid"
    with assert_raises(contains="voting"):
        model.fit(X, y)


def test_classifier_persistence_and_pipeline() raises:
    var model = VotingClassifier(
        (DecisionTreeClassifier(), DecisionTreeClassifier(max_depth=1)),
        voting="soft",
    )
    var X = Matrix[DType.float32](2, 1, 0)
    X[1, 0] = 1
    var y: List[Int64] = [20, -3]
    var data = Dataset(X.copy(), y.copy())
    fit(model, data)
    var restored = loads[type_of(model)](dumps(model))
    var expected: List[Int] = [20, -3]
    assert_equal(restored.predict(X), expected)
    var pipe = PipelineClassifier(StandardScaler(), restored^)
    pipe.fit(X, y)
    assert_equal(pipe.predict(X), expected)


def test_mixed_member_types() raises:
    var model = VotingClassifier(
        (Fixed(0.8), DecisionTreeClassifier()), voting="soft", weights=[1, 3]
    )
    var X = Matrix[DType.float64](2, 1, 0)
    X[1, 0] = 1
    var y: List[Int64] = [9, -4]
    model.fit(X, y)
    assert_almost_equal(model.predict_proba(X)[1, 1], 0.2)
    assert_equal(model.predict(X)[1], -4)


def test_regressor_mean_and_persistence() raises:
    var model = VotingRegressor(
        (
            DecisionTreeRegressor(max_depth=1),
            DecisionTreeRegressor(max_depth=3),
        ),
        weights=[1, 3],
    )
    var restored = loads[type_of(model)](dumps(model))
    assert_false(restored.is_fitted)
    var X = Matrix[DType.float64](4, 1, 0)
    for i in range(4):
        X[i, 0] = Float64(i)
    var y: List[Float64] = [0, 2, 10, 12]
    restored.fit(X, y)
    var result = loads[type_of(model)](dumps(restored))
    assert_almost_equal(result.predict(X)[0], 0.25)
    with assert_raises(contains="floating features"):
        _ = result.predict(X.cast[DType.int32]())
    var bytes = dumps(result)
    _ = bytes.pop()
    with assert_raises():
        _ = loads[type_of(model)](bytes)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
