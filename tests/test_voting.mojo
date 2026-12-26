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
    Regressor,
    VotingClassifier,
    VotingRegressor,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GaussianNB,
    BufferWriter,
    dumps,
    loads,
    Dataset,
    PipelineClassifier,
    PipelineRegressor,
    StandardScaler,
)
from strata.base import fit, predict as ds_predict
from strata.io import write_header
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
    for bad in [
        Float64(-1),
        Float64(0),
        nan[DType.float64](),
        inf[DType.float64](),
    ]:
        with assert_raises(contains="weights"):
            _ = VotingClassifier((Fixed(0.7),), weights=[bad])
        with assert_raises(contains="weights"):
            _ = VotingRegressor((DecisionTreeRegressor(),), weights=[bad])
    with assert_raises(contains="weights"):
        _ = VotingClassifier((Fixed(0.7),), weights=[])
    with assert_raises(contains="weights"):
        _ = VotingRegressor((DecisionTreeRegressor(),), weights=[1.0, 2.0])
    with assert_raises(contains="voting"):
        _ = VotingClassifier((Fixed(0.7),), voting="invalid")

    var model = VotingClassifier((Fixed(0.7),))
    var X = Matrix[DType.float32](2, 1, 0)
    var y: List[Int64] = [9, -4]
    with assert_raises(contains="NotFittedError"):
        _ = model.predict(X)
    with assert_raises(contains="NotFittedError"):
        _ = model.predict_proba(X)
    model.weights = [-1.0]
    with assert_raises(contains="weights"):
        model.fit(X, y)
    model.weights = [1]
    with assert_raises(contains="integral"):
        var fractional: List[Float64] = [0.5, 1]
        model.fit(X, fractional)
    with assert_raises(contains="outside Int range"):
        var huge: List[Float64] = [1e20, 0.0]
        model.fit(X, huge)
    with assert_raises(contains="outside Int range"):
        var u64: List[UInt64] = [UInt64(0x8000000000000000), UInt64(1)]
        model.fit(X, u64)
    model.voting = "invalid"
    with assert_raises(contains="voting"):
        model.fit(X, y)

    # NaN/Inf, empty X, dimension mismatch, and integer predict_proba
    var valid = VotingClassifier((Fixed(0.7),), voting="soft")
    var X_nan = Matrix[DType.float64](2, 1, 0.0)
    X_nan[0, 0] = nan[DType.float64]()
    with assert_raises(contains="NaN"):
        valid.fit(X_nan, y)
    var X_empty = Matrix[DType.float64](0, 1, 0.0)
    var y_empty = List[Int64]()
    with assert_raises():
        valid.fit(X_empty, y_empty)

    valid.fit(X, y)
    var X_wrong_cols = Matrix[DType.float32](2, 2, 0)
    with assert_raises(contains="DimensionMismatchError"):
        _ = valid.predict(X_wrong_cols)
    with assert_raises(contains="DimensionMismatchError"):
        _ = valid.predict_proba(X_wrong_cols)
    with assert_raises(contains="floating features"):
        _ = valid.predict_proba(X.cast[DType.int32]())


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


@fieldwise_init
struct StubMultiClassifier(Classifier):
    var pred_label: Int
    var p0: Float64
    var p1: Float64
    var p2: Float64
    var bad_cols: Int

    def fit[
        feat_dtype: DType, target_dtype: DType
    ](mut self, X: Matrix[feat_dtype], y: List[Scalar[target_dtype]]) raises:
        pass

    def predict[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> List[Int]:
        return List[Int](length=X.rows, fill=self.pred_label)

    def predict_proba[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> Matrix[feat_dtype]:
        var cols = self.bad_cols if self.bad_cols > 0 else 3
        var out = Matrix[feat_dtype](X.rows, cols, 0)
        for r in range(X.rows):
            if cols >= 1:
                out[r, 0] = Scalar[feat_dtype](self.p0)
            if cols >= 2:
                out[r, 1] = Scalar[feat_dtype](self.p1)
            if cols >= 3:
                out[r, 2] = Scalar[feat_dtype](self.p2)
        return out^


@fieldwise_init
struct StubRegressor(Regressor):
    var value: Float64
    var fail_fit: Bool

    def fit[
        feat_dtype: DType, target_dtype: DType
    ](mut self, X: Matrix[feat_dtype], y: List[Scalar[target_dtype]]) raises:
        if self.fail_fit:
            raise Error("regressor member failure")

    def predict[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> List[Scalar[feat_dtype]]:
        return List[Scalar[feat_dtype]](
            length=X.rows, fill=Scalar[feat_dtype](self.value)
        )


def test_multiclass_ties_and_member_guards() raises:
    # Unsorted negative/positive 3-class labels -> classes_ == [-10, 5, 42]
    var X = Matrix[DType.float64](3, 1, 0.0)
    X[1, 0] = 1.0
    X[2, 0] = 2.0
    var y: List[Int64] = [42, -10, 5]

    # Equal-weight hard tie between class 0 (-10) and class 2 (42) -> smallest (-10)
    var m_hard = VotingClassifier(
        (
            StubMultiClassifier(2, 0.1, 0.1, 0.8, 0),
            StubMultiClassifier(0, 0.7, 0.2, 0.1, 0),
        ),
        voting="hard",
        weights=[1.0, 1.0],
    )
    m_hard.fit(X, y)
    assert_equal(m_hard.classes_[0], -10)
    assert_equal(m_hard.classes_[1], 5)
    assert_equal(m_hard.classes_[2], 42)
    assert_equal(m_hard.predict(X)[0], -10)

    # Soft voting with weights [1, 3]:
    # col 0 = 0.25*0.1 + 0.75*0.2 = 0.175
    # col 1 = 0.25*0.1 + 0.75*0.6 = 0.475 -> class 5
    # col 2 = 0.25*0.8 + 0.75*0.2 = 0.350
    var m_soft = VotingClassifier(
        (
            StubMultiClassifier(2, 0.1, 0.1, 0.8, 0),
            StubMultiClassifier(1, 0.2, 0.6, 0.2, 0),
        ),
        voting="soft",
        weights=[1.0, 3.0],
    )
    m_soft.fit(X, y)
    var probs = m_soft.predict_proba(X)
    assert_almost_equal(probs[0, 0], 0.175)
    assert_almost_equal(probs[0, 1], 0.475)
    assert_almost_equal(probs[0, 2], 0.350)
    assert_almost_equal(probs[0, 0] + probs[0, 1] + probs[0, 2], 1.0)
    assert_equal(m_soft.predict(X)[0], 5)

    # Out-of-range predicted class label
    var bad_label = VotingClassifier(
        (StubMultiClassifier(9, 0.5, 0.5, 0.0, 0),), voting="hard"
    )
    bad_label.fit(X, y)
    with assert_raises(contains="unknown class"):
        _ = bad_label.predict(X)

    # Wrong predict_proba column count
    var bad_shape = VotingClassifier(
        (StubMultiClassifier(0, 0.5, 0.5, 0.0, 2),), voting="soft"
    )
    bad_shape.fit(X, y)
    with assert_raises(contains="DimensionMismatchError"):
        _ = bad_shape.predict_proba(X)

    # Invalid (>1) and NaN member probabilities
    var bad_prob = VotingClassifier(
        (StubMultiClassifier(0, 1.5, 0.0, 0.0, 0),), voting="soft"
    )
    bad_prob.fit(X, y)
    with assert_raises(contains="invalid member probability"):
        _ = bad_prob.predict_proba(X)

    var nan_prob = VotingClassifier(
        (StubMultiClassifier(0, nan[DType.float64](), 0.5, 0.5, 0),),
        voting="soft",
    )
    nan_prob.fit(X, y)
    with assert_raises(contains="invalid member probability"):
        _ = nan_prob.predict_proba(X)


def test_regressor_isolation_float32_pipeline_and_guards() raises:
    var X1 = Matrix[DType.float32](4, 1, 0.0)
    var y1: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    for i in range(4):
        X1[i, 0] = Float32(i)

    # Atomic failing refit and .copy() isolation across refits with different D
    var reg = VotingRegressor[
        StubRegressor, StubRegressor, compute_dtype=DType.float32
    ](
        (StubRegressor(2.0, False), StubRegressor(6.0, False)),
        weights=[1.0, 3.0],
    )
    reg.fit(X1, y1)
    assert_almost_equal(Float64(reg.predict(X1)[0]), 5.0, atol=1e-5)

    var clone = reg.copy()
    reg.estimators[1].fail_fit = True
    var X2 = Matrix[DType.float32](4, 2, 1.0)
    with assert_raises(contains="regressor member failure"):
        reg.fit(X2, y1)
    # Previous fitted state preserved on failing refit
    assert_equal(reg.n_features_in_, 1)
    assert_almost_equal(Float64(reg.predict(X1)[0]), 5.0, atol=1e-5)

    # Clone refit with different feature count does not mutate reg
    clone.estimators[0].value = 10.0
    clone.fit(X2, y1)
    assert_equal(clone.n_features_in_, 2)
    assert_equal(reg.n_features_in_, 1)
    assert_almost_equal(Float64(clone.predict(X2)[0]), 7.0, atol=1e-5)
    assert_almost_equal(Float64(reg.predict(X1)[0]), 5.0, atol=1e-5)

    # Non-finite member prediction raises
    var bad_reg = VotingRegressor((StubRegressor(nan[DType.float64](), False),))
    bad_reg.fit(X1, y1)
    with assert_raises():
        _ = bad_reg.predict(X1)

    # PipelineRegressor and Dataset integration
    var X_d = Matrix[DType.float64](4, 1, 0.0)
    var y_d: List[Float64] = [0.0, 2.0, 10.0, 12.0]
    for i in range(4):
        X_d[i, 0] = Float64(i)
    var ds = Dataset(X_d.copy(), y_d.copy())
    var tree_vote = VotingRegressor(
        (DecisionTreeRegressor(max_depth=1), DecisionTreeRegressor(max_depth=3))
    )
    fit(tree_vote, ds)
    var ds_preds = ds_predict(tree_vote, ds)
    assert_equal(len(ds_preds), 4)
    var pipe = PipelineRegressor(StandardScaler(), tree_vote^)
    pipe.fit(X_d, y_d)
    assert_equal(len(pipe.predict(X_d)), 4)


def test_classifier_unfitted_and_corrupt_serialization() raises:
    var clf = VotingClassifier(
        (DecisionTreeClassifier(max_depth=2), GaussianNB()),
        voting="soft",
        weights=[2.0, 1.0],
    )
    var unfitted = loads[type_of(clf)](dumps(clf))
    assert_false(unfitted.is_fitted)
    assert_equal(unfitted.voting, "soft")
    assert_equal(len(unfitted.classes_), 0)

    # Corrupt buffer: invalid voting mode
    var w_mode = BufferWriter()
    write_header(w_mode, "VotingClassifier")
    w_mode.write_string(String(DType.float64))
    w_mode.write_int(2)
    w_mode.write_float64_list([2.0, 1.0])
    w_mode.write_int(0)
    w_mode.write_bool(False)
    w_mode.write_string("bogus")
    with assert_raises(contains="invalid voting mode"):
        _ = loads[type_of(clf)](w_mode.get_bytes())

    # Corrupt buffer: unsorted classes_
    var w_cls = BufferWriter()
    write_header(w_cls, "VotingClassifier")
    w_cls.write_string(String(DType.float64))
    w_cls.write_int(2)
    w_cls.write_float64_list([2.0, 1.0])
    w_cls.write_int(1)
    w_cls.write_bool(True)
    w_cls.write_string("soft")
    w_cls.write_int_list([5, 2])
    with assert_raises(contains="sorted distinct classes"):
        _ = loads[type_of(clf)](w_cls.get_bytes())

    # Truncated buffer on fitted VotingClassifier
    var X = Matrix[DType.float64](4, 1, 0.0)
    X[2, 0] = 5.0
    X[3, 0] = 6.0
    var y: List[Int64] = [0, 0, 1, 1]
    clf.fit(X, y)
    var bytes = dumps(clf)
    _ = bytes.pop()
    with assert_raises():
        _ = loads[type_of(clf)](bytes)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
