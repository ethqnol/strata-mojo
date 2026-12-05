from std.math import nan
from ..core.matrix import Matrix
from ..base.estimator import Classifier, Regressor
from ..utils.validation import (
    check_X_y,
    check_array,
    check_floating_dtype,
    check_is_fitted,
)
from ..utils.random import PRNG
from ..exceptions.errors import (
    DataConversionError,
    DimensionMismatchError,
    InvalidParameterError,
)
from ._bagging import (
    validate_bagging_params,
    resolve_draw_counts,
    draw_indices,
    sorted_copy,
    gather,
    gather_cols,
    in_bag_mask,
    present_classes,
    add_aligned_proba,
    argmax_row,
    r2_from_lists,
)


struct BaggingClassifier[
    E: Classifier,
    compute_dtype: DType = DType.float64,
](Classifier, Copyable, Movable):
    """Bagging ensemble classifier over copies of an arbitrary base classifier.

    Each member is a copy of the unfitted `estimator` template trained on a
    random subset of rows (drawn with or without replacement) restricted to a
    random subset of columns. Class probabilities are averaged across members:

    $$
    P(y = c \\mid x) = \\frac{1}{M} \\sum_{m=1}^{M} P_m(y = c \\mid x_{F_m})
    $$

    where $F_m$ is the column subset of member $m$. A member that never saw
    class $c$ in its sample contributes $0$ for that class.

    Parameters:
        E: Base classifier type; every member is a copy of the template.
        compute_dtype: Computational precision data type. Default DType.float64.

    Args:
        estimator: Unfitted base classifier template. It is copied, never fitted.
        n_estimators: Number of members in the ensemble ($M \\ge 1$). Default 10.
        max_samples: Fraction of rows drawn per member, in $(0, 1]$. Default 1.0.
        max_features: Fraction of columns drawn per member, in $(0, 1]$. Default 1.0.
        bootstrap: Draw rows with replacement. Default True.
        bootstrap_features: Draw columns with replacement. Default False.
        oob_score: Compute the out-of-bag accuracy after fitting (requires
            bootstrap=True). Default False.
        random_state: Seed for the row and column draws. Default 42. Members keep
            the template's own internal seed, so diversity comes from the draws.

    Attributes:
        estimator: Unfitted base classifier template.
        n_features_in_: Number of features seen during fit.
        n_classes_: Number of distinct class labels seen during fit.
        classes_: Sorted unique class labels seen during fit.
        estimators_: Fitted member classifiers, trained on encoded labels $0..K-1$.
        estimators_samples_: Row indices drawn for each member, in draw order.
        estimators_features_: Ascending column indices used by each member.
        estimators_classes_: Ascending encoded classes present in each member's
            sample; column $j$ of a member's probabilities belongs to entry $j$.
        oob_score_: Out-of-bag accuracy, or NaN when oob_score=False or no row
            was left out of any member.
        oob_decision_function_: Out-of-bag class probabilities of shape
            $(N, K)$; rows never left out are NaN. Empty when oob_score=False.
        is_fitted: Boolean flag indicating if estimator has been fitted.

    Examples:
        ```mojo
        from strata.ensemble import BaggingClassifier
        from strata.tree import DecisionTreeClassifier

        var base = DecisionTreeClassifier[DType.float64](max_depth=4)
        var bag = BaggingClassifier(base, n_estimators=25, oob_score=True)
        bag.fit(X_train, y_train)
        var preds = bag.predict(X_test)
        var probs = bag.predict_proba(X_test)
        ```
    """

    var estimator: Self.E
    var n_estimators: Int
    var max_samples: Float64
    var max_features: Float64
    var bootstrap: Bool
    var bootstrap_features: Bool
    var oob_score: Bool
    var random_state: Int

    var is_fitted: Bool
    var n_features_in_: Int
    var n_classes_: Int
    var classes_: List[Int]
    var estimators_: List[Self.E]
    var estimators_samples_: List[List[Int]]
    var estimators_features_: List[List[Int]]
    var estimators_classes_: List[List[Int]]
    var oob_score_: Float64
    var oob_decision_function_: Matrix[Self.compute_dtype]

    def __init__(
        out self,
        estimator: Self.E,
        n_estimators: Int = 10,
        max_samples: Float64 = 1.0,
        max_features: Float64 = 1.0,
        bootstrap: Bool = True,
        bootstrap_features: Bool = False,
        oob_score: Bool = False,
        random_state: Int = 42,
    ) raises:
        """Initializes a BaggingClassifier with validated hyperparameters.

        Args:
            estimator: Unfitted base classifier template.
            n_estimators: Number of members ($\\ge 1$). Default 10.
            max_samples: Fraction of rows drawn per member, in $(0, 1]$. Default 1.0.
            max_features: Fraction of columns drawn per member, in $(0, 1]$. Default 1.0.
            bootstrap: Draw rows with replacement. Default True.
            bootstrap_features: Draw columns with replacement. Default False.
            oob_score: Compute out-of-bag accuracy after fitting. Default False.
            random_state: Seed for the row and column draws. Default 42.

        Raises:
            InvalidParameterError: If n_estimators < 1, max_samples or
                max_features is not a finite value in $(0, 1]$, or oob_score=True
                with bootstrap=False.
        """
        check_floating_dtype[Self.compute_dtype, "BaggingClassifier"]()
        validate_bagging_params(
            n_estimators, max_samples, max_features, bootstrap, oob_score
        )
        self.estimator = estimator.copy()
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score
        self.random_state = random_state
        self.is_fitted = False
        self.n_features_in_ = 0
        self.n_classes_ = 0
        self.classes_ = List[Int]()
        self.estimators_ = List[Self.E]()
        self.estimators_samples_ = List[List[Int]]()
        self.estimators_features_ = List[List[Int]]()
        self.estimators_classes_ = List[List[Int]]()
        self.oob_score_ = nan[DType.float64]()
        self.oob_decision_function_ = Matrix[Self.compute_dtype](0, 0)

    def __init__(out self, *, copy: Self):
        """Creates a deep copy of an existing BaggingClassifier."""
        self.estimator = copy.estimator.copy()
        self.n_estimators = copy.n_estimators
        self.max_samples = copy.max_samples
        self.max_features = copy.max_features
        self.bootstrap = copy.bootstrap
        self.bootstrap_features = copy.bootstrap_features
        self.oob_score = copy.oob_score
        self.random_state = copy.random_state
        self.is_fitted = copy.is_fitted
        self.n_features_in_ = copy.n_features_in_
        self.n_classes_ = copy.n_classes_
        self.classes_ = copy.classes_.copy()
        self.estimators_ = List[Self.E](capacity=len(copy.estimators_))
        for i in range(len(copy.estimators_)):
            self.estimators_.append(copy.estimators_[i].copy())
        self.estimators_samples_ = copy.estimators_samples_.copy()
        self.estimators_features_ = copy.estimators_features_.copy()
        self.estimators_classes_ = copy.estimators_classes_.copy()
        self.oob_score_ = copy.oob_score_
        self.oob_decision_function_ = copy.oob_decision_function_.copy()

    def __init__(out self, *, deinit move: Self):
        """Moves an existing BaggingClassifier."""
        self.estimator = move.estimator^
        self.n_estimators = move.n_estimators
        self.max_samples = move.max_samples
        self.max_features = move.max_features
        self.bootstrap = move.bootstrap
        self.bootstrap_features = move.bootstrap_features
        self.oob_score = move.oob_score
        self.random_state = move.random_state
        self.is_fitted = move.is_fitted
        self.n_features_in_ = move.n_features_in_
        self.n_classes_ = move.n_classes_
        self.classes_ = move.classes_^
        self.estimators_ = move.estimators_^
        self.estimators_samples_ = move.estimators_samples_^
        self.estimators_features_ = move.estimators_features_^
        self.estimators_classes_ = move.estimators_classes_^
        self.oob_score_ = move.oob_score_
        self.oob_decision_function_ = move.oob_decision_function_^

    def copy(self) -> Self:
        """Returns a deep copy of this BaggingClassifier.

        Returns:
            Self: Independent copy including every fitted member.
        """
        return Self(copy=self)

    def fit[
        feat_dtype: DType, target_dtype: DType
    ](mut self, X: Matrix[feat_dtype], y: List[Scalar[target_dtype]]) raises:
        """Fits every member on its own row and column subset of (X, y).

        Labels are encoded to $0..K-1$ before members see them. On failure the
        previously fitted state is left unchanged.

        Args:
            X: Training feature matrix of shape $(N, D)$.
            y: Target class labels of length $N$.

        Raises:
            DimensionMismatchError: If X is empty or len(y) != N.
            InvalidParameterError: If X or y contains NaN/Inf, y has fractional
                floating-point labels, a hyperparameter is invalid, or
                max_samples draws fewer than one row.
        """
        check_X_y(X, y)
        var n_samples = X.rows
        comptime if target_dtype.is_floating_point():
            for i in range(n_samples):
                var fval = Float64(y[i])
                var ival = Int(fval)
                if Float64(ival) != fval:
                    raise InvalidParameterError.error(
                        "y",
                        "Class labels must be integer-valued, got fractional"
                        " label "
                        + String(fval),
                    )
        validate_bagging_params(
            self.n_estimators,
            self.max_samples,
            self.max_features,
            self.bootstrap,
            self.oob_score,
        )
        var n_features = X.cols
        var counts = resolve_draw_counts(
            n_samples, n_features, self.max_samples, self.max_features
        )
        var n_draw = counts[0]
        var n_feat = counts[1]

        # Sorted unique labels, then encode each label by its rank.
        var sorted_y = List[Int](capacity=n_samples)
        for i in range(n_samples):
            sorted_y.append(Int(y[i]))
        sort(sorted_y)
        var classes = List[Int]()
        classes.append(sorted_y[0])
        for i in range(1, n_samples):
            if sorted_y[i] != sorted_y[i - 1]:
                classes.append(sorted_y[i])
        var n_classes = len(classes)

        var y_enc = List[Int](capacity=n_samples)
        for i in range(n_samples):
            var label = Int(y[i])
            var lo = 0
            var hi = n_classes - 1
            while lo < hi:
                var mid = lo + (hi - lo) // 2
                if classes[mid] < label:
                    lo = mid + 1
                else:
                    hi = mid
            y_enc.append(lo)

        var X_c = X.cast[Self.compute_dtype]()
        var master = PRNG(self.random_state)

        var members = List[Self.E](capacity=self.n_estimators)
        var samples_all = List[List[Int]](capacity=self.n_estimators)
        var features_all = List[List[Int]](capacity=self.n_estimators)
        var classes_all = List[List[Int]](capacity=self.n_estimators)

        var oob_sum = Matrix[DType.float64](0, 0)
        var oob_counts = List[Int]()
        if self.oob_score:
            oob_sum = Matrix[DType.float64](n_samples, n_classes, 0.0)
            for _ in range(n_samples):
                oob_counts.append(0)

        for _ in range(self.n_estimators):
            var rng = PRNG(Int(master.next_u64() % UInt64(2147483647)))
            var samples = draw_indices(n_samples, n_draw, self.bootstrap, rng)
            var features = draw_indices(
                n_features, n_feat, self.bootstrap_features, rng
            )
            if self.bootstrap_features:
                features = sorted_copy(features)

            var X_sub = gather(X_c, samples, features)
            var y_sub = List[Scalar[DType.int64]](capacity=n_draw)
            for i in range(n_draw):
                y_sub.append(Scalar[DType.int64](y_enc[samples[i]]))
            var present = present_classes(y_enc, samples, n_classes)

            var member = self.estimator.copy()
            member.fit[Self.compute_dtype, DType.int64](X_sub, y_sub)

            if self.oob_score:
                var mask = in_bag_mask(n_samples, samples)
                var oob_rows = List[Int]()
                for i in range(n_samples):
                    if not mask[i]:
                        oob_rows.append(i)
                if len(oob_rows) > 0:
                    var X_oob = gather(X_c, oob_rows, features)
                    var proba = member.predict_proba[Self.compute_dtype](X_oob)
                    add_aligned_proba(oob_sum, proba, present, oob_rows)
                    for r in range(len(oob_rows)):
                        oob_counts[oob_rows[r]] += 1

            members.append(member^)
            samples_all.append(samples^)
            features_all.append(features^)
            classes_all.append(present^)

        var oob_score_val = nan[DType.float64]()
        var oob_decision = Matrix[Self.compute_dtype](0, 0)
        if self.oob_score:
            oob_decision = Matrix[Self.compute_dtype](n_samples, n_classes)
            var correct = 0
            var covered = 0
            for i in range(n_samples):
                if oob_counts[i] == 0:
                    for c in range(n_classes):
                        oob_decision[i, c] = nan[Self.compute_dtype]()
                    continue
                var cnt = Float64(oob_counts[i])
                for c in range(n_classes):
                    oob_sum[i, c] = oob_sum[i, c] / cnt
                    oob_decision[i, c] = Scalar[Self.compute_dtype](
                        oob_sum[i, c]
                    )
                covered += 1
                if argmax_row(oob_sum, i) == y_enc[i]:
                    correct += 1
            if covered > 0:
                oob_score_val = Float64(correct) / Float64(covered)

        # Commit atomically.
        self.n_features_in_ = n_features
        self.n_classes_ = n_classes
        self.classes_ = classes^
        self.estimators_ = members^
        self.estimators_samples_ = samples_all^
        self.estimators_features_ = features_all^
        self.estimators_classes_ = classes_all^
        self.oob_score_ = oob_score_val
        self.oob_decision_function_ = oob_decision^
        self.is_fitted = True

    def _mean_proba[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype], caller: String) raises -> Matrix[
        DType.float64
    ]:
        """Returns the member-averaged, class-aligned probabilities in Float64.
        """
        check_is_fitted("BaggingClassifier", self.is_fitted)
        check_array(X)
        if X.cols != self.n_features_in_:
            raise DimensionMismatchError.error(
                String(self.n_features_in_) + " features",
                String(X.cols) + " features",
                caller,
            )
        var n_rows = X.rows
        var X_c = X.cast[Self.compute_dtype]()
        var rows = List[Int](capacity=n_rows)
        for i in range(n_rows):
            rows.append(i)
        var acc = Matrix[DType.float64](n_rows, self.n_classes_, 0.0)
        for m in range(len(self.estimators_)):
            var X_sub = gather_cols(X_c, self.estimators_features_[m])
            var proba = self.estimators_[m].predict_proba[Self.compute_dtype](
                X_sub
            )
            add_aligned_proba(acc, proba, self.estimators_classes_[m], rows)
        var n_members = Float64(len(self.estimators_))
        for i in range(len(acc.data)):
            acc.data[i] = acc.data[i] / n_members
        return acc^

    def predict_proba[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> Matrix[feat_dtype]:
        """Averages the members' class probabilities over all $K$ classes.

        Args:
            X: Feature matrix of shape $(N, D)$.

        Returns:
            Matrix[feat_dtype]: Probabilities of shape $(N, K)$ with columns in
                `classes_` order; each row sums to 1.

        Raises:
            DataConversionError: If `feat_dtype` is not a floating-point type.
            NotFittedError: If called before fit.
            DimensionMismatchError: If X is empty or has the wrong column count.
            InvalidParameterError: If X contains NaN/Inf.
        """
        comptime if not feat_dtype.is_floating_point():
            raise DataConversionError.error(
                "predict_proba requires a floating-point Matrix input to store"
                " probabilities; cast X to Float64 or Float32 first."
            )
        var acc = self._mean_proba(X, "predict_proba")
        return acc.cast[feat_dtype]()

    def predict[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> List[Int]:
        """Predicts the class with the highest averaged probability.

        Ties go to the smallest label.

        Args:
            X: Feature matrix of shape $(N, D)$.

        Returns:
            List[Int]: Predicted labels taken from `classes_`.

        Raises:
            NotFittedError: If called before fit.
            DimensionMismatchError: If X is empty or has the wrong column count.
            InvalidParameterError: If X contains NaN/Inf.
        """
        var acc = self._mean_proba(X, "predict")
        var preds = List[Int](capacity=acc.rows)
        for r in range(acc.rows):
            preds.append(self.classes_[argmax_row(acc, r)])
        return preds^


struct BaggingRegressor[
    E: Regressor,
    compute_dtype: DType = DType.float64,
](Copyable, Movable, Regressor):
    """Bagging ensemble regressor over copies of an arbitrary base regressor.

    Each member is a copy of the unfitted `estimator` template trained on a
    random subset of rows (drawn with or without replacement) restricted to a
    random subset of columns. Predictions are the member mean:

    $$
    \\hat{y}(x) = \\frac{1}{M} \\sum_{m=1}^{M} f_m(x_{F_m})
    $$

    where $F_m$ is the column subset of member $m$.

    Parameters:
        E: Base regressor type; every member is a copy of the template.
        compute_dtype: Computational precision data type. Default DType.float64.

    Args:
        estimator: Unfitted base regressor template. It is copied, never fitted.
        n_estimators: Number of members in the ensemble ($M \\ge 1$). Default 10.
        max_samples: Fraction of rows drawn per member, in $(0, 1]$. Default 1.0.
        max_features: Fraction of columns drawn per member, in $(0, 1]$. Default 1.0.
        bootstrap: Draw rows with replacement. Default True.
        bootstrap_features: Draw columns with replacement. Default False.
        oob_score: Compute the out-of-bag $R^2$ after fitting (requires
            bootstrap=True). Default False.
        random_state: Seed for the row and column draws. Default 42. Members keep
            the template's own internal seed, so diversity comes from the draws.

    Attributes:
        estimator: Unfitted base regressor template.
        n_features_in_: Number of features seen during fit.
        estimators_: Fitted member regressors.
        estimators_samples_: Row indices drawn for each member, in draw order.
        estimators_features_: Ascending column indices used by each member.
        oob_score_: Out-of-bag $R^2$, or NaN when oob_score=False or fewer than
            two rows were left out of at least one member.
        oob_prediction_: Out-of-bag predictions of length $N$; rows never left
            out are NaN. Empty when oob_score=False.
        is_fitted: Boolean flag indicating if estimator has been fitted.

    Examples:
        ```mojo
        from strata.ensemble import BaggingRegressor
        from strata.tree import DecisionTreeRegressor

        var base = DecisionTreeRegressor[DType.float64](max_depth=6)
        var bag = BaggingRegressor(base, n_estimators=25, oob_score=True)
        bag.fit(X_train, y_train)
        var preds = bag.predict(X_test)
        ```
    """

    var estimator: Self.E
    var n_estimators: Int
    var max_samples: Float64
    var max_features: Float64
    var bootstrap: Bool
    var bootstrap_features: Bool
    var oob_score: Bool
    var random_state: Int

    var is_fitted: Bool
    var n_features_in_: Int
    var estimators_: List[Self.E]
    var estimators_samples_: List[List[Int]]
    var estimators_features_: List[List[Int]]
    var oob_score_: Float64
    var oob_prediction_: List[Float64]

    def __init__(
        out self,
        estimator: Self.E,
        n_estimators: Int = 10,
        max_samples: Float64 = 1.0,
        max_features: Float64 = 1.0,
        bootstrap: Bool = True,
        bootstrap_features: Bool = False,
        oob_score: Bool = False,
        random_state: Int = 42,
    ) raises:
        """Initializes a BaggingRegressor with validated hyperparameters.

        Args:
            estimator: Unfitted base regressor template.
            n_estimators: Number of members ($\\ge 1$). Default 10.
            max_samples: Fraction of rows drawn per member, in $(0, 1]$. Default 1.0.
            max_features: Fraction of columns drawn per member, in $(0, 1]$. Default 1.0.
            bootstrap: Draw rows with replacement. Default True.
            bootstrap_features: Draw columns with replacement. Default False.
            oob_score: Compute out-of-bag $R^2$ after fitting. Default False.
            random_state: Seed for the row and column draws. Default 42.

        Raises:
            InvalidParameterError: If n_estimators < 1, max_samples or
                max_features is not a finite value in $(0, 1]$, or oob_score=True
                with bootstrap=False.
        """
        check_floating_dtype[Self.compute_dtype, "BaggingRegressor"]()
        validate_bagging_params(
            n_estimators, max_samples, max_features, bootstrap, oob_score
        )
        self.estimator = estimator.copy()
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score
        self.random_state = random_state
        self.is_fitted = False
        self.n_features_in_ = 0
        self.estimators_ = List[Self.E]()
        self.estimators_samples_ = List[List[Int]]()
        self.estimators_features_ = List[List[Int]]()
        self.oob_score_ = nan[DType.float64]()
        self.oob_prediction_ = List[Float64]()

    def __init__(out self, *, copy: Self):
        """Creates a deep copy of an existing BaggingRegressor."""
        self.estimator = copy.estimator.copy()
        self.n_estimators = copy.n_estimators
        self.max_samples = copy.max_samples
        self.max_features = copy.max_features
        self.bootstrap = copy.bootstrap
        self.bootstrap_features = copy.bootstrap_features
        self.oob_score = copy.oob_score
        self.random_state = copy.random_state
        self.is_fitted = copy.is_fitted
        self.n_features_in_ = copy.n_features_in_
        self.estimators_ = List[Self.E](capacity=len(copy.estimators_))
        for i in range(len(copy.estimators_)):
            self.estimators_.append(copy.estimators_[i].copy())
        self.estimators_samples_ = copy.estimators_samples_.copy()
        self.estimators_features_ = copy.estimators_features_.copy()
        self.oob_score_ = copy.oob_score_
        self.oob_prediction_ = copy.oob_prediction_.copy()

    def __init__(out self, *, deinit move: Self):
        """Moves an existing BaggingRegressor."""
        self.estimator = move.estimator^
        self.n_estimators = move.n_estimators
        self.max_samples = move.max_samples
        self.max_features = move.max_features
        self.bootstrap = move.bootstrap
        self.bootstrap_features = move.bootstrap_features
        self.oob_score = move.oob_score
        self.random_state = move.random_state
        self.is_fitted = move.is_fitted
        self.n_features_in_ = move.n_features_in_
        self.estimators_ = move.estimators_^
        self.estimators_samples_ = move.estimators_samples_^
        self.estimators_features_ = move.estimators_features_^
        self.oob_score_ = move.oob_score_
        self.oob_prediction_ = move.oob_prediction_^

    def copy(self) -> Self:
        """Returns a deep copy of this BaggingRegressor.

        Returns:
            Self: Independent copy including every fitted member.
        """
        return Self(copy=self)

    def fit[
        feat_dtype: DType, target_dtype: DType
    ](mut self, X: Matrix[feat_dtype], y: List[Scalar[target_dtype]]) raises:
        """Fits every member on its own row and column subset of (X, y).

        On failure the previously fitted state is left unchanged.

        Args:
            X: Training feature matrix of shape $(N, D)$.
            y: Target values of length $N$.

        Raises:
            DimensionMismatchError: If X is empty or len(y) != N.
            InvalidParameterError: If X or y contains NaN/Inf, a hyperparameter
                is invalid, or max_samples draws fewer than one row.
        """
        check_X_y(X, y)
        validate_bagging_params(
            self.n_estimators,
            self.max_samples,
            self.max_features,
            self.bootstrap,
            self.oob_score,
        )
        var n_samples = X.rows
        var n_features = X.cols
        var counts = resolve_draw_counts(
            n_samples, n_features, self.max_samples, self.max_features
        )
        var n_draw = counts[0]
        var n_feat = counts[1]

        var X_c = X.cast[Self.compute_dtype]()
        var master = PRNG(self.random_state)

        var members = List[Self.E](capacity=self.n_estimators)
        var samples_all = List[List[Int]](capacity=self.n_estimators)
        var features_all = List[List[Int]](capacity=self.n_estimators)

        var oob_sum = List[Float64]()
        var oob_counts = List[Int]()
        if self.oob_score:
            for _ in range(n_samples):
                oob_sum.append(0.0)
                oob_counts.append(0)

        for _ in range(self.n_estimators):
            var rng = PRNG(Int(master.next_u64() % UInt64(2147483647)))
            var samples = draw_indices(n_samples, n_draw, self.bootstrap, rng)
            var features = draw_indices(
                n_features, n_feat, self.bootstrap_features, rng
            )
            if self.bootstrap_features:
                features = sorted_copy(features)

            var X_sub = gather(X_c, samples, features)
            var y_sub = List[Scalar[target_dtype]](capacity=n_draw)
            for i in range(n_draw):
                y_sub.append(y[samples[i]])

            var member = self.estimator.copy()
            member.fit[Self.compute_dtype, target_dtype](X_sub, y_sub)

            if self.oob_score:
                var mask = in_bag_mask(n_samples, samples)
                var oob_rows = List[Int]()
                for i in range(n_samples):
                    if not mask[i]:
                        oob_rows.append(i)
                if len(oob_rows) > 0:
                    var X_oob = gather(X_c, oob_rows, features)
                    var preds = member.predict[Self.compute_dtype](X_oob)
                    if len(preds) != len(oob_rows):
                        raise DimensionMismatchError.error(
                            String(len(oob_rows)) + " predictions",
                            String(len(preds)) + " predictions",
                            "BaggingRegressor out-of-bag",
                        )
                    for r in range(len(oob_rows)):
                        oob_sum[oob_rows[r]] += Float64(preds[r])
                        oob_counts[oob_rows[r]] += 1

            members.append(member^)
            samples_all.append(samples^)
            features_all.append(features^)

        var oob_score_val = nan[DType.float64]()
        var oob_pred = List[Float64]()
        if self.oob_score:
            var y_cov = List[Float64]()
            var p_cov = List[Float64]()
            for i in range(n_samples):
                if oob_counts[i] == 0:
                    oob_pred.append(nan[DType.float64]())
                    continue
                var p = oob_sum[i] / Float64(oob_counts[i])
                oob_pred.append(p)
                y_cov.append(Float64(y[i]))
                p_cov.append(p)
            if len(y_cov) >= 2:
                oob_score_val = r2_from_lists(y_cov, p_cov)

        # Commit atomically.
        self.n_features_in_ = n_features
        self.estimators_ = members^
        self.estimators_samples_ = samples_all^
        self.estimators_features_ = features_all^
        self.oob_score_ = oob_score_val
        self.oob_prediction_ = oob_pred^
        self.is_fitted = True

    def predict[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> List[Scalar[feat_dtype]]:
        """Predicts targets as the mean of the member predictions.

        Args:
            X: Feature matrix of shape $(N, D)$.

        Returns:
            List[Scalar[feat_dtype]]: Predicted targets of length $N$.

        Raises:
            NotFittedError: If called before fit.
            DimensionMismatchError: If X is empty or has the wrong column count.
            InvalidParameterError: If X contains NaN/Inf.
        """
        check_is_fitted("BaggingRegressor", self.is_fitted)
        check_array(X)
        if X.cols != self.n_features_in_:
            raise DimensionMismatchError.error(
                String(self.n_features_in_) + " features",
                String(X.cols) + " features",
                "predict",
            )
        var n_rows = X.rows
        var X_c = X.cast[Self.compute_dtype]()
        var sums = List[Float64](capacity=n_rows)
        for _ in range(n_rows):
            sums.append(0.0)
        for m in range(len(self.estimators_)):
            var X_sub = gather_cols(X_c, self.estimators_features_[m])
            var preds = self.estimators_[m].predict[Self.compute_dtype](X_sub)
            if len(preds) != n_rows:
                raise DimensionMismatchError.error(
                    String(n_rows) + " predictions",
                    String(len(preds)) + " predictions",
                    "BaggingRegressor member predict",
                )
            for i in range(n_rows):
                sums[i] += Float64(preds[i])
        var n_members = Float64(len(self.estimators_))
        var out = List[Scalar[feat_dtype]](capacity=n_rows)
        for i in range(n_rows):
            out.append((sums[i] / n_members).cast[feat_dtype]())
        return out^
