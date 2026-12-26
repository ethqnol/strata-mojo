from ..base import Classifier, Regressor
from ..core import Matrix
from ..exceptions import (
    InvalidParameterError,
    DataConversionError,
    DimensionMismatchError,
)
from ..io import (
    Serializable,
    BufferReader,
    BufferWriter,
    check_header,
    write_header,
)
from ..utils import (
    check_is_fitted,
    check_X_y,
    check_consistent_length,
    check_finite,
    check_floating_dtype,
)
from ._bagging import argmax_row
from ._voting import (
    normalized_weights,
    check_predict,
    encode_targets,
    read_count,
    MemberReader,
)


struct VotingRegressor[
    *Members: Regressor, compute_dtype: DType = DType.float64
](
    Copyable,
    Movable,
    Regressor,
    Serializable where Members.all_conforms_to[Serializable](),
):
    """Average predictions from a tuple of regression estimators.

    Parameters:
        Members: Concrete member estimator types, in voting order.
        compute_dtype: Floating feature dtype used for member inference.

    Attributes:
        estimators: Owned prototypes used for each fit.
        weights: Nonnegative voting weights in member order.
        estimators_: Fitted copies of the prototypes.
        n_features_in_: Feature count established during fit.
        is_fitted: Whether all members have fitted successfully.

    Examples:
        ```mojo
        from strata import VotingRegressor, DecisionTreeRegressor, Matrix

        var model = VotingRegressor(
            (DecisionTreeRegressor(max_depth=1), DecisionTreeRegressor(max_depth=3))
        )
        model.fit(X_train, y_train)
        var preds = model.predict(X_test)
        ```
    """

    var estimators: Tuple[*Self.Members]
    var estimators_: Tuple[*Self.Members]
    var weights: List[Float64]
    var n_features_in_: Int
    var is_fitted: Bool

    def __init__(
        out self,
        estimators: Tuple[*Self.Members],
        weights: List[Float64] = List[Float64](
            length=len(Self.Members), fill=1.0
        ),
    ) raises:
        """Configure a voting ensemble.

        Args:
            estimators: Nonempty tuple of unfitted estimator prototypes.
            weights: One finite nonnegative weight per member. Defaults to ones.

        Raises:
            InvalidParameterError: If `weights` has wrong length, contains
                negative/non-finite entries, or sums to zero.
        """
        comptime assert (
            len(Self.Members) > 0
        ), "VotingRegressor requires at least one member"
        check_floating_dtype[Self.compute_dtype, "VotingRegressor"]()
        _ = normalized_weights(weights, len(Self.Members))
        self.estimators = estimators.copy()
        self.estimators_ = estimators.copy()
        self.weights = weights.copy()
        self.n_features_in_ = 0
        self.is_fitted = False

    def __init__(out self, *, copy: Self):
        """Deep-copy the ensemble and its member estimators."""
        self.estimators = copy.estimators.copy()
        self.estimators_ = copy.estimators_.copy()
        self.weights = copy.weights.copy()
        self.n_features_in_ = copy.n_features_in_
        self.is_fitted = copy.is_fitted

    def __init__(out self, *, deinit move: Self):
        """Move the ensemble and its member estimators."""
        self.estimators = move.estimators^
        self.estimators_ = move.estimators_^
        self.weights = move.weights^
        self.n_features_in_ = move.n_features_in_
        self.is_fitted = move.is_fitted

    def copy(self) -> Self:
        """Return an independent copy of the ensemble."""
        return Self(copy=self)

    def fit[
        feat_dtype: DType, target_dtype: DType
    ](mut self, X: Matrix[feat_dtype], y: List[Scalar[target_dtype]]) raises:
        """Fit independent copies of all members on the full training set.

        Args:
            X: Training feature matrix.
            y: One target per sample.

        Raises:
            InvalidParameterError: If `weights` are invalid or inputs contain NaN/Inf.
            DimensionMismatchError: If `X` is empty or `X.rows != len(y)`.
        """
        check_X_y(X, y)
        _ = normalized_weights(self.weights, len(Self.Members))
        var members = self.estimators.copy()
        var features = X.cast[Self.compute_dtype]()
        comptime for i in range(len(Self.Members)):
            members[i].fit(features, y)
        self.estimators_ = members^
        self.n_features_in_ = X.cols
        self.is_fitted = True

    def predict[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> List[Scalar[feat_dtype]]:
        """Return weighted mean predictions for floating-point features.

        Args:
            X: Feature matrix with the training feature count.

        Returns:
            One prediction per row, in the input feature dtype.

        Raises:
            NotFittedError: If called before `fit`.
            DimensionMismatchError: If `X.cols != n_features_in_` or `X` is empty.
            InvalidParameterError: If `feat_dtype` is not floating-point, `weights`
                are invalid, or inputs/predictions contain NaN/Inf.
        """
        check_predict("VotingRegressor", self.is_fitted, self.n_features_in_, X)
        comptime if not feat_dtype.is_floating_point():
            raise InvalidParameterError.error(
                "X", "regression predictions require floating features"
            )
        var weights = normalized_weights(self.weights, len(Self.Members))
        var features = X.cast[Self.compute_dtype]()
        var sums = List[Float64](length=X.rows, fill=0.0)
        comptime for i in range(len(Self.Members)):
            if weights[i] > 0:
                var values = self.estimators_[i].predict(features)
                check_consistent_length(X, values)
                check_finite(values, "predictions", "VotingRegressor")
                for row in range(X.rows):
                    sums[row] += weights[i] * Float64(values[row])
        var result = List[Scalar[feat_dtype]](capacity=X.rows)
        for value in sums:
            result.append(Scalar[feat_dtype](value))
        return result^

    def serialize(
        self, mut writer: BufferWriter
    ) where Self.Members.all_conforms_to[Serializable]():
        """Write configuration, prototypes, and fitted member state."""
        write_header(writer, "VotingRegressor")
        writer.write_string(String(Self.compute_dtype))
        writer.write_int(len(Self.Members))
        writer.write_float64_list(self.weights)
        writer.write_int(self.n_features_in_)
        writer.write_bool(self.is_fitted)
        comptime for i in range(len(Self.Members)):
            self.estimators[i].serialize(writer)
        if self.is_fitted:
            comptime for i in range(len(Self.Members)):
                self.estimators_[i].serialize(writer)

    @staticmethod
    def deserialize(
        mut reader: BufferReader,
    ) raises -> Self where Self.Members.all_conforms_to[Serializable]():
        """Restore an ensemble with the same ordered member types."""
        check_header(reader, "VotingRegressor")
        if reader.read_string() != String(
            Self.compute_dtype
        ) or reader.read_int() != len(Self.Members):
            raise DataConversionError.error("voting ensemble type mismatch")
        var count = read_count(reader)
        if count != len(Self.Members):
            raise DataConversionError.error("voting weight count mismatch")
        var weights = List[Float64](capacity=count)
        for _ in range(count):
            weights.append(reader.read_float64())
        _ = normalized_weights(weights, count)
        var features = reader.read_int()
        var fitted = reader.read_byte()
        if fitted > 1 or features < 0 or (features > 0) != Bool(fitted):
            raise DataConversionError.error("inconsistent voting fit state")
        var prototypes = MemberReader[*Self.Members].read(reader)
        var model = Self(prototypes, weights=weights)
        if fitted:
            model.estimators_ = MemberReader[*Self.Members].read(reader)
        model.n_features_in_ = features
        model.is_fitted = Bool(fitted)
        return model^


struct VotingClassifier[
    *Members: Classifier, compute_dtype: DType = DType.float64
](
    Classifier,
    Copyable,
    Movable,
    Serializable where Members.all_conforms_to[Serializable](),
):
    """Combine classifier votes or average their class probabilities.

    Parameters:
        Members: Concrete member estimator types, in voting order.
        compute_dtype: Floating feature dtype used for member inference.

    Attributes:
        estimators: Owned prototypes used for each fit.
        weights: Nonnegative voting weights in member order.
        estimators_: Fitted copies of the prototypes.
        n_features_in_: Feature count established during fit.
        is_fitted: Whether all members have fitted successfully.
        classes_: Sorted original labels corresponding to probability columns.
        voting: Either "hard" for weighted votes or "soft" for probabilities.

    Examples:
        ```mojo
        from strata import VotingClassifier, DecisionTreeClassifier, Matrix

        var model = VotingClassifier(
            (DecisionTreeClassifier(max_depth=1), DecisionTreeClassifier(max_depth=3)),
            voting="soft",
        )
        model.fit(X_train, y_train)
        var preds = model.predict(X_test)
        ```
    """

    var estimators: Tuple[*Self.Members]
    var estimators_: Tuple[*Self.Members]
    var weights: List[Float64]
    var n_features_in_: Int
    var is_fitted: Bool
    var voting: String
    var classes_: List[Int]

    def __init__(
        out self,
        estimators: Tuple[*Self.Members],
        voting: String = "hard",
        weights: List[Float64] = List[Float64](
            length=len(Self.Members), fill=1.0
        ),
    ) raises:
        """Configure a voting ensemble.

        Args:
            estimators: Nonempty tuple of unfitted estimator prototypes.
            voting: Use "hard" or "soft" voting.
            weights: One finite nonnegative weight per member. Defaults to ones.

        Raises:
            InvalidParameterError: If `voting` is not `"hard"` or `"soft"`, or
                if `weights` are invalid.
        """
        comptime assert (
            len(Self.Members) > 0
        ), "VotingClassifier requires at least one member"
        check_floating_dtype[Self.compute_dtype, "VotingClassifier"]()
        if voting != "hard" and voting != "soft":
            raise InvalidParameterError.error("voting", "expected hard or soft")
        _ = normalized_weights(weights, len(Self.Members))
        self.estimators = estimators.copy()
        self.estimators_ = estimators.copy()
        self.weights = weights.copy()
        self.n_features_in_ = 0
        self.is_fitted = False
        self.voting = voting.copy()
        self.classes_ = List[Int]()

    def __init__(out self, *, copy: Self):
        """Deep-copy the ensemble and its member estimators."""
        self.estimators = copy.estimators.copy()
        self.estimators_ = copy.estimators_.copy()
        self.weights = copy.weights.copy()
        self.n_features_in_ = copy.n_features_in_
        self.is_fitted = copy.is_fitted
        self.voting = copy.voting.copy()
        self.classes_ = copy.classes_.copy()

    def __init__(out self, *, deinit move: Self):
        """Move the ensemble and its member estimators."""
        self.estimators = move.estimators^
        self.estimators_ = move.estimators_^
        self.weights = move.weights^
        self.n_features_in_ = move.n_features_in_
        self.is_fitted = move.is_fitted
        self.voting = move.voting^
        self.classes_ = move.classes_^

    def copy(self) -> Self:
        """Return an independent copy of the ensemble."""
        return Self(copy=self)

    def _check_mode(self) raises:
        if self.voting != "hard" and self.voting != "soft":
            raise InvalidParameterError.error("voting", "expected hard or soft")

    def fit[
        feat_dtype: DType, target_dtype: DType
    ](mut self, X: Matrix[feat_dtype], y: List[Scalar[target_dtype]]) raises:
        """Fit independent copies of all members on the full training set.

        Args:
            X: Training feature matrix.
            y: One target per sample.

        Raises:
            InvalidParameterError: If `voting`, `weights`, or target labels are
                invalid, or if inputs contain NaN/Inf.
            DimensionMismatchError: If `X` is empty or `X.rows != len(y)`.
        """
        check_X_y(X, y)
        _ = normalized_weights(self.weights, len(Self.Members))
        self._check_mode()
        var classes, encoded = encode_targets(y)
        var members = self.estimators.copy()
        var features = X.cast[Self.compute_dtype]()
        comptime for i in range(len(Self.Members)):
            members[i].fit(features, encoded)
        self.estimators_ = members^
        self.classes_ = classes^
        self.n_features_in_ = X.cols
        self.is_fitted = True

    def _scores[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> Matrix[DType.float64]:
        check_predict(
            "VotingClassifier", self.is_fitted, self.n_features_in_, X
        )
        self._check_mode()
        var weights = normalized_weights(self.weights, len(Self.Members))
        var features = X.cast[Self.compute_dtype]()
        var scores = Matrix[DType.float64](X.rows, len(self.classes_), 0)
        comptime for i in range(len(Self.Members)):
            if weights[i] > 0:
                if self.voting == "hard":
                    var labels = self.estimators_[i].predict(features)
                    check_consistent_length(X, labels)
                    for row in range(X.rows):
                        var label = labels[row]
                        if label < 0 or label >= scores.cols:
                            raise DataConversionError.error(
                                "member returned an unknown class"
                            )
                        scores[row, label] += weights[i]
                else:
                    var probs = self.estimators_[i].predict_proba(features)
                    if probs.rows != X.rows or probs.cols != scores.cols:
                        raise DimensionMismatchError.error(
                            "one probability per sample and class",
                            "invalid member output",
                            "VotingClassifier",
                        )
                    for row in range(X.rows):
                        for col in range(scores.cols):
                            var prob = Float64(probs[row, col])
                            if not (0 <= prob and prob <= 1):
                                raise DataConversionError.error(
                                    "invalid member probability"
                                )
                            scores[row, col] += weights[i] * prob
        return scores^

    def predict[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> List[Int]:
        """Predict original labels, resolving ties to the smallest label.

        Args:
            X: Feature matrix with the training feature count.

        Returns:
            One original class label per row.

        Raises:
            NotFittedError: If called before `fit`.
            DimensionMismatchError: If `X.cols != n_features_in_` or `X` is empty.
            InvalidParameterError: If `voting` or `weights` are invalid, or `X`
                contains NaN/Inf.
            DataConversionError: If a member returns an out-of-range class or
                invalid probability.
        """
        var scores = self._scores(X)
        var labels = List[Int](capacity=X.rows)
        for row in range(X.rows):
            labels.append(self.classes_[argmax_row(scores, row)])
        return labels^

    def predict_proba[
        feat_dtype: DType
    ](self, X: Matrix[feat_dtype]) raises -> Matrix[feat_dtype]:
        """Average member probabilities in ascending original class order.

        Args:
            X: Floating feature matrix with the training feature count.

        Returns:
            Probability matrix with one row per sample.

        Raises:
            NotFittedError: If called before `fit`.
            InvalidParameterError: For hard voting, integer feature dtype,
                invalid `weights`, or NaN/Inf inputs.
            DimensionMismatchError: If `X.cols != n_features_in_` or member
                probability shapes do not match.
            DataConversionError: If a member returns a probability outside $[0, 1]$.
        """
        check_is_fitted("VotingClassifier", self.is_fitted)
        if self.voting != "soft":
            raise InvalidParameterError.error(
                "voting", "predict_proba requires soft voting"
            )
        comptime if not feat_dtype.is_floating_point():
            raise InvalidParameterError.error(
                "X", "probabilities require floating features"
            )
        return self._scores(X).cast[feat_dtype]()

    def serialize(
        self, mut writer: BufferWriter
    ) where Self.Members.all_conforms_to[Serializable]():
        """Write configuration, prototypes, and fitted member state."""
        write_header(writer, "VotingClassifier")
        writer.write_string(String(Self.compute_dtype))
        writer.write_int(len(Self.Members))
        writer.write_float64_list(self.weights)
        writer.write_int(self.n_features_in_)
        writer.write_bool(self.is_fitted)
        writer.write_string(self.voting)
        writer.write_int_list(self.classes_)
        comptime for i in range(len(Self.Members)):
            self.estimators[i].serialize(writer)
        if self.is_fitted:
            comptime for i in range(len(Self.Members)):
                self.estimators_[i].serialize(writer)

    @staticmethod
    def deserialize(
        mut reader: BufferReader,
    ) raises -> Self where Self.Members.all_conforms_to[Serializable]():
        """Restore an ensemble with the same ordered member types."""
        check_header(reader, "VotingClassifier")
        if reader.read_string() != String(
            Self.compute_dtype
        ) or reader.read_int() != len(Self.Members):
            raise DataConversionError.error("voting ensemble type mismatch")
        var count = read_count(reader)
        if count != len(Self.Members):
            raise DataConversionError.error("voting weight count mismatch")
        var weights = List[Float64](capacity=count)
        for _ in range(count):
            weights.append(reader.read_float64())
        _ = normalized_weights(weights, count)
        var features = reader.read_int()
        var fitted = reader.read_byte()
        if fitted > 1 or features < 0 or (features > 0) != Bool(fitted):
            raise DataConversionError.error("inconsistent voting fit state")
        var mode = reader.read_string()
        if mode != "hard" and mode != "soft":
            raise DataConversionError.error("invalid voting mode")
        var class_count = read_count(reader)
        if (class_count > 0) != Bool(fitted):
            raise DataConversionError.error("inconsistent voting class count")
        var classes = List[Int](capacity=class_count)
        for i in range(class_count):
            var label = reader.read_int()
            if i > 0 and label <= classes[i - 1]:
                raise DataConversionError.error(
                    "expected sorted distinct classes"
                )
            classes.append(label)
        var prototypes = MemberReader[*Self.Members].read(reader)
        var model = Self(prototypes, weights=weights, voting=mode)
        model.classes_ = classes^
        if fitted:
            model.estimators_ = MemberReader[*Self.Members].read(reader)
        model.n_features_in_ = features
        model.is_fitted = Bool(fitted)
        return model^
