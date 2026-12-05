from std.math import isinf, isnan
from ..core.matrix import Matrix
from ..base.estimator import OutlierDetector
from ..utils.validation import (
    check_array,
    check_floating_dtype,
    check_is_fitted,
)
from ..utils.random import PRNG
from ..exceptions.errors import DataConversionError, DimensionMismatchError
from ..io.serializer import (
    BufferWriter,
    BufferReader,
    Serializable,
    write_header,
    check_header,
)
from ._bagging import draw_indices
from ._isolation_tree import (
    IsolationTree,
    validate_iforest_params,
    resolve_max_samples,
    resolve_n_features,
    depth_limit,
    forest_scores,
    percentile,
    read_length,
    read_index_list,
)


struct IsolationForest[compute_dtype: DType = DType.float64](
    Copyable, Movable, OutlierDetector, Serializable
):
    """Isolation Forest unsupervised anomaly detector (Liu et al., 2008).

    Each tree is grown on a random subsample of $\\psi$ rows by splitting a
    randomly chosen non-constant feature at a uniform random threshold until
    every row is isolated or the depth limit $\\lceil \\log_2 \\psi \\rceil$ is
    reached. Anomalies are isolated in fewer splits, so their average path
    length $\\bar{h}(x)$ is short. The score follows scikit-learn's sign
    convention (higher means more normal):

    $$
    s(x) = -2^{-\\bar{h}(x) / c(\\psi)}, \\quad
    c(n) = 2 (\\ln(n - 1) + \\gamma) - \\frac{2 (n - 1)}{n}
    $$

    where a leaf still holding $n$ rows adds $c(n)$ to the depth. Scores lie in
    $[-1, 0)$. Samples whose `decision_function` (the score minus `offset_`) is
    negative are flagged as outliers.

    Parameters:
        compute_dtype: Computational precision data type. Default DType.float64.

    Args:
        n_estimators: Number of isolation trees ($\\ge 1$). Default 100.
        max_samples: Rows drawn per tree. 0 (with max_samples_ratio=0.0) means
            auto, $\\min(256, N)$; counts above $N$ are clamped to $N$. Default 0.
        max_samples_ratio: Fraction of rows drawn per tree, in $(0, 1]$, giving
            `Int(ratio * N)` rows; 0.0 means unset. Default 0.0.
        contamination: Expected outlier fraction in $(0, 0.5]$ that sets
            `offset_` from the training scores; 0.0 means auto (`offset_` =
            -0.5). Default 0.0.
        max_features: Fraction of columns drawn per tree, in $(0, 1]$; each tree
            uses $\\max(1, \\lfloor r D \\rfloor)$ distinct columns. Default 1.0.
        bootstrap: Draw rows with replacement. Default False.
        random_state: Seed for the row, column, and split draws. Default 42.

    Attributes:
        n_features_in_: Number of features seen during fit.
        max_samples_: Rows drawn per tree ($\\psi$).
        offset_: Threshold subtracted from `score_samples` in
            `decision_function`.
        estimators_features_: Ascending column indices used by each tree.
        estimators_samples_: Row indices drawn for each tree.
        is_fitted: Boolean flag indicating if estimator has been fitted.

    Examples:
        ```mojo
        from strata.ensemble import IsolationForest

        var iso = IsolationForest(n_estimators=200, contamination=0.05)
        var labels = iso.fit_predict(X_train)  # +1 inlier, -1 outlier
        var scores = iso.score_samples(X_test)  # lower = more anomalous
        ```
    """

    var n_estimators: Int
    var max_samples: Int
    var max_samples_ratio: Float64
    var contamination: Float64
    var max_features: Float64
    var bootstrap: Bool
    var random_state: Int

    var is_fitted: Bool
    var n_features_in_: Int
    var max_samples_: Int
    var offset_: Float64
    var estimators_features_: List[List[Int]]
    var estimators_samples_: List[List[Int]]
    var _trees: List[IsolationTree]

    def __init__(
        out self,
        n_estimators: Int = 100,
        max_samples: Int = 0,
        max_samples_ratio: Float64 = 0.0,
        contamination: Float64 = 0.0,
        max_features: Float64 = 1.0,
        bootstrap: Bool = False,
        random_state: Int = 42,
    ) raises:
        """Initializes an IsolationForest with validated hyperparameters.

        Args:
            n_estimators: Number of isolation trees ($\\ge 1$). Default 100.
            max_samples: Rows drawn per tree; 0 means auto unless
                max_samples_ratio is set. Default 0.
            max_samples_ratio: Fraction of rows drawn per tree, in $(0, 1]$;
                0.0 means unset. Default 0.0.
            contamination: Expected outlier fraction in $(0, 0.5]$, or 0.0 for
                auto. Default 0.0.
            max_features: Fraction of columns drawn per tree, in $(0, 1]$.
                Default 1.0.
            bootstrap: Draw rows with replacement. Default False.
            random_state: Seed for the row, column, and split draws. Default 42.

        Raises:
            InvalidParameterError: If n_estimators < 1, max_samples < 0,
                max_samples_ratio is not a finite value in $[0, 1]$, both
                max_samples and max_samples_ratio are set, contamination is NaN
                or outside $\\{0\\} \\cup (0, 0.5]$, or max_features is not a
                finite value in $(0, 1]$.
        """
        check_floating_dtype[Self.compute_dtype, "IsolationForest"]()
        validate_iforest_params(
            n_estimators,
            max_samples,
            max_samples_ratio,
            contamination,
            max_features,
        )
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_samples_ratio = max_samples_ratio
        self.contamination = contamination
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.is_fitted = False
        self.n_features_in_ = 0
        self.max_samples_ = 0
        self.offset_ = -0.5
        self.estimators_features_ = List[List[Int]]()
        self.estimators_samples_ = List[List[Int]]()
        self._trees = List[IsolationTree]()

    def __init__(out self, *, copy: Self):
        """Creates a deep copy of an existing IsolationForest."""
        self.n_estimators = copy.n_estimators
        self.max_samples = copy.max_samples
        self.max_samples_ratio = copy.max_samples_ratio
        self.contamination = copy.contamination
        self.max_features = copy.max_features
        self.bootstrap = copy.bootstrap
        self.random_state = copy.random_state
        self.is_fitted = copy.is_fitted
        self.n_features_in_ = copy.n_features_in_
        self.max_samples_ = copy.max_samples_
        self.offset_ = copy.offset_
        self.estimators_features_ = copy.estimators_features_.copy()
        self.estimators_samples_ = copy.estimators_samples_.copy()
        self._trees = List[IsolationTree](capacity=len(copy._trees))
        for i in range(len(copy._trees)):
            self._trees.append(copy._trees[i].copy())

    def __init__(out self, *, deinit move: Self):
        """Moves an existing IsolationForest."""
        self.n_estimators = move.n_estimators
        self.max_samples = move.max_samples
        self.max_samples_ratio = move.max_samples_ratio
        self.contamination = move.contamination
        self.max_features = move.max_features
        self.bootstrap = move.bootstrap
        self.random_state = move.random_state
        self.is_fitted = move.is_fitted
        self.n_features_in_ = move.n_features_in_
        self.max_samples_ = move.max_samples_
        self.offset_ = move.offset_
        self.estimators_features_ = move.estimators_features_^
        self.estimators_samples_ = move.estimators_samples_^
        self._trees = move._trees^

    def copy(self) -> Self:
        """Returns a deep copy of this IsolationForest.

        Returns:
            Self: Independent copy including every fitted tree.
        """
        return Self(copy=self)

    def fit[in_dtype: DType](mut self, X: Matrix[in_dtype]) raises:
        """Grows the isolation trees on X and sets `offset_`.

        Every tree draws its rows and columns from its own PRNG seeded from
        `random_state`, so refitting the same data is deterministic. On failure
        the previously fitted state is left unchanged.

        Args:
            X: Training feature matrix of shape $(N, D)$; integer dtypes are
                cast to `compute_dtype`.

        Raises:
            DimensionMismatchError: If X is empty.
            InvalidParameterError: If X contains NaN/Inf, a hyperparameter is
                invalid, or fewer than 2 rows would be drawn per tree.
        """
        check_array(X, force_all_finite=False)
        # Check finiteness after the cast: values beyond the compute dtype's
        # range (e.g. 1e39 into float32) only become infinite there.
        var X_c = X.cast[Self.compute_dtype]()
        check_array(X_c)
        validate_iforest_params(
            self.n_estimators,
            self.max_samples,
            self.max_samples_ratio,
            self.contamination,
            self.max_features,
        )
        var n_samples = X.rows
        var n_features = X.cols
        var n_draw = resolve_max_samples(
            n_samples, self.max_samples, self.max_samples_ratio
        )
        var n_feat = resolve_n_features(n_features, self.max_features)
        var max_depth = depth_limit(n_draw)

        var master = PRNG(self.random_state)

        var trees = List[IsolationTree](capacity=self.n_estimators)
        var samples_all = List[List[Int]](capacity=self.n_estimators)
        var features_all = List[List[Int]](capacity=self.n_estimators)
        for _ in range(self.n_estimators):
            var rng = PRNG(Int(master.next_u64() % UInt64(2147483647)))
            var samples = draw_indices(n_samples, n_draw, self.bootstrap, rng)
            var features = draw_indices(n_features, n_feat, False, rng)
            trees.append(
                IsolationTree.build(X_c, samples, features, max_depth, rng)
            )
            samples_all.append(samples^)
            features_all.append(features^)

        var offset = -0.5
        if self.contamination > 0.0:
            var train_scores = forest_scores(trees, features_all, X_c, n_draw)
            offset = percentile(train_scores, 100.0 * self.contamination)

        # Commit atomically.
        self.n_features_in_ = n_features
        self.max_samples_ = n_draw
        self.offset_ = offset
        self.estimators_features_ = features_all^
        self.estimators_samples_ = samples_all^
        self._trees = trees^
        self.is_fitted = True

    def score_samples[
        in_dtype: DType
    ](self, X: Matrix[in_dtype]) raises -> List[Float64]:
        """Returns the anomaly score of each sample; lower is more anomalous.

        Args:
            X: Feature matrix of shape $(N, D)$.

        Returns:
            List[Float64]: Scores $s(x) \\in [-1, 0)$ of length $N$.

        Raises:
            NotFittedError: If called before fit.
            DimensionMismatchError: If X is empty or has the wrong column count.
            InvalidParameterError: If X contains NaN/Inf.
        """
        return self._scores(X, "score_samples")

    def decision_function[
        in_dtype: DType
    ](self, X: Matrix[in_dtype]) raises -> List[Float64]:
        """Returns `score_samples(X) - offset_`; negative values are outliers.

        Args:
            X: Feature matrix of shape $(N, D)$.

        Returns:
            List[Float64]: Shifted scores of length $N$.

        Raises:
            NotFittedError: If called before fit.
            DimensionMismatchError: If X is empty or has the wrong column count.
            InvalidParameterError: If X contains NaN/Inf.
        """
        var scores = self._scores(X, "decision_function")
        for i in range(len(scores)):
            scores[i] = scores[i] - self.offset_
        return scores^

    def predict[in_dtype: DType](self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Labels each sample as an inlier (+1) or an outlier (-1).

        A sample is an outlier when its `decision_function` value is negative.

        Args:
            X: Feature matrix of shape $(N, D)$.

        Returns:
            List[Int]: Labels in $\\{-1, +1\\}$ of length $N$.

        Raises:
            NotFittedError: If called before fit.
            DimensionMismatchError: If X is empty or has the wrong column count.
            InvalidParameterError: If X contains NaN/Inf.
        """
        var scores = self._scores(X, "predict")
        var labels = List[Int](capacity=len(scores))
        for i in range(len(scores)):
            labels.append(-1 if scores[i] - self.offset_ < 0.0 else 1)
        return labels^

    def fit_predict[
        in_dtype: DType
    ](mut self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Fits on X, then labels each training sample as +1 or -1.

        Args:
            X: Training feature matrix of shape $(N, D)$.

        Returns:
            List[Int]: Labels in $\\{-1, +1\\}$ of length $N$.

        Raises:
            DimensionMismatchError: If X is empty.
            InvalidParameterError: If X contains NaN/Inf, a hyperparameter is
                invalid, or fewer than 2 rows would be drawn per tree.
        """
        self.fit(X)
        return self.predict(X)

    def _scores[
        in_dtype: DType
    ](self, X: Matrix[in_dtype], caller: String) raises -> List[Float64]:
        """Validates X against the fitted model and returns its scores."""
        check_is_fitted("IsolationForest", self.is_fitted)
        check_array(X, force_all_finite=False)
        if X.cols != self.n_features_in_:
            raise DimensionMismatchError.error(
                String(self.n_features_in_) + " features",
                String(X.cols) + " features",
                caller,
            )
        # Finiteness is checked after the cast, as in fit.
        var X_c = X.cast[Self.compute_dtype]()
        check_array(X_c)
        return forest_scores(
            self._trees, self.estimators_features_, X_c, self.max_samples_
        )

    def serialize(self, mut writer: BufferWriter):
        """Serializes the parameters and fitted state into BufferWriter."""
        write_header(writer, "IsolationForest")
        writer.write_bool(self.is_fitted)
        writer.write_int(self.n_estimators)
        writer.write_int(self.max_samples)
        writer.write_float64(self.max_samples_ratio)
        writer.write_float64(self.contamination)
        writer.write_float64(self.max_features)
        writer.write_bool(self.bootstrap)
        writer.write_int(self.random_state)
        writer.write_int(self.n_features_in_)
        writer.write_int(self.max_samples_)
        writer.write_float64(self.offset_)

        writer.write_int(len(self._trees))
        for i in range(len(self._trees)):
            writer.write_int_list(self.estimators_features_[i])
            writer.write_int_list(self.estimators_samples_[i])
            self._trees[i].serialize(writer)

    @staticmethod
    def deserialize(mut reader: BufferReader) raises -> Self:
        """Deserializes IsolationForest from BufferReader.

        Raises:
            DataConversionError: If the header does not match, the buffer is
                truncated, or the fitted state breaks a shape invariant.
            InvalidParameterError: If a stored hyperparameter is invalid.
        """
        check_header(reader, "IsolationForest")
        var is_fitted = reader.read_bool()
        var n_estimators = reader.read_int()
        var max_samples = reader.read_int()
        var max_samples_ratio = reader.read_float64()
        var contamination = reader.read_float64()
        var max_features = reader.read_float64()
        var bootstrap = reader.read_bool()
        var random_state = reader.read_int()
        var n_features_in_ = reader.read_int()
        var max_samples_ = reader.read_int()
        var offset_ = reader.read_float64()

        var model = Self(
            n_estimators=n_estimators,
            max_samples=max_samples,
            max_samples_ratio=max_samples_ratio,
            contamination=contamination,
            max_features=max_features,
            bootstrap=bootstrap,
            random_state=random_state,
        )

        # Smallest tree record: two empty lists, a node count and one node.
        var n_trees = read_length(reader, 8 * 3 + 40, "tree count")
        if not is_fitted:
            if n_trees != 0:
                raise DataConversionError.error(
                    "Corrupted IsolationForest buffer: unfitted model stores "
                    + String(n_trees)
                    + " trees"
                )
            return model^

        if n_trees != n_estimators:
            raise DataConversionError.error(
                "Corrupted IsolationForest buffer: expected "
                + String(n_estimators)
                + " trees, got "
                + String(n_trees)
            )
        if n_features_in_ < 1 or max_samples_ < 2:
            raise DataConversionError.error(
                "Corrupted IsolationForest buffer: n_features_in_="
                + String(n_features_in_)
                + ", max_samples_="
                + String(max_samples_)
            )
        if isnan(offset_) or isinf(offset_):
            raise DataConversionError.error(
                "Corrupted IsolationForest buffer: non-finite offset_"
            )

        var features_all = List[List[Int]](capacity=n_trees)
        var samples_all = List[List[Int]](capacity=n_trees)
        var trees = List[IsolationTree](capacity=n_trees)
        for m in range(n_trees):
            var features = read_index_list(reader, "estimators_features_")
            var n_feat = len(features)
            if n_feat < 1 or n_feat > n_features_in_:
                raise DataConversionError.error(
                    "Corrupted IsolationForest buffer: tree "
                    + String(m)
                    + " uses "
                    + String(n_feat)
                    + " features"
                )
            for j in range(n_feat):
                var col = features[j]
                if (
                    col < 0
                    or col >= n_features_in_
                    or (j > 0 and col <= features[j - 1])
                ):
                    raise DataConversionError.error(
                        "Corrupted IsolationForest buffer: tree "
                        + String(m)
                        + " has invalid feature index "
                        + String(col)
                    )
            var samples = read_index_list(reader, "estimators_samples_")
            if len(samples) != max_samples_:
                raise DataConversionError.error(
                    "Corrupted IsolationForest buffer: tree "
                    + String(m)
                    + " drew "
                    + String(len(samples))
                    + " samples, expected "
                    + String(max_samples_)
                )
            for j in range(len(samples)):
                if samples[j] < 0:
                    raise DataConversionError.error(
                        "Corrupted IsolationForest buffer: tree "
                        + String(m)
                        + " has negative sample index"
                    )
            var tree = IsolationTree.deserialize(reader, n_feat, max_samples_)
            if tree.n_node_samples[0] != max_samples_:
                raise DataConversionError.error(
                    "Corrupted IsolationForest buffer: tree "
                    + String(m)
                    + " root holds "
                    + String(tree.n_node_samples[0])
                    + " samples"
                )
            features_all.append(features^)
            samples_all.append(samples^)
            trees.append(tree^)

        model.is_fitted = True
        model.n_features_in_ = n_features_in_
        model.max_samples_ = max_samples_
        model.offset_ = offset_
        model.estimators_features_ = features_all^
        model.estimators_samples_ = samples_all^
        model._trees = trees^
        return model^
