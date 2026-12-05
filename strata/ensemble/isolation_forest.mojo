from ..utils.validation import check_floating_dtype
from ._isolation_tree import (
    IsolationTree,
    validate_iforest_params,
)


struct IsolationForest[compute_dtype: DType = DType.float64](Copyable, Movable):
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
