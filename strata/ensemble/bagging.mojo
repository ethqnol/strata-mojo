from ..base.estimator import Regressor
from ..utils.validation import (
    check_floating_dtype,
)
from ._bagging import (
    validate_bagging_params,
)


struct BaggingRegressor[
    E: Regressor,
    compute_dtype: DType = DType.float64,
](Copyable, Movable):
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

    def copy(self) -> Self:
        """Returns a deep copy of this BaggingRegressor.

        Returns:
            Self: Independent copy including every fitted member.
        """
        return Self(copy=self)
