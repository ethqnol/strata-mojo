# Contributing to Strata

Guidelines for setting up your development environment, running tests, following coding standards, and contributing to Strata.

---

## 1. Environment Setup

Strata uses [Pixi](https://pixi.sh/) to manage dependencies and compiler toolchains.

### Linux / macOS

```bash
git clone https://github.com/ethqnol/strata-mojo.git
cd Strata
pixi install
```

### Windows (WSL 2)

Mojo runs natively on Linux and macOS. On Windows, use WSL 2 with Ubuntu:

```powershell
# In PowerShell (admin)
wsl --install
```

Inside Ubuntu:
```bash
sudo apt update && sudo apt install -y curl git build-essential
curl -fsSL https://pixi.sh/install.sh | bash
source ~/.bashrc

git clone https://github.com/ethqnol/strata-mojo.git
cd Strata
pixi install
```

---

## 2. Development Workflow

### Formatting

Strata adheres to `mojo format`. Run the formatter before committing:

```bash
pixi run format         # Auto-format all source and test files
pixi run format-check   # Check formatting without modifying files
```

### Running Tests

Tests live in `tests/` and can be executed via Pixi tasks:

```bash
# Run the complete test suite
pixi run test-all

# Run specific test modules
pixi run test-matrix              # Matrix containers, GEMM, dot_vec, slicing
pixi run test-linalg              # LAPACK factorizations (SVD, QR, Cholesky, Solve)
pixi run test-sparse              # CSR/CSC matrices and sparse linear algebra
pixi run test-pipelines           # Estimator and Transformer pipelines
pixi run test-preprocessing       # Scalers, encoders, imputers
pixi run test-tree                # Decision trees and splitters
pixi run test-ensemble            # Random forests, bagging, and HistGradientBoosting
pixi run test-voting              # Weighted classifier and regressor ensembles
pixi run test-bagging             # BaggingClassifier, BaggingRegressor, and OOB scores
pixi run test-kmodes              # Categorical KModes clustering, Cao/Huang/random inits
pixi run test-optics              # OPTICS reachability ordering, xi and DBSCAN-style extraction
pixi run test-linear-regression   # Analytical linear regression solvers
pixi run test-logistic-regression # Logistic regression
pixi run test-metrics             # Classification, regression, and clustering metrics
pixi run test-model-selection     # KFold, TimeSeriesSplit, cross_val_score, search
pixi run test-categorical-nb      # Categorical Naive Bayes classifier
pixi run test-mixture             # GaussianMixture math engine and EM estimator
```

### Building & Precompiling

Verify package compilation and trait conformance:

```bash
pixi run build          # Precompiles strata into strata.mojoc
```

---

## 3. Codebase Layout

```
Strata/
├── strata/
│   ├── base/             # Estimator, Transformer, Regressor, Classifier, Pipeline traits
│   ├── core/             # Matrix, MatrixView, CSRMatrix, CSCMatrix, linalg, sparse_ops
│   ├── exceptions/       # Domain errors (DimensionMismatchError, NotFittedError, etc.)
│   ├── utils/            # Validation helpers, numerically stable math, PRNG
│   ├── preprocessing/    # Scalers (Standard, MinMax, Robust), Encoders, Imputers
│   ├── model_selection/  # Cross-validation splitters, grid search, random search
│   ├── metrics/          # Scoring metrics (regression, classification, clustering)
│   ├── linear_model/     # LinearRegression, Ridge, Lasso, ElasticNet, Logistic, SGD
│   ├── svm/              # LinearSVC, LinearSVR, SVC, SVR
│   ├── naive_bayes/      # GaussianNB, MultinomialNB, BernoulliNB, ComplementNB, CategoricalNB
│   ├── cluster/          # KMeans, MiniBatchKMeans, DBSCAN, KModes, OPTICS
│   ├── mixture/          # GaussianMixture
│   ├── tree/             # DecisionTreeClassifier, DecisionTreeRegressor
│   ├── ensemble/         # RandomForest, HistGradientBoosting
│   ├── decomposition/    # PCA, TruncatedSVD
│   ├── neighbors/        # NearestNeighbors, KDTree, KNeighbors
│   ├── compose/          # ColumnTransformer
│   └── io/               # Binary serializer / model persistence
└── tests/                # Native Mojo unit and integration test suites
```

---

## 4. Coding Standards

### Memory and Ownership
* **Non-owning views**: Use `MatrixView` for strided reads and sub-matrix slices to avoid allocations.
* **Ownership transfers**: Use `^` (move operator) when transferring ownership of arrays or fitted state into struct fields.
* **Explicit copies**: Avoid hidden allocations. Call `.copy()` explicitly when a duplicate buffer is needed.

### Data Types and Precision
* **Linear Algebra**: Low-level kernels (`gemm`, `spmm`, `dense_dot_vec`) are parameterized by `DType` and operate homogeneously.
* **Estimators**: Estimators take a compile-time `compute_dtype: DType = DType.float64`. Cast inputs at entry points via `X.cast[Self.compute_dtype]()` when required.

### Trait Contracts
Estimators implement base traits from `strata.base`:
* `Transformer`: `fit(X)`, `transform(X) -> Matrix`, `fit_transform(X) -> Matrix`
* `Regressor`: `fit(X, y)`, `predict(X) -> List[Scalar]`
* `Classifier`: `fit(X, y)`, `predict(X) -> List[Scalar]`, `predict_proba(X) -> Matrix`
* `Clusterer`: `fit(X)`, `predict(X) -> List[Int]`, `fit_predict(X) -> List[Int]`

### Input Validation & Errors
* Validate inputs at the start of `fit` and `transform` using `check_array`, `check_X_y`, or `check_sparse`.
* Verify fitted status in inference methods using `check_is_fitted("EstimatorName", self.is_fitted)`.
* Raise domain-specific exceptions from `strata.exceptions` (`DimensionMismatchError`, `NotFittedError`, `InvalidParameterError`).

---

## PRs

Keep PRs small, focused, and easy to review. Each pull request should address a single issue or feature (e.g. one bug or one estimator). If a change touches unrelated parts of the codebase, split it into separate PRs.

Before opening a PR:
* **Link the issue:** Reference the relevant issue number (e.g., `Fixes #123`) in the description.
* **Include tests:** Add or update unit tests covering your changes, and verify the full test suite passes locally.
* **Keep the diff clean:** Run the linter and formatter, and avoid unrelated whitespace or styling changes.
* **Write a clear description:** Explain *what* changed and *why*, including screenshots or logs for UI or behavior updates.

Draft PRs are welcome early if you want feedback on your approach before finishing implementation.


## 5. Docstring Guidelines

All public structs, traits, constructors, and functions must include docstrings conforming to the format parsed by `scripts/generate_docs.py`.

### Rules
1. **Summary line**: First line must be a concise sentence (max 80 chars) in the imperative mood (`"Compute mean squared error..."`).
2. **Spacing**: Follow the summary with a single blank line before descriptions or sections.
3. **Sections**: Use standard Google-style section headers:
   * `Parameters:` Compile-time struct parameters (`[compute_dtype: DType]`).
   * `Args:` Runtime constructor/function arguments (`n_estimators: Int`).
   * `Attributes:` Public fields populated after `fit()` (use trailing underscore: `coef_`, `classes_`).
   * `Returns:` Return type and description.
   * `Raises:` Error types and triggers.
   * `Examples:` Fenced Mojo code block (` ```mojo ... ``` `).
4. **LaTeX Math**: Use `$ ... $` for inline math (`$N \times D$`, `$\|w\|_2$`) and `$$ ... $$` for display equations. Do not use ASCII bars like `||y - Xw||`, as raw pipes break Markdown tables.

### Example

```mojo
struct LinearRegression[
    compute_dtype: DType = DType.float64,
](Regressor, Copyable, Movable):
    """Ordinary Least Squares Linear Regression.

    Fits a linear model by minimizing the residual sum of squares:

    $$
    \min_{w} \frac{1}{2N} \|y - Xw\|_2^2
    $$

    Parameters:
        compute_dtype: Computational precision type. Default DType.float64.

    Args:
        fit_intercept: Whether to calculate the intercept term. Default True.
        solver: Solver routine ('lstsq', 'qr', 'cholesky', 'solve'). Default 'lstsq'.

    Attributes:
        coef_: Weight coefficients of length D.
        intercept_: Bias intercept term.

    Raises:
        InvalidParameterError: If solver is unrecognized.

    Examples:
        ```mojo
        from strata.linear_model import LinearRegression
        from strata.core import Matrix

        var reg = LinearRegression[DType.float64](solver="cholesky")
        reg.fit(X_train, y_train)
        var preds = reg.predict(X_test)
        ```
    """
```

---

## 6. Roadmap & Priorities

### Versioning & Release Policy

- **Through `v0.3.0`**: Incremental, non-breaking feature drops toward the `v0.3.0` milestone are published as `v0.2.x` releases (`v0.2.1` Kernel SVMs, `v0.2.2` Probabilistic Models, `v0.2.3` Density & Spatial Clustering), culminating in `v0.3.0` once Ensemble Meta-Estimators complete the milestone.
- **After `v0.3.0` (Standard SemVer)**:
  - **Patch (`0.x.y`)**: Bug fixes, documentation, and internal performance improvements (no new public APIs or breaking changes).
  - **Minor (`0.x.0`)**: New estimators, modules, or feature groups (each minor release introduces additive features; breaking changes remain allowed in `0.x` when necessary).
  - **Pre-releases (`0.x.0-rc.1`)**: Optional release candidates for testing large milestones before tagging.
- **`v1.0.0` Stability Criteria**: Tagged once core containers (`Matrix`, `CSRMatrix`/`CSCMatrix`, `Dataset`), estimator traits, `Pipeline`/`ColumnTransformer`, and versioned `Serializable` formats are frozen with full end-to-end tabular ML coverage and battle-tested multi-platform CI. Additive extensions (GPU kernels, ONNX export, Python bindings, additional manifold/GLM models) do not need to block `v1.0.0`.

Current implementation status and release roadmap:

### Release v0.3.0 Roadmap
- [x] **Non-linear Kernel SVMs**:
  - [x] Sequential minimal optimization (SMO) kernel solver with active set shrinking.
  - [x] `SVC`: RBF, polynomial, linear, sigmoid kernels, multiclass OvR/OvO, probability calibration.
  - [x] `SVR`: Epsilon-insensitive dual coordinate descent regression, kernel matrix caching.
- [ ] **Density & Spatial Clustering**:
  - [ ] `HDBSCAN` (hierarchical density-based spatial clustering with noise identification).
  - [x] `OPTICS` (ordering points to identify clustering structure).
  - [x] `KModes` (categorical clustering).
- [x] **Probabilistic Models**:
  - [x] `GaussianMixture` (Expectation-Maximization with full, tied, diagonal, and spherical covariances).
  - [x] `CategoricalNB` (discrete categorical feature support).
- [ ] **Ensemble Meta-Estimators**:
  - [x] `VotingClassifier` (weighted hard and soft voting) & `VotingRegressor` (weighted averaging).
  - [ ] `StackingClassifier` & `StackingRegressor` (multi-layer stacked generalizations).
  - [x] `BaggingClassifier` & `BaggingRegressor`.

### Post-v0.3.0 Roadmap (v0.4.0+)
- [ ] **Anomaly & Outlier Detection**:
  - [ ] `IsolationForest` (tree-based anomaly scoring and outlier isolation).
  - [ ] `LocalOutlierFactor` (density-based local reachability outlier detection).
  - [ ] `OneClassSVM` (kernel-based novelty and outlier detection reusing the SMO solver).
- [ ] **Feature Selection & Model Inspection**:
  - [ ] `VarianceThreshold`, `SelectKBest`, & `SelectPercentile` (`f_classif`, `f_regression`, `chi2`, `mutual_info_*`).
  - [ ] `RFE` (Recursive Feature Elimination) & `SelectFromModel`.
  - [ ] `permutation_importance` (model-agnostic feature importance).
- [ ] **Platform & Pipeline Polish**:
  - [ ] Complete `Serializable` coverage across remaining estimators (`KMeans`, `MiniBatchKMeans`, `DBSCAN`, `KModes`, `OPTICS`, `HDBSCAN`, `PCA`, `TruncatedSVD`, `NearestNeighbors`, `ColumnTransformer`, and `Pipeline*`).
  - [ ] `strata.datasets` synthetic generators (`make_blobs`, `make_moons`, `make_circles`, `make_classification`, `make_regression`).

### Future Roadmap
- [ ] **Manifold Learning & Non-Linear Decomposition**:
  - [ ] `NMF` (Non-Negative Matrix Factorization, dense and sparse CSR).
  - [ ] `KernelPCA` & `FastICA` (non-linear and independent component decomposition).
  - [ ] `TSNE` (t-Distributed Stochastic Neighbor Embedding).
- [ ] **Calibration & Discriminant Analysis**:
  - [ ] `IsotonicRegression` (Pool Adjacent Violators) & `CalibratedClassifierCV` (Platt sigmoid and isotonic calibration).
  - [ ] `LinearDiscriminantAnalysis` (LDA) & `QuadraticDiscriminantAnalysis` (QDA).
- [ ] **Robust & Generalized Linear Models**:
  - [ ] `HuberRegressor`, `QuantileRegressor`, `PoissonRegressor`, & `RidgeClassifier`.
- [ ] **Extended Sparse, Spatial, & Weight Support**:
  - [ ] `BallTree` spatial index for non-Euclidean metrics (`cosine`, `minkowski`, `haversine`).
  - [ ] Expanded `CSRMatrix` support across `LogisticRegression`, `Ridge`, `LinearSVC`, and `NaiveBayes`.
  - [ ] `sample_weight` support across core estimators and metrics.
- [ ] **Multi-Threading / Parallelization** *(Deferred until Mojo standard library natively exposes threading/concurrency)*:
  - [ ] Parallel tree training for `RandomForest` via worker threads.
  - [ ] Parallel fold evaluation in `GridSearchCV` / `cross_val_score`.
  - [ ] Threaded batch distance calculations in `NearestNeighbors`.
- [ ] **Ecosystem & Interop**:
  - [ ] Native Python C-extension bindings for direct drop-in usage from Python.
  - [ ] ONNX export pipeline for tree and linear estimators.
- [ ] **GPU Acceleration**:
  - [ ] Native Mojo GPU kernels for GEMM, distance computations, and tree split evaluations.

---

## 7. Pre-PR Checklist

Run through these checks before submitting a PR:

1. **Format code**:
   ```bash
   pixi run format
   ```
2. **Compile package**:
   ```bash
   pixi run build
   ```
   Ensure zero compiler errors and warnings.
3. **Run unit tests**:
   ```bash
   pixi run test-all
   ```
   Ensure 100% of tests pass.
4. **Documentation**:
   ```bash
   pixi run generate-docs          # Regenerate API reference Markdown & homepage metadata
   pixi run -e docs serve-docs     # Live-reloading local Astro Starlight preview
   pixi run -e docs build-docs     # Full production Starlight build (website/dist/)
   ```
   Ensure docstrings follow Section 5, generated docs build cleanly, and see [`website/README.md`](./website/README.md) for adding guides or customizing the homepage.
5. **Git branch**:
   Work on a topic branch (`feat/feature-name`) and open PR against `main`.
