[![CodeQL](https://github.com/ethqnol/strata-mojo/actions/workflows/github-code-scanning/codeql/badge.svg)](https://github.com/ethqnol/strata-mojo/actions/workflows/github-code-scanning/codeql) [![Prefix.dev](https://img.shields.io/badge/prefix.dev-strata-purple)](https://prefix.dev/channels/modular-community/packages/strata) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![Documentation](https://img.shields.io/badge/docs-strata--ml.dev-orange)](https://strata-ml.dev)

# Strata

<p align="center">
  <img src="assets/strata.jpg" alt="Strata — Machine Learning in Pure Mojo" width="70%">
</p>

Strata is a native machine learning and linear algebra library written in [Mojo](https://docs.modular.com/mojo/). It provides scikit-learn-compatible estimators, dense and sparse matrix containers, zero-copy binary serialization, and composable pipelines with native SIMD and LAPACK acceleration.

---

## Installation

### In your Pixi Project

Add Strata directly from the official Modular Community channel on [Prefix.dev](https://prefix.dev/channels/modular-community/packages/strata):

```bash
pixi add strata --channel https://repo.prefix.dev/modular-community
```

Or configure your `pixi.toml`:

```toml
[workspace]
channels = [
    "https://repo.prefix.dev/modular-community",
    "https://conda.modular.com/max",
    "conda-forge"
]

[dependencies]
strata = ">=0.2.2"
mojo = ">=1.3.0"

# Task shortcut to automatically link LAPACK & BLAS shared libraries
[tasks]
start = "mojo run -Xlinker -L$CONDA_PREFIX/lib -Xlinker -llapack -Xlinker -lblas main.mojo"
```

> [!IMPORTANT]
> **LAPACK & BLAS Linker Flags**: `pixi add strata` automatically installs `liblapack` and `libblas`. When calling LAPACK/BLAS-accelerated routines (`svd`, `qr`, `inv`, `eigh`, `cholesky`, `solve`, `lstsq`, `PCA`, `TruncatedSVD`, `LinearRegression`, or `Ridge`), pass `-Xlinker -L$CONDA_PREFIX/lib -Xlinker -llapack -Xlinker -lblas` to `mojo run`, or define a `start` task in your `pixi.toml`.

### For Local Development

```bash
git clone https://github.com/ethqnol/strata-mojo.git
cd strata-mojo
pixi install
```

---

## Performance Benchmarks vs. Scikit-Learn

Single-threaded **SMALL-scale** (`N = 500–50,000`) comparison against Scikit-Learn 1.9.1 / NumPy / SciPy on identical shared binary datasets (`pixi run -e bench benchmark`). Across all **68 evaluated phases**, Strata achieves **45 faster** ($\ge 1.05\times$), **5 at parity** ($0.95\text{--}1.05\times$), and **18 slower** (**1.31x** overall geometric mean; **1.00x** training geomean; **1.83x** inference geomean across 26/31 phases):

| Domain | Estimator / Routine | Phase | Strata Median | Scikit-Learn Median | Speedup | Quality / Parity |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Naive Bayes** | `GaussianNB` | `fit` | **318.5 µs** | 3.23 ms | **10.13x faster** | Exact Parity (`1.0000`) |
| | `MultinomialNB` | `fit` | **217.2 µs** | 1.62 ms | **7.47x faster** | Exact Parity (`1.0000`) |
| | `ComplementNB` | `fit` | **225.8 µs** | 1.58 ms | **7.01x faster** | Exact Parity (`1.0000`) |
| | `BernoulliNB` | `fit` | **2.30 ms** | 5.97 ms | **2.60x faster** | Exact Parity (`0.9948`) |
| **Linear Models** | `LinearRegression` | `predict` | **25.1 µs** | 141.3 µs | **5.63x faster** | Exact Parity ($R^2 = 1.0000$) |
| | `ElasticNet` | `predict` | **24.6 µs** | 132.7 µs | **5.39x faster** | Exact Parity ($R^2 = 1.0000$) |
| | `Lasso` | `predict` | **24.6 µs** | 121.1 µs | **4.92x faster** | Exact Parity ($R^2 = 1.0000$) |
| | `SGDRegressor` | `predict` | **24.8 µs** | 103.6 µs | **4.17x faster** | Exact Parity ($R^2 = 1.0000$) |
| | `LinearSVR` | `predict` | **148.4 µs** | 544.2 µs | **3.67x faster** | Exact Parity ($R^2 = 1.0000$) |
| | `LinearRegression` | `fit` | **1.70 ms** | 2.10 ms | **1.23x faster** | Exact Parity ($R^2 = 1.0000$) |
| **Preprocessing** | `MinMaxScaler` | `transform` | **539.9 µs** | 2.28 ms | **4.23x faster** | Exact Frobenius Norm |
| | `PolynomialFeatures_d2` | `fit` | **126.8 µs** | 440.4 µs | **3.47x faster** | Exact Frobenius Norm |
| | `StandardScaler` | `transform` | **988.6 µs** | 2.60 ms | **2.63x faster** | Exact Frobenius Norm |
| | `RobustScaler` | `transform` | **1.80 ms** | 4.31 ms | **2.39x faster** | Exact Frobenius Norm |
| **Trees & Ensembles**| `DecisionTreeClassifier` | `predict` | **57.5 µs** | 181.7 µs | **3.16x faster** | Exact Parity (`1.0000`) |
| | `HistGradientBoostingRegressor` | `predict` | **3.97 ms** | 12.08 ms | **3.04x faster** | $R^2$: 0.815 vs 0.908 |
| | `DecisionTreeRegressor` | `predict` | **557.2 µs** | 1.16 ms | **2.08x faster** | Exact Parity ($R^2 = 0.9063$) |
| **Decomposition** | `TruncatedSVD_CSR` | `fit` | **3.42 ms** | 7.38 ms | **2.16x faster** | $\sum \sigma_i$: 2492.0 vs 2485.8 |
| | `PCA` | `fit` | **294.6 µs** | 525.9 µs | **1.79x faster** | Exact Var Ratio (`0.9770`) |
| | `PCA` | `transform` | **113.8 µs** | 170.4 µs | **1.50x faster** | Exact Var Ratio (`0.9770`) |
| **Neighbors & Kernels**| `KNeighborsClassifier` | `fit` | **135.0 µs** | 317.9 µs | **2.36x faster** | Exact Parity (`1.0000`) |
| | `Sparse_SpMM` | `matmul` | **237.3 µs** | 440.0 µs | **1.85x faster** | Exact Frobenius Norm |
| | `Dense_Dot_Vec` | `matvec` | **668.2 µs** | 849.9 µs | **1.27x faster** | Exact L2 Norm (`2115.38`) |

*For the complete 68-benchmark results (including slower phases), methodology, and raw JSON data, see [BENCHMARK_REPORT.md](./benchmarks/results/BENCHMARK_REPORT.md).*

---

## Quick Start

> [!NOTE]
> **Execution Modes**:
> - **Pure Mojo Routines (Zero External Dependencies)**: Decision Trees, Random Forests, Gradient Boosting, SGD, Coordinate Descent (Lasso/ElasticNet), KMeans, KModes, OPTICS, GaussianMixture, Naive Bayes (including CategoricalNB), Scalers, Encoders, ColumnTransformer, KDTree, Metrics, Model Selection, and Serialization. Run directly with `mojo run main.mojo`.
> - **LAPACK & BLAS Accelerated Solvers**: `LinearRegression` (analytical solvers), `Ridge`, `LogisticRegression` (GEMM-accelerated), `NearestNeighbors` / `KNeighbors` (GEMM distance matrix), `PCA`, `TruncatedSVD`, and core matrix factorizations (`svd`, `qr`, `inv`, `eigh`, `cholesky`, `solve`, `lstsq`, `gemm`, `syrk`). Run with `pixi run start` or pass `-Xlinker -L$CONDA_PREFIX/lib -Xlinker -llapack -Xlinker -lblas`.

### Linear Algebra & Matrix Operations

```mojo
from strata import Matrix, gemm, svd, eigh, solve

def main() raises:
    # Dense matrices
    var A = Matrix[DType.float64](2, 2, 0)
    A[0, 0] = 4.0; A[0, 1] = 2.0
    A[1, 0] = 2.0; A[1, 1] = 3.0

    var B = Matrix[DType.float64].eye(2)

    # Matrix multiplication
    var C = gemm(A, B)

    # Factorizations (LAPACK)
    var svd_res = svd(A)
    var eig_res = eigh(A)

    # Linear system solve: A * x = b
    var b: List[Scalar[DType.float64]] = [8.0, 7.0]
    var x = solve(A, b)
```

### Pipelines & Estimators

```mojo
from strata import (
    Matrix,
    StandardScaler,
    PCA,
    LinearRegression,
    PipelineTransformer,
    PipelineRegressor,
)

def main() raises:
    var X = Matrix[DType.float64](5, 3, 0)
    for r in range(5):
        X[r, 0] = Float64(r + 1)
        X[r, 1] = Float64((r + 1) * 2)
        X[r, 2] = Float64((r + 1) * 3)

    var y: List[Scalar[DType.float64]] = [2.0, 4.0, 6.0, 8.0, 10.0]

    # Build a StandardScaler -> PCA -> LinearRegression pipeline
    var scaler = StandardScaler()
    var pca = PCA(n_components=2)
    var prep = PipelineTransformer((scaler^, pca^))
    var reg = LinearRegression(solver="cholesky")
    var pipe = PipelineRegressor(prep^, reg^)

    pipe.fit(X, y)
    var preds = pipe.predict(X)
```

### Clustering (KMeans, DBSCAN & OPTICS)

```mojo
from strata import Matrix, KMeans, MiniBatchKMeans, DBSCAN, OPTICS

def main() raises:
    var X = Matrix[DType.float64](100, 2, 0)

    # 1. Geometric K-Means with k-means++ initialization
    var kmeans = KMeans(n_clusters=3, init="k-means++", random_state=42)
    kmeans.fit(X)
    var km_labels = kmeans.predict(X)

    # 2. Density-Based Spatial Clustering of Applications with Noise (DBSCAN)
    var dbscan = DBSCAN(eps=0.5, min_samples=5, metric="euclidean")
    var db_labels = dbscan.fit_predict(X)
    print("Discovered clusters:", dbscan.n_clusters_)
    print("Core samples found:", len(dbscan.core_sample_indices_))

    # 3. OPTICS reachability ordering with xi-steepness cluster extraction
    var optics = OPTICS(min_samples=5, xi=0.05)
    var op_labels = optics.fit_predict(X)
    print("OPTICS clusters:", optics.n_clusters_)
    print("Hierarchy intervals:", len(optics.cluster_hierarchy_))

    # 4. Online streaming mini-batch clustering
    var mbk = MiniBatchKMeans(n_clusters=3, batch_size=32, random_state=42)
    mbk.partial_fit(X)
```

### Support Vector Machines (LinearSVC & LinearSVR)

```mojo
from strata import Matrix, LinearSVC, LinearSVR

def main() raises:
    # Linear Support Vector Classification via LIBLINEAR Dual Coordinate Descent
    var svc = LinearSVC(C=1.0, loss="squared_hinge", random_state=42)
    svc.fit(X_train, y_train)
    var svc_preds = svc.predict(X_test)
    var margins = svc.decision_function(X_test)

    # Linear Support Vector Regression with active-set shrinking
    var svr = LinearSVR(C=1.0, epsilon=0.1, random_state=42)
    svr.fit(X_train, y_reg)
    var svr_preds = svr.predict(X_test)
```

### Naive Bayes (MultinomialNB, BernoulliNB, ComplementNB, CategoricalNB)

```mojo
from strata import (
    Matrix,
    CSRMatrix,
    MultinomialNB,
    BernoulliNB,
    ComplementNB,
    CategoricalNB,
)

def main() raises:
    # Text count classification (supports dense Matrix and sparse CSRMatrix)
    var mnb = MultinomialNB(alpha=1.0)
    mnb.fit(X_counts, y_train)
    var mnb_probs = mnb.predict_proba(X_counts)

    # Multivariate binary features with binarization threshold
    var bnb = BernoulliNB(alpha=1.0, binarize=0.0)
    bnb.fit(X_binary, y_train)
    var bnb_preds = bnb.predict(X_binary)

    # Imbalanced text classification via complement statistics
    var cnb = ComplementNB(alpha=1.0, norm=True)
    cnb.fit(X_counts, y_train)
    var cnb_preds = cnb.predict(X_counts)

    # Discrete integer-coded categorical features
    var cat_nb = CategoricalNB(alpha=1.0)
    cat_nb.fit(X_cats, y_train)
    var cat_probs = cat_nb.predict_proba(X_cats)
```

### Gaussian Mixture Models (GaussianMixture)

```mojo
from strata import Matrix, GaussianMixture

def main() raises:
    var gmm = GaussianMixture(
        n_components=3, covariance_type="full", random_state=42
    )
    gmm.fit(X_train)
    var labels = gmm.predict(X_test)
    var probs = gmm.predict_proba(X_test)
    var bic_val = gmm.bic(X_train)
    var drawn = gmm.sample(n_samples=100, random_state=42)
```

### Model Persistence & Serialization

```mojo
from strata import dump, load, LinearRegression, Matrix

def main() raises:
    var reg = LinearRegression(solver="cholesky")
    reg.fit(X_train, y_train)

    # Save fitted model to disk
    dump(reg, "model.strata")

    # Load model back with exact type inference and fitted state intact
    var loaded_reg = load[LinearRegression]("model.strata")
    var preds = loaded_reg.predict(X_test)
```

---

## Implemented Modules

- **`strata.core`**:
  - `Matrix[dtype]`: Dense 2D row-major matrix.
  - `MatrixView[dtype, origin]`: Zero-copy strided 2D view.
  - `CSRMatrix[dtype]`, `CSCMatrix[dtype]`: Compressed sparse row/column matrices with `spmv`, `spmm`, `spgemm`, `sddmm`.
  - `linalg`: SIMD `gemm`, `dense_dot_vec`, and LAPACK bindings (`svd`, `eigh`, `qr`, `cholesky`, `lstsq`, `solve`, `inv`).
  - `dataset`: `Dataset` container for features, targets, and metadata.
  - `interop`: NumPy and SciPy sparse conversions.
- **`strata.linear_model`**: `LinearRegression`, `Ridge`, `Lasso` (coordinate descent), `ElasticNet`, `LogisticRegression` (binary and multinomial), `SGDRegressor`, `SGDClassifier`.
- **`strata.svm`**: `LinearSVC` (L1/L2 hinge loss classification via Dual Coordinate Descent), `LinearSVR` (epsilon-insensitive loss regression with active set shrinking).
- **`strata.naive_bayes`**: `GaussianNB` (adaptive variance smoothing), `MultinomialNB` (discrete counts with dense/sparse CSR acceleration), `BernoulliNB` (multivariate binary models with binarization), `ComplementNB` (imbalanced text classification), `CategoricalNB` (integer-coded categorical feature likelihoods with Laplace smoothing and `min_categories`).
- **`strata.mixture`**: `GaussianMixture` (Expectation-Maximization density estimation and soft clustering with `full`, `tied`, `diag`, and `spherical` covariances, `predict_proba`, `score_samples`, `aic`/`bic`, `sample`), `GaussianSample`.
- **`strata.tree`**: `DecisionTreeClassifier`, `DecisionTreeRegressor` (with Gini, Entropy, MSE, MAE criteria).
- **`strata.ensemble`**: `VotingClassifier` (weighted hard or soft voting), `VotingRegressor` (weighted mean predictions), `RandomForestClassifier`, `RandomForestRegressor` (with OOB evaluation and soft voting), `BaggingClassifier`, `BaggingRegressor` (bootstrap aggregating meta-estimators over arbitrary base estimators), `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` (with UInt8 binning, histogram subtraction, and early stopping).
- **`strata.compose`**: `ColumnTransformer` (heterogeneous feature transformers applied to designated subsets of columns with configurable remainder routing).
- **`strata.io`**: `BufferWriter`, `BufferReader`, `Serializable`, `dump`, `load`, `dumps`, `loads` (zero-copy, endian-safe binary model persistence).
- **`strata.neighbors`**: `NearestNeighbors`, `KNeighborsClassifier`, `KNeighborsRegressor`, `KDTree`, and distance metrics (`euclidean`, `manhattan`, `chebyshev`, `minkowski`, `cosine`, `pairwise_distances`).
- **`strata.decomposition`**: `PCA` (with whitening and sign-flip), `TruncatedSVD` (dense and sparse CSR via SpMM).
- **`strata.cluster`**: `KMeans` (k-means++, Lloyd's algorithm, distance-space transforms), `MiniBatchKMeans` (streaming online updates, EWMA inertia smoothing, `partial_fit`), `KModes` (categorical mode clustering with Cao, Huang, and random initialization and lossless feature/centroid encoding), `DBSCAN` (spatial density clustering, core sample indexing, non-parametric noise rejection), `OPTICS` (reachability ordering with xi-steepness and DBSCAN-style cluster extraction, `cluster_optics_xi`, `cluster_optics_dbscan`).
- **`strata.preprocessing`**: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `Normalizer`, `OneHotEncoder`, `OrdinalEncoder`, `LabelEncoder`, `SimpleImputer`, `Binarizer`, `PolynomialFeatures`.
- **`strata.model_selection`**: `train_test_split`, `KFold`, `StratifiedKFold`, `TimeSeriesSplit`, `ShuffleSplit`, `StratifiedShuffleSplit`, `cross_val_score`, `cross_val_predict`, `cross_validate`, `GridSearchRegressor`, `GridSearchClassifier`, `RandomizedSearchRegressor`, `RandomizedSearchClassifier`.
- **`strata.metrics`**:
  - Regression: `mean_squared_error`, `root_mean_squared_error`, `mean_absolute_error`, `r2_score`.
  - Classification: `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `roc_auc_score`, `log_loss`.
  - Clustering: `silhouette_score`.
- **`strata.base`**: `Transformer`, `Regressor`, `Classifier`, `Clusterer`, and composable `Pipeline` structs.

---

## Development

```bash
# Run test suite
pixi run test-all

# Format code
pixi run format

# Compile package
pixi run build
```

See [CONTRIBUTING.md](./CONTRIBUTING.md) for development setup, coding conventions, and the project roadmap.

---

*The project logo was generated using AI assistance. The software code is licensed under the MIT License, but the logo artwork is distributed as-is without copyright protection.*
