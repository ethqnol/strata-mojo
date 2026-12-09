---
title: Getting Started with Strata
description: Install Strata with Pixi, configure LAPACK/BLAS execution, and run your first Mojo machine learning models.
sidebar:
  order: 1
---

Strata is a native machine learning and linear algebra library for Mojo. It provides scikit-learn compatible estimator APIs, dense and sparse matrix formats, and SIMD and LAPACK acceleration.

---

## 1. Installation

### Adding to an Existing Pixi Project

Install Strata from the official Modular Community channel on Prefix.dev:

```bash
pixi add strata --channel https://repo.prefix.dev/modular-community
```

Or add it directly to `pixi.toml`:

```toml
[workspace]
channels = [
    "https://repo.prefix.dev/modular-community",
    "https://conda.modular.com/max",
    "conda-forge"
]

[dependencies]
strata = ">=0.2.2"
mojo = ">=1.0.0"

# Task shortcut to automatically link LAPACK & BLAS shared libraries
[tasks]
start = "mojo run -Xlinker -L$CONDA_PREFIX/lib -Xlinker -llapack -Xlinker -lblas main.mojo"
```

:::note[Linking LAPACK & BLAS]
`pixi add strata` automatically installs `liblapack` and `libblas` into `$CONDA_PREFIX/lib/`. When calling LAPACK/BLAS-accelerated routines (`svd`, `qr`, `inv`, `eigh`, `cholesky`, `solve`, `lstsq`, `gemm`, `PCA`, `TruncatedSVD`, `LinearRegression`, `Ridge`, `LogisticRegression`, or `NearestNeighbors`), pass `-Xlinker -L$CONDA_PREFIX/lib -Xlinker -llapack -Xlinker -lblas` to `mojo run`, or define a task in `pixi.toml` as shown. See [Section 2](#2-execution-and-lapackblas-configuration) for complete details and the algorithm compatibility matrix.
:::

You can also develop Strata locally:

```bash
git clone https://github.com/ethqnol/strata-mojo.git
cd strata-mojo
pixi install
```

---

## 2. Execution and LAPACK/BLAS Configuration

Strata routines fall into two execution profiles:

1. **Pure Mojo Routines (Zero External Dependencies)**: Decision Trees, Random Forests, Gradient Boosting, SGD, Coordinate Descent (Lasso/ElasticNet), Logistic Regression, KMeans, MiniBatchKMeans, Nearest Neighbors, Scalers (Standard/MinMax/Robust), Encoders, ColumnTransformer, Naive Bayes, GaussianMixture, and Serialization. Run directly with `mojo run main.mojo`.
2. **LAPACK & BLAS Accelerated Solvers**: Matrix decompositions (`svd`, `qr`, `inv`, `eigh`, `cholesky`, `solve`, `solve_cholesky`, `lstsq`), `PCA`, `TruncatedSVD`, `LinearRegression`, and `Ridge`. Also provides hardware-accelerated BLAS matrix multiplication (`cblas_dgemm`/`cblas_sgemm`). Require linker flags pointing to Pixi's `liblapack.so` and `libblas.so`.

### Recommended: Set Up a Pixi Task

To avoid passing linker flags manually on every run, add a `start` task to your project's `pixi.toml`:

```toml
[tasks]
start = "mojo run -Xlinker -L$CONDA_PREFIX/lib -Xlinker -llapack -Xlinker -lblas main.mojo"
```

Run your application with:

```bash
pixi run start
```

### Algorithm Compatibility and Execution Matrix

| Category | Algorithm / Routine | Requires Linker Flags (`-llapack -lblas`) | Execution Command |
| :--- | :--- | :---: | :--- |
| **Ensemble & Trees** | `RandomForestClassifier`, `RandomForestRegressor` | No (Pure Mojo) | `mojo run main.mojo` |
| | `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` | No (Pure Mojo) | `mojo run main.mojo` |
| | `DecisionTreeClassifier`, `DecisionTreeRegressor` | No (Pure Mojo) | `mojo run main.mojo` |
| **Linear Models** | `Lasso`, `ElasticNet` (Coordinate Descent) | No (Pure Mojo) | `mojo run main.mojo` |
| | `SGDClassifier`, `SGDRegressor` | No (Pure Mojo) | `mojo run main.mojo` |
| | `LinearRegression` (all analytical solvers: `cholesky`, `qr`, `lstsq`, `solve`) | **Yes** (LAPACK) | `pixi run start` |
| | `Ridge` (all analytical solvers: `cholesky`, `svd`, `lsqr`, `solve`) | **Yes** (LAPACK) | `pixi run start` |
| | `LogisticRegression` (hardware GEMM gradient & inference engine) | **Yes** (BLAS) | `pixi run start` |
| **Decomposition** | `PCA`, `TruncatedSVD` (SVD eigensolvers) | **Yes** (LAPACK) | `pixi run start` |
| **Clustering & Mixture** | `KMeans`, `MiniBatchKMeans`, `GaussianMixture` | No (Pure Mojo) | `mojo run main.mojo` |
| **Nearest Neighbors**| `KDTree` (Spatial tree indexing) | No (Pure Mojo) | `mojo run main.mojo` |
| | `NearestNeighbors`, `KNeighborsClassifier`, `KNeighborsRegressor` (GEMM distance matrix) | **Yes** (BLAS) | `pixi run start` |
| **Preprocessing** | `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `Binarizer` | No (Pure Mojo) | `mojo run main.mojo` |
| | `OneHotEncoder`, `OrdinalEncoder`, `LabelEncoder`, `SimpleImputer`, `Normalizer` | No (Pure Mojo) | `mojo run main.mojo` |
| | `PolynomialFeatures`, `ColumnTransformer`, `Pipeline` | No (Pure Mojo) | `mojo run main.mojo` |
| **Model Selection** | `KFold`, `StratifiedKFold`, `ShuffleSplit`, `train_test_split` | No (Pure Mojo) | `mojo run main.mojo` |
| **Persistence** | `dump`, `load`, `dumps`, `loads` (Zero-copy binary serializer) | No (Pure Mojo) | `mojo run main.mojo` |
| **Linear Algebra** | Vector Ops, Dense Dot Product (`dense_dot_vec`), Sparse (`CSRMatrix`/`CSCMatrix`/`SpMV`/`SpMM`) | No (Pure Mojo) | `mojo run main.mojo` |
| | `svd`, `qr`, `inv`, `eigh`, `cholesky`, `solve`, `solve_cholesky`, `lstsq`, `gemm`, `syrk` | **Yes** (LAPACK/BLAS) | `pixi run start` |

---

## 3. Performance Benchmarks vs. Scikit-Learn

Selected single-threaded **SMALL-scale** (`N = 500–50,000`) results on identical shared datasets (`pixi run -e bench benchmark`; **68 total phases**, **1.31x** overall geometric mean: 45 faster, 5 at parity, 18 slower):

| Domain | Estimator / Routine | Phase | Strata Median | Scikit-Learn Median | Speedup | Parity / Precision |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Naive Bayes** | `GaussianNB` | `fit` | **318.5 µs** | 3.23 ms | **10.13x faster** | Exact Parity (`1.0000`) |
| | `MultinomialNB` | `fit` | **217.2 µs** | 1.62 ms | **7.47x faster** | Exact Parity (`1.0000`) |
| | `ComplementNB` | `fit` | **225.8 µs** | 1.58 ms | **7.01x faster** | Exact Parity (`1.0000`) |
| | `BernoulliNB` | `fit` | **2.30 ms** | 5.97 ms | **2.60x faster** | Exact Parity (`0.9948`) |
| **Linear Models** | `LinearRegression` | `predict` | **25.1 µs** | 141.3 µs | **5.63x faster** | Exact Parity ($R^2 = 1.0000$) |
| | `ElasticNet` | `predict` | **24.6 µs** | 132.7 µs | **5.39x faster** | Exact Parity ($R^2 = 1.0000$) |
| | `Lasso` | `predict` | **24.6 µs** | 121.1 µs | **4.92x faster** | Exact Parity ($R^2 = 1.0000$) |
| | `LinearSVR` | `predict` | **148.4 µs** | 544.2 µs | **3.67x faster** | Exact Parity ($R^2 = 1.0000$) |
| | `LinearRegression` | `fit` | **1.70 ms** | 2.10 ms | **1.23x faster** | Exact Parity ($R^2 = 1.0000$) |
| **Preprocessing** | `MinMaxScaler` | `transform` | **539.9 µs** | 2.28 ms | **4.23x faster** | Exact Frobenius Norm |
| | `PolynomialFeatures_d2` | `fit` | **126.8 µs** | 440.4 µs | **3.47x faster** | Exact Frobenius Norm |
| | `StandardScaler` | `transform` | **988.6 µs** | 2.60 ms | **2.63x faster** | Exact Frobenius Norm |
| | `RobustScaler` | `transform` | **1.80 ms** | 4.31 ms | **2.39x faster** | Exact Frobenius Norm |
| **Trees & Ensembles** | `DecisionTreeClassifier` | `predict` | **57.5 µs** | 181.7 µs | **3.16x faster** | Exact Parity (`1.0000`) |
| | `HistGradientBoostingRegressor` | `predict` | **3.97 ms** | 12.08 ms | **3.04x faster** | $R^2$: 0.815 vs 0.908 |
| | `DecisionTreeRegressor` | `predict` | **557.2 µs** | 1.16 ms | **2.08x faster** | Exact Parity ($R^2 = 0.9063$) |
| **Decomposition** | `TruncatedSVD_CSR` | `fit` | **3.42 ms** | 7.38 ms | **2.16x faster** | $\sum \sigma_i$: 2492.0 vs 2485.8 |
| | `PCA` | `fit` | **294.6 µs** | 525.9 µs | **1.79x faster** | Exact Var Ratio (`0.9770`) |
| | `PCA` | `transform` | **113.8 µs** | 170.4 µs | **1.50x faster** | Exact Var Ratio (`0.9770`) |
| **Neighbors & Kernels** | `KNeighborsClassifier` | `fit` | **135.0 µs** | 317.9 µs | **2.36x faster** | Exact Parity (`1.0000`) |
| | `Sparse_SpMM` | `matmul` | **237.3 µs** | 440.0 µs | **1.85x faster** | Exact Frobenius Norm |
| | `Dense_Dot_Vec` | `matvec` | **668.2 µs** | 849.9 µs | **1.27x faster** | Exact L2 Norm (`2115.38`) |

*See the full 68-benchmark table and analysis in the [Performance Benchmarks](/explanation/benchmarks/) guide.*

---

## 4. Code Examples

### Example A: Tree-Based Model (Pure Mojo)

Create `rf_example.mojo`:

```mojo
from strata import Matrix, RandomForestClassifier, accuracy_score

def main() raises:
    var X = Matrix[DType.float64](8, 2)
    X[0, 0] = -3.0; X[0, 1] = -2.0
    X[1, 0] = -2.0; X[1, 1] = -3.0
    X[2, 0] = -4.0; X[2, 1] = -2.5
    X[3, 0] = -2.5; X[3, 1] = -4.0
    X[4, 0] =  3.0; X[4, 1] =  2.0
    X[5, 0] =  2.0; X[5, 1] =  3.0
    X[6, 0] =  4.0; X[6, 1] =  2.5
    X[7, 0] =  2.5; X[7, 1] =  4.0

    var y: List[Scalar[DType.int32]] = [0, 0, 0, 0, 1, 1, 1, 1]

    var rf = RandomForestClassifier[DType.float64](n_estimators=20, max_depth=4, random_state=42)
    rf.fit(X, y)

    var preds = rf.predict(X)
    print("Training Accuracy:", accuracy_score(y, preds))
```

Run directly:

```bash
mojo run rf_example.mojo
```

---

### Example B: Linear Model & PCA (LAPACK Solvers)

Create `lapack_example.mojo`:

```mojo
from strata import Matrix, LinearRegression, PCA, dump, load

def main() raises:
    var X = Matrix[DType.float64](4, 2)
    X[0, 0] = 1.0; X[0, 1] = 1.0
    X[1, 0] = 1.0; X[1, 1] = 2.0
    X[2, 0] = 2.0; X[2, 1] = 2.0
    X[3, 0] = 2.0; X[3, 1] = 3.0
    var y: List[Scalar[DType.float64]] = [6.0, 8.0, 9.0, 11.0]

    # 1. Cholesky-accelerated Linear Regression
    var reg = LinearRegression(solver="cholesky")
    reg.fit(X, y)
    print("Fitted Intercept:", reg.intercept_)
    print("Fitted Coefficients:", reg.coef_[0], reg.coef_[1])

    # 2. SVD-accelerated Principal Component Analysis
    var pca = PCA(n_components=1)
    var X_trans = pca.fit_transform(X)
    print("Explained Variance Ratio:", pca.explained_variance_ratio_[0])

    # 3. Model Serialization
    dump(reg, "model.strata")
    var restored = load[LinearRegression[]]("model.strata")
    var preds = restored.predict(X)
    print("Restored Model Predictions:", preds[0], preds[1], preds[2], preds[3])
```

Run with linker flags:

```bash
pixi run mojo -Xlinker -L$CONDA_PREFIX/lib -Xlinker -llapack lapack_example.mojo
```

Or via your Pixi task:

```bash
pixi run start
```

---

## 5. Key Concepts

- **`Matrix[dtype]`**: Contiguous 2D dense matrix format with native SIMD layouts.
- **`fit(X, y)` and `predict(X)`**: Standard estimator lifecycle methods across all models.
- **`ColumnTransformer` & `Pipeline`**: Composable preprocessor chains with compile-time type safety.
- **`dump` / `load`**: Zero-copy binary serialization format.

For multi-stage preprocessing pipelines, see [Composing End-to-End ML Pipelines](/tutorials/end_to_end_pipeline/).
