# Strata vs. Scikit-Learn Benchmark Suite

**Date**: 2026-12-08 23:30:56  
**Workload Scale**: `SMALL`  
**Threads**: 1 (BLAS / OpenMP baseline)  
**Methodology**: Identical shared binary datasets generated once per suite, matched hyperparameters and solver choices, dedicated warmup iterations, nanosecond monotonic timing (`perf_counter_ns`), median execution time across iterations, and real output parity checks (accuracy, $R^2$, inertia, explained variance, mean neighbor distance, or Frobenius/L2 norm).

---

## Executive Summary

- **Total Benchmarks Evaluated**: 68
- **Overall Geometric Mean Speedup**: **1.31x**
- **Strata Faster (≥ 1.05x)**: **45** (66.2%)
- **Equivalent / Parity (0.95x - 1.05x)**: **5**
- **Scikit-Learn Faster (< 0.95x)**: **18**

## 1. Model Training & Fitting Performance (`fit`)

> **Category Summary**: Geometric Mean Speedup = **1.00x** (17/32 benchmarks faster in Strata)

| Estimator / Component | Phase | Workload (N x D) | Strata Median | Scikit-Learn Median | Speedup | Throughput (Strata) | Parity / Quality Metric |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `LinearRegression` | `fit` | 10,000 x 20 | 1.70 ms | 2.10 ms | **1.23x** | 5,878,131 samples/s | r2_score: 1.0000 (Exact) |
| `Ridge` | `fit` | 10,000 x 20 | 711.5 µs | 774.8 µs | **1.09x** | 14,054,992 samples/s | r2_score: 1.0000 (Exact) |
| `Lasso` | `fit` | 10,000 x 20 | 754.4 µs | 780.1 µs | 1.03x (parity) | 13,255,901 samples/s | r2_score: 1.0000 (Exact) |
| `ElasticNet` | `fit` | 10,000 x 20 | 743.3 µs | 787.7 µs | **1.06x** | 13,452,975 samples/s | r2_score: 1.0000 (Exact) |
| `LogisticRegression` | `fit` | 10,000 x 20 | 18.74 ms | 3.09 ms | 0.16x | 533,524 samples/s | accuracy: 1.0000 (Exact) |
| `SGDRegressor` | `fit` | 10,000 x 20 | 6.37 ms | 3.64 ms | 0.57x | 1,569,290 samples/s | r2_score: 1.0000 (Exact) |
| `SGDClassifier` | `fit` | 10,000 x 20 | 3.23 ms | 2.71 ms | 0.84x | 3,094,036 samples/s | accuracy: 1.0000 (Exact) |
| `LinearSVC` | `fit` | 10,000 x 20 | 275.11 ms | 4.06 ms | 0.01x | 36,349 samples/s | accuracy: 1.0000 (Exact) |
| `LinearSVR` | `fit` | 10,000 x 20 | 919.58 ms | 357.25 ms | 0.39x | 10,875 samples/s | r2_score: 1.0000 (Exact) |
| `DecisionTreeClassifier` | `fit` | 10,000 x 15 | 7.31 ms | 8.83 ms | **1.21x** | 1,368,144 samples/s | accuracy: 1.0000 (Exact) |
| `DecisionTreeRegressor` | `fit` | 10,000 x 15 | 53.36 ms | 63.41 ms | **1.19x** | 187,406 samples/s | r2_score: 0.9063 (Exact) |
| `RandomForestClassifier` | `fit` | 10,000 x 15 | 40.50 ms | 35.45 ms | 0.88x | 246,919 samples/s | accuracy: 1.0000 (Exact) |
| `RandomForestRegressor` | `fit` | 10,000 x 15 | 251.69 ms | 171.90 ms | 0.68x | 39,732 samples/s | r2_score: 0.9137 vs 0.9168 (Δ=3.1e-03) |
| `HistGradientBoostingClassifier` | `fit` | 10,000 x 15 | 84.33 ms | 29.74 ms | 0.35x | 118,588 samples/s | accuracy: 1.0000 (Exact) |
| `HistGradientBoostingRegressor` | `fit` | 10,000 x 15 | 85.55 ms | 59.10 ms | 0.69x | 116,892 samples/s | r2_score: 0.8154 vs 0.9082 (Δ=9.3e-02) |
| `KMeans` | `fit` | 10,000 x 20 | 8.23 ms | 6.63 ms | 0.81x | 1,215,770 samples/s | inertia: 66500.9246 (Exact) |
| `MiniBatchKMeans` | `fit` | 10,000 x 20 | 3.28 ms | 6.13 ms | **1.87x** | 3,050,920 samples/s | inertia: 319523.5911 vs 66539.5165 (Δ=2.5e+05) |
| `DBSCAN` | `fit` | 5,000 x 20 | 575.21 ms | 33.87 ms | 0.06x | 8,693 samples/s | n_clusters: 34.0000 (Exact) |
| `PCA` | `fit` | 10,000 x 20 | 294.6 µs | 525.9 µs | **1.79x** | 33,948,826 samples/s | explained_variance_ratio_0: 0.9770 (Exact) |
| `TruncatedSVD_CSR` | `fit` | 10,000 x 20 | 3.42 ms | 7.38 ms | **2.16x** | 2,923,175 samples/s | singular_values_sum: 2492.0072 vs 2485.7940 (Δ=6.2e+00) |
| `NearestNeighbors` | `fit` | 5,000 x 15 | 134.1 µs | 134.6 µs | 1.00x (parity) | 37,291,169 samples/s | mean_dist: 1.3869 (Exact) |
| `KNeighborsClassifier` | `fit` | 5,000 x 15 | 135.0 µs | 317.9 µs | **2.36x** | 37,041,976 samples/s | accuracy: 1.0000 (Exact) |
| `KNeighborsRegressor` | `fit` | 5,000 x 15 | 143.5 µs | 140.8 µs | 0.98x (parity) | 34,853,407 samples/s | r2_score: 0.8887 (Exact) |
| `StandardScaler` | `fit` | 50,000 x 30 | 3.09 ms | 5.47 ms | **1.77x** | 16,205,244 samples/s | fro_norm: 1224.7449 (Exact) |
| `MinMaxScaler` | `fit` | 50,000 x 30 | 2.01 ms | 3.47 ms | **1.72x** | 24,819,968 samples/s | fro_norm: 731.4126 (Exact) |
| `RobustScaler` | `fit` | 50,000 x 30 | 73.38 ms | 26.57 ms | 0.36x | 681,425 samples/s | fro_norm: 837.5089 (Exact) |
| `PolynomialFeatures_d2` | `fit` | 50,000 x 10 | 126.8 µs | 440.4 µs | **3.47x** | 394,362,198 samples/s | fro_norm: 108685.1634 (Exact) |
| `GaussianNB` | `fit` | 20,000 x 30 | 318.5 µs | 3.23 ms | **10.13x** | 62,801,250 samples/s | accuracy: 1.0000 (Exact) |
| `MultinomialNB` | `fit` | 20,000 x 30 | 217.2 µs | 1.62 ms | **7.47x** | 92,099,689 samples/s | accuracy: 1.0000 (Exact) |
| `MultinomialNB_CSR` | `fit` | 20,000 x 30 | 918.5 µs | 1.41 ms | **1.54x** | 21,773,969 samples/s | accuracy: 1.0000 (Exact) |
| `BernoulliNB` | `fit` | 20,000 x 30 | 2.30 ms | 5.97 ms | **2.60x** | 8,704,478 samples/s | accuracy: 0.9948 (Exact) |
| `ComplementNB` | `fit` | 20,000 x 30 | 225.8 µs | 1.58 ms | **7.01x** | 88,584,552 samples/s | accuracy: 1.0000 (Exact) |

## 2. Model Inference & Transformation Throughput (`predict`, `transform`, `query`)

> **Category Summary**: Geometric Mean Speedup = **1.83x** (26/31 benchmarks faster in Strata)

| Estimator / Component | Phase | Workload (N x D) | Strata Median | Scikit-Learn Median | Speedup | Throughput (Strata) | Parity / Quality Metric |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `LinearRegression` | `predict` | 10,000 x 20 | 25.1 µs | 141.3 µs | **5.63x** | 397,978,270 samples/s | r2_score: 1.0000 (Exact) |
| `Ridge` | `predict` | 10,000 x 20 | 25.0 µs | 96.3 µs | **3.85x** | 400,368,339 samples/s | r2_score: 1.0000 (Exact) |
| `Lasso` | `predict` | 10,000 x 20 | 24.6 µs | 121.1 µs | **4.92x** | 406,239,844 samples/s | r2_score: 1.0000 (Exact) |
| `ElasticNet` | `predict` | 10,000 x 20 | 24.6 µs | 132.7 µs | **5.39x** | 406,404,942 samples/s | r2_score: 1.0000 (Exact) |
| `LogisticRegression` | `predict` | 10,000 x 20 | 118.2 µs | 154.9 µs | **1.31x** | 84,587,341 samples/s | accuracy: 1.0000 (Exact) |
| `SGDRegressor` | `predict` | 10,000 x 20 | 24.8 µs | 103.6 µs | **4.17x** | 403,128,275 samples/s | r2_score: 1.0000 (Exact) |
| `SGDClassifier` | `predict` | 10,000 x 20 | 114.0 µs | 161.3 µs | **1.41x** | 87,693,913 samples/s | accuracy: 1.0000 (Exact) |
| `LinearSVC` | `predict` | 10,000 x 20 | 163.4 µs | 220.0 µs | **1.35x** | 61,197,263 samples/s | accuracy: 1.0000 (Exact) |
| `LinearSVR` | `predict` | 10,000 x 20 | 148.4 µs | 544.2 µs | **3.67x** | 67,364,110 samples/s | r2_score: 1.0000 (Exact) |
| `DecisionTreeClassifier` | `predict` | 10,000 x 15 | 57.5 µs | 181.7 µs | **3.16x** | 174,009,884 samples/s | accuracy: 1.0000 (Exact) |
| `DecisionTreeRegressor` | `predict` | 10,000 x 15 | 557.2 µs | 1.16 ms | **2.08x** | 17,948,423 samples/s | r2_score: 0.9063 (Exact) |
| `RandomForestClassifier` | `predict` | 10,000 x 15 | 1.61 ms | 1.31 ms | 0.82x | 6,202,377 samples/s | accuracy: 1.0000 (Exact) |
| `RandomForestRegressor` | `predict` | 10,000 x 15 | 10.77 ms | 12.59 ms | **1.17x** | 928,632 samples/s | r2_score: 0.9137 vs 0.9168 (Δ=3.1e-03) |
| `HistGradientBoostingClassifier` | `predict` | 10,000 x 15 | 4.42 ms | 6.56 ms | **1.48x** | 2,260,524 samples/s | accuracy: 1.0000 (Exact) |
| `HistGradientBoostingRegressor` | `predict` | 10,000 x 15 | 3.97 ms | 12.08 ms | **3.04x** | 2,519,219 samples/s | r2_score: 0.8154 vs 0.9082 (Δ=9.3e-02) |
| `KMeans` | `predict` | 10,000 x 20 | 410.2 µs | 296.7 µs | 0.72x | 24,377,342 samples/s | inertia: 66500.9246 (Exact) |
| `MiniBatchKMeans` | `predict` | 10,000 x 20 | 303.7 µs | 250.8 µs | 0.83x | 32,924,195 samples/s | inertia: 319523.5911 vs 66539.5165 (Δ=2.5e+05) |
| `PCA` | `transform` | 10,000 x 20 | 113.8 µs | 170.4 µs | **1.50x** | 87,871,146 samples/s | explained_variance_ratio_0: 0.9770 (Exact) |
| `TruncatedSVD_CSR` | `transform` | 10,000 x 20 | 320.9 µs | 349.9 µs | **1.09x** | 31,167,212 samples/s | singular_values_sum: 2492.0072 vs 2485.7940 (Δ=6.2e+00) |
| `NearestNeighbors` | `kneighbors` | 500 x 15 | 3.71 ms | 5.05 ms | **1.36x** | 134,779 samples/s | mean_dist: 1.3869 (Exact) |
| `KNeighborsClassifier` | `predict` | 500 x 15 | 3.90 ms | 5.36 ms | **1.37x** | 128,093 samples/s | accuracy: 1.0000 (Exact) |
| `KNeighborsRegressor` | `predict` | 500 x 15 | 6.06 ms | 5.09 ms | 0.84x | 82,487 samples/s | r2_score: 0.8887 (Exact) |
| `StandardScaler` | `transform` | 50,000 x 30 | 988.6 µs | 2.60 ms | **2.63x** | 50,576,624 samples/s | fro_norm: 1224.7449 (Exact) |
| `MinMaxScaler` | `transform` | 50,000 x 30 | 539.9 µs | 2.28 ms | **4.23x** | 92,604,597 samples/s | fro_norm: 731.4126 (Exact) |
| `RobustScaler` | `transform` | 50,000 x 30 | 1.80 ms | 4.31 ms | **2.39x** | 27,711,056 samples/s | fro_norm: 837.5089 (Exact) |
| `PolynomialFeatures_d2` | `transform` | 50,000 x 10 | 10.44 ms | 10.64 ms | 1.02x (parity) | 4,787,097 samples/s | fro_norm: 108685.1634 (Exact) |
| `GaussianNB` | `predict` | 20,000 x 30 | 3.65 ms | 5.24 ms | **1.43x** | 5,472,817 samples/s | accuracy: 1.0000 (Exact) |
| `MultinomialNB` | `predict` | 20,000 x 30 | 437.1 µs | 543.9 µs | **1.24x** | 45,757,481 samples/s | accuracy: 1.0000 (Exact) |
| `MultinomialNB_CSR` | `predict` | 20,000 x 30 | 310.2 µs | 384.9 µs | **1.24x** | 64,478,690 samples/s | accuracy: 1.0000 (Exact) |
| `BernoulliNB` | `predict` | 20,000 x 30 | 2.49 ms | 4.61 ms | **1.85x** | 8,019,330 samples/s | accuracy: 0.9948 (Exact) |
| `ComplementNB` | `predict` | 20,000 x 30 | 385.3 µs | 466.3 µs | **1.21x** | 51,902,082 samples/s | accuracy: 1.0000 (Exact) |

## 3. Low-Level Linear Algebra & Sparse Kernels (`gemm`, `spmv`, `spmm`)

> **Category Summary**: Geometric Mean Speedup = **0.99x** (2/5 benchmarks faster in Strata)

| Estimator / Component | Phase | Workload (N x D) | Strata Median | Scikit-Learn Median | Speedup | Throughput (Strata) | Parity / Quality Metric |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Dense_GEMM` | `matmul` | 512 x 512 | 4.22 ms | 4.26 ms | 1.01x (parity) | 121,437 samples/s | fro_norm: 15427.4232 (Exact) |
| `Dense_Dot_Vec` | `matvec` | 50,000 x 50 | 668.2 µs | 849.9 µs | **1.27x** | 74,832,375 samples/s | l2_norm: 2115.3839 (Exact) |
| `Sparse_SpMV` | `matvec` | 10,000 x 10000 | 161.3 µs | 77.7 µs | 0.48x | 61,980,142 samples/s | l2_norm: 2966.0313 (Exact) |
| `Sparse_SpMM` | `matmul` | 2,000 x 64 | 237.3 µs | 440.0 µs | **1.85x** | 8,428,718 samples/s | fro_norm: 10582.0050 (Exact) |
| `Sparse_SpGEMM` | `matmul` | 2,000 x 2000 | 804.7 µs | 683.2 µs | 0.85x | 2,485,321 samples/s | fro_norm: 15072.7859 (Exact) |

