# `HDBSCAN`

**Module**: [`strata.cluster`](index.md) &bull; **Kind**: `struct` &bull; **Traits**: `Clusterer, Copyable, Movable`  
**Source**: [`strata/cluster/hdbscan.mojo`](file:////home/ewu/Code/strata-mojo/strata/cluster/hdbscan.mojo)

```mojo
struct HDBSCAN[compute_dtype: DType = DType.float64](Clusterer, Copyable, Movable)
```

```mojo
from strata.cluster import HDBSCAN
```

**Hierarchical Density-Based Spatial Clustering of Applications with Noise.**

Builds the minimum spanning tree of the mutual reachability graph
$$
d_{mreach}(a, b) = \max\left(c_k(a), c_k(b), d(a, b) / \alpha\right)
$$
where $c_k(x)$ is the distance from $x$ to its min_samples-th nearest
neighbor (counting $x$). The tree is turned into a single-linkage hierarchy,
condensed so that every split leaves clusters of at least min_cluster_size
samples, and flat clusters are chosen by excess of mass (stability) or as
the condensed tree's leaves. Unlike DBSCAN, no global radius is needed and
clusters of different densities are found; samples outside every selected
cluster are noise (label -1).

---

## Parameters (Compile-Time)

| Parameter | Description |
| :--- | :--- |
| **`compute_dtype`** | Precision for coordinates. Default DType.float64. |

---

## Constructors

```mojo
def __init__(out self, min_cluster_size: Int = 5, min_samples: Int = -1, cluster_selection_epsilon: Float64 = 0.0, max_cluster_size: Int = 0, metric: String = "euclidean", p: Float64 = 2.0, alpha: Float64 = 1.0, algorithm: String = "auto", cluster_selection_method: String = "eom", allow_single_cluster: Bool = False)
```

Initialize HDBSCAN with hyperparameters.

| Argument | Type | Description |
| :--- | :--- | :--- |
| **`min_cluster_size`** | `Int` | Smallest cluster size (>= 2). Default 5. |
| **`min_samples`** | `Int` | Core-distance neighbor rank (>= 1), or -1. Default -1. |
| **`cluster_selection_epsilon`** | `Float64` | Merge threshold distance (>= 0). Default 0.0. |
| **`max_cluster_size`** | `Int` | Largest 'eom' cluster (>= 0, 0 = no limit). Default 0. |
| **`metric`** | `String` | Distance metric. Default 'euclidean'. |
| **`p`** | `Float64` | Minkowski order. Default 2.0. |
| **`alpha`** | `Float64` | Distance scaling (> 0). Default 1.0. |
| **`algorithm`** | `String` | 'auto', 'kd_tree', or 'brute'. Default 'auto'. |
| **`cluster_selection_method`** | `String` | 'eom' or 'leaf'. Default 'eom'. |
| **`allow_single_cluster`** | `Bool` | Allow the root as the only cluster. Default False. |

---

## Attributes

| Attribute | Description |
| :--- | :--- |
| **`labels_`** | Cluster label of each training sample; noise is -1. |
| **`probabilities_`** | Strength of each sample's membership in its cluster, in [0, 1]; 0 for noise. |
| **`n_features_in_`** | Number of features seen during fit. |
| **`is_fitted`** | Boolean flag indicating if estimator has been fitted. |

---

## Methods Overview

| Method | Description |
| :--- | :--- |
| [`HDBSCAN.copy()`](#copy) | Return a deep copy of the HDBSCAN instance. |
| [`HDBSCAN.fit()`](#fit) | Build the cluster hierarchy and extract flat clusters. |
| [`HDBSCAN.fit_predict()`](#fit_predict) | Fit HDBSCAN and return the cluster label of each training sample. |
| [`HDBSCAN.predict()`](#predict) | Assign new samples to the clusters of nearby training samples. |

---

## Method Details

### `HDBSCAN.copy()`

```mojo
def copy(self) -> Self
```
Return a deep copy of the HDBSCAN instance.

**Returns**: `Self`

---

### `HDBSCAN.fit()`

```mojo
def fit[in_dtype: DType](mut self, X: Matrix[in_dtype])
def fit[feat_dtype: DType, target_dtype: DType](mut self, dataset: Dataset[feat_dtype, target_dtype])
```
> **Overload Note**: This method supports multiple overloaded call signatures.

Build the cluster hierarchy and extract flat clusters.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **`X`** | `Matrix[in_dtype]` | Input matrix of shape $(N, D)$ with $N \ge 2$. |
| **`dataset`** | `Dataset[feat_dtype, target_dtype]` | Dataset container holding data records. *(Overloaded alternative)* |

---

### `HDBSCAN.fit_predict()`

```mojo
def fit_predict[in_dtype: DType](mut self, X: Matrix[in_dtype]) -> List[Int]
```
Fit HDBSCAN and return the cluster label of each training sample.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **`X`** | `Matrix[in_dtype]` | Input matrix of shape $(N, D)$. |

**Returns**: `List[Int]` — List[Int]: Cluster labels; noise is -1.

---

### `HDBSCAN.predict()`

```mojo
def predict[in_dtype: DType](self, X: Matrix[in_dtype]) -> List[Int]
def predict[feat_dtype: DType, target_dtype: DType](self, dataset: Dataset[feat_dtype, target_dtype]) -> List[Int]
```
> **Overload Note**: This method supports multiple overloaded call signatures.

Assign new samples to the clusters of nearby training samples.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **`X`** | `Matrix[in_dtype]` | Query matrix of shape $(M, D)$. |
| **`dataset`** | `Dataset[feat_dtype, target_dtype]` | Dataset container holding data records. *(Overloaded alternative)* |

**Returns**: `List[Int]` — List[Int]: Predicted labels; noise is -1.
---

## Example

```mojo
from strata.cluster import HDBSCAN
from strata.core import Matrix

var X = Matrix[DType.float64](10, 1)
for i in range(5):
    X[i, 0] = Float64(i) * 0.1
    X[i + 5, 0] = 10.0 + Float64(i) * 0.1

var hdb = HDBSCAN(min_cluster_size=3)
var labels = hdb.fit_predict(X)
# labels: [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
```
