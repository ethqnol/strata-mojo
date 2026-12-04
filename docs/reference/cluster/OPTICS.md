# `OPTICS`

**Module**: [`strata.cluster`](index.md) &bull; **Kind**: `struct` &bull; **Traits**: `Clusterer, Copyable, Movable`  
**Source**: [`strata/cluster/optics.mojo`](file:////home/ewu/Code/strata-mojo/strata/cluster/optics.mojo)

```mojo
struct OPTICS[compute_dtype: DType = DType.float64](Clusterer, Copyable, Movable)
```

```mojo
from strata.cluster import OPTICS
```

**Ordering Points To Identify the Clustering Structure (OPTICS).**

Orders samples so that spatially close points become neighbors in the
ordering, and records for each sample its reachability distance:
$$
r(o) = \max\left(c(p), d(p, o)\right)
$$
where $p$ is the processed sample that last lowered $r(o)$ and $c(p)$ is the
distance from $p$ to its min_samples-th nearest neighbor (counting $p$).
Valleys in the reachability plot are clusters; they are extracted either
with the Xi steepness method or at a fixed DBSCAN radius eps.

---

## Parameters (Compile-Time)

| Parameter | Description |
| :--- | :--- |
| **`compute_dtype`** | Precision for coordinates. Default DType.float64. |

---

## Constructors

```mojo
def __init__(out self, min_samples: Int = 5, max_eps: Float64 = inf[DType.float64](), metric: String = "euclidean", p: Float64 = 2.0, cluster_method: String = "xi", eps: Float64 = -1.0, xi: Float64 = 0.05, predecessor_correction: Bool = True, min_cluster_size: Int = -1, algorithm: String = "auto")
```

Initialize OPTICS with hyperparameters.

| Argument | Type | Description |
| :--- | :--- | :--- |
| **`min_samples`** | `Int` | Neighborhood size for a core point (>= 2). Default 5. |
| **`max_eps`** | `Float64` | Largest neighborhood radius considered (>= 0). Default infinity. |
| **`metric`** | `String` | Distance metric. Default 'euclidean'. |
| **`p`** | `Float64` | Minkowski order. Default 2.0. |
| **`cluster_method`** | `String` | 'xi' or 'dbscan'. Default 'xi'. |
| **`eps`** | `Float64` | DBSCAN radius; negative means max_eps. Default -1.0. |
| **`xi`** | `Float64` | Boundary steepness in [0, 1]. Default 0.05. |
| **`predecessor_correction`** | `Bool` | Correct Xi clusters by predecessor. Default True. |
| **`min_cluster_size`** | `Int` | Minimum Xi cluster size (>= 2), or -1. Default -1. |
| **`algorithm`** | `String` | 'auto', 'kd_tree', or 'brute'. Default 'auto'. |

---

## Attributes

| Attribute | Description |
| :--- | :--- |
| **`labels_`** | Cluster label of each training sample; noise is -1. |
| **`reachability_`** | Reachability distance of each sample, indexed by sample. The first sample of every connected region is infinite. |
| **`ordering_`** | Sample indices in OPTICS order. |
| **`core_distances_`** | Core distance of each sample; infinite above max_eps. |
| **`predecessor_`** | Sample that set each reachability distance, or -1. |
| **`cluster_hierarchy_`** | Xi clusters as [start, end] rows of inclusive positions in ordering_, smaller clusters first. Empty for 'dbscan'. |
| **`n_features_in_`** | Number of features seen during fit. |
| **`is_fitted`** | Boolean flag indicating if estimator has been fitted. |

---

## Methods Overview

| Method | Description |
| :--- | :--- |
| [`OPTICS.copy()`](#copy) | Return a deep copy of the OPTICS instance. |
| [`OPTICS.fit()`](#fit) | Compute the OPTICS ordering and extract clusters. |
| [`OPTICS.fit_predict()`](#fit_predict) | Fit OPTICS and return the cluster label of each training sample. |
| [`OPTICS.predict()`](#predict) | Assign new samples to the clusters of nearby core samples. |

---

## Method Details

### `OPTICS.copy()`

```mojo
def copy(self) -> Self
```
Return a deep copy of the OPTICS instance.

**Returns**: `Self`

---

### `OPTICS.fit()`

```mojo
def fit[in_dtype: DType](mut self, X: Matrix[in_dtype])
def fit[feat_dtype: DType, target_dtype: DType](mut self, dataset: Dataset[feat_dtype, target_dtype])
```
> **Overload Note**: This method supports multiple overloaded call signatures.

Compute the OPTICS ordering and extract clusters.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **`X`** | `Matrix[in_dtype]` | Input matrix of shape $(N, D)$. |
| **`dataset`** | `Dataset[feat_dtype, target_dtype]` | Dataset container holding data records. *(Overloaded alternative)* |

---

### `OPTICS.fit_predict()`

```mojo
def fit_predict[in_dtype: DType](mut self, X: Matrix[in_dtype]) -> List[Int]
```
Fit OPTICS and return the cluster label of each training sample.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **`X`** | `Matrix[in_dtype]` | Input matrix of shape $(N, D)$. |

**Returns**: `List[Int]` — List[Int]: Cluster labels; noise is -1.

---

### `OPTICS.predict()`

```mojo
def predict[in_dtype: DType](self, X: Matrix[in_dtype]) -> List[Int]
def predict[feat_dtype: DType, target_dtype: DType](self, dataset: Dataset[feat_dtype, target_dtype]) -> List[Int]
```
> **Overload Note**: This method supports multiple overloaded call signatures.

Assign new samples to the clusters of nearby core samples.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **`X`** | `Matrix[in_dtype]` | Query matrix of shape $(M, D)$. |
| **`dataset`** | `Dataset[feat_dtype, target_dtype]` | Dataset container holding data records. *(Overloaded alternative)* |

**Returns**: `List[Int]` — List[Int]: Predicted labels; noise is -1.
---

## Example

```mojo
from strata.cluster import OPTICS
from strata.core import Matrix

var X = Matrix[DType.float64](8, 1)
for i in range(4):
    X[i, 0] = Float64(i)
    X[i + 4, 0] = Float64(i + 13)

var optics = OPTICS(min_samples=2)
var labels = optics.fit_predict(X)
# labels: [0, 0, 0, 0, 1, 1, 1, 1]
```
