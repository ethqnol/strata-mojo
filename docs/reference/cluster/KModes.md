# `KModes`

**Module**: [`strata.cluster`](index.md) &bull; **Kind**: `struct` &bull; **Traits**: `Clusterer, Copyable, Movable`  
**Source**: [`strata/cluster/kmodes.mojo`](file:////home/ewu/Code/strata-mojo/strata/cluster/kmodes.mojo)

```mojo
struct KModes[compute_dtype: DType = DType.float64](Clusterer, Copyable, Movable)
```

```mojo
from strata.cluster import KModes
```

**K-Modes clustering for categorical data.**

Partitions $N$ samples of categorical attributes into $K$ clusters by
minimizing the total matching dissimilarity between each sample and its
cluster mode (Huang, 1998):
$$
\min_{C} \sum_{i=1}^{N} \sum_{j=1}^{D} \mathbb{1}\left[x_{ij} \ne m_{c(i), j}\right]
$$
Each mode $m_c$ holds the most frequent value of every attribute among the
members of cluster $c$. Any finite value is a category label: two entries
belong to the same category exactly when they are equal.

---

## Parameters (Compile-Time)

| Parameter | Description |
| :--- | :--- |
| **`compute_dtype`** | Precision used to store category values. Default DType.float64. |

---

## Constructors

```mojo
def __init__(out self, n_clusters: Int = 8, max_iter: Int = 100, init: String = "cao", n_init: Int = 10, random_state: Int = 42)
```

Initialize KModes with hyperparameters.

| Argument | Type | Description |
| :--- | :--- | :--- |
| **`n_clusters`** | `Int` | Number of clusters to form. Default 8. |
| **`max_iter`** | `Int` | Maximum passes over the data per run. Default 100. |
| **`init`** | `String` | Initialization method ('cao', 'huang', 'random'). Default 'cao'. |
| **`n_init`** | `Int` | Number of runs with different seeds. Default 10. |
| **`random_state`** | `Int` | PRNG seed. Default 42. |

---

## Attributes

| Attribute | Description |
| :--- | :--- |
| **`cluster_centroids_`** | Cluster modes of shape $(K, D)$ in the original category values. Has fewer than n_clusters rows when X has fewer distinct rows than n_clusters. |
| **`labels_`** | Cluster index of each training sample. |
| **`cost_`** | Total matching dissimilarity of the training samples to their modes. |
| **`n_iter_`** | Number of passes run by the kept run. |
| **`epoch_costs_`** | Cost after initialization and after each pass of the kept run. |
| **`n_features_in_`** | Number of features seen during fit. |
| **`is_fitted`** | Boolean flag indicating if estimator has been fitted. |

---

## Methods Overview

| Method | Description |
| :--- | :--- |
| [`KModes.copy()`](#copy) | Return a deep copy of the KModes instance. |
| [`KModes.fit()`](#fit) | Compute cluster modes from categorical data. |
| [`KModes.predict()`](#predict) | Assign each sample to the mode with the fewest mismatched attributes. |
| [`KModes.fit_predict()`](#fit_predict) | Fit the model and return the cluster index of each training sample. |

---

## Method Details

### `KModes.copy()`

```mojo
def copy(self) -> Self
```
Return a deep copy of the KModes instance.

**Returns**: `Self`

---

### `KModes.fit()`

```mojo
def fit[in_dtype: DType](mut self, X: Matrix[in_dtype])
def fit[feat_dtype: DType, target_dtype: DType](mut self, dataset: Dataset[feat_dtype, target_dtype])
```
> **Overload Note**: This method supports multiple overloaded call signatures.

Compute cluster modes from categorical data.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **`X`** | `Matrix[in_dtype]` | Categorical matrix of shape $(N, D)$. |
| **`dataset`** | `Dataset[feat_dtype, target_dtype]` | Dataset container holding data records. *(Overloaded alternative)* |

---

### `KModes.predict()`

```mojo
def predict[in_dtype: DType](self, X: Matrix[in_dtype]) -> List[Int]
def predict[feat_dtype: DType, target_dtype: DType](self, dataset: Dataset[feat_dtype, target_dtype]) -> List[Int]
```
> **Overload Note**: This method supports multiple overloaded call signatures.

Assign each sample to the mode with the fewest mismatched attributes.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **`X`** | `Matrix[in_dtype]` | Categorical matrix of shape $(N, D)$. |
| **`dataset`** | `Dataset[feat_dtype, target_dtype]` | Dataset container holding data records. *(Overloaded alternative)* |

**Returns**: `List[Int]` — List[Int]: Cluster index of each sample.

---

### `KModes.fit_predict()`

```mojo
def fit_predict[in_dtype: DType](mut self, X: Matrix[in_dtype]) -> List[Int]
```
Fit the model and return the cluster index of each training sample.

| Parameter | Type | Description |
| :--- | :--- | :--- |
| **`X`** | `Matrix[in_dtype]` | Categorical matrix of shape $(N, D)$. |

**Returns**: `List[Int]` — List[Int]: Cluster index of each sample.
---

## Example

```mojo
from strata.cluster import KModes
from strata.core import Matrix

var X = Matrix[DType.float64](4, 2)
X[0, 0] = 0.0; X[0, 1] = 1.0
X[1, 0] = 0.0; X[1, 1] = 1.0
X[2, 0] = 2.0; X[2, 1] = 3.0
X[3, 0] = 2.0; X[3, 1] = 3.0

var km = KModes(n_clusters=2, init="cao")
var labels = km.fit_predict(X)
print(labels[0] == labels[1], labels[0] != labels[2])  # True True
```
