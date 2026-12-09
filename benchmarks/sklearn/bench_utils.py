import math
import struct
import numpy as np
import scipy.sparse as sp


def compute_stats(
    benchmark,
    phase,
    samples,
    features,
    times_ns,
    metric_name="none",
    metric_val=0.0,
):
    n = len(times_ns)
    ms_list = [t / 1_000_000.0 for t in times_ns]
    mean_ms = sum(ms_list) / n
    min_ms = min(ms_list)
    max_ms = max(ms_list)
    sorted_ms = sorted(ms_list)
    if n % 2 == 1:
        median_ms = sorted_ms[n // 2]
    else:
        median_ms = (sorted_ms[n // 2 - 1] + sorted_ms[n // 2]) / 2.0

    sum_sq_diff = sum((x - mean_ms) ** 2 for x in ms_list)
    std_ms = math.sqrt(sum_sq_diff / n)
    throughput = (samples / median_ms) * 1000.0 if median_ms > 0 else 0.0

    return {
        "benchmark": benchmark,
        "phase": phase,
        "samples": samples,
        "features": features,
        "median_ms": median_ms,
        "mean_ms": mean_ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "std_ms": std_ms,
        "throughput_samples_per_sec": throughput,
        "metric_name": metric_name,
        "metric_val": float(metric_val),
        "iterations": n,
    }


def matrix_frobenius_norm(arr) -> float:
    return float(np.linalg.norm(arr))


def vector_l2_norm(arr) -> float:
    return float(np.linalg.norm(arr))


def save_matrix_f64(path, arr):
    a = np.ascontiguousarray(arr, dtype="<f8")
    with open(path, "wb") as f:
        f.write(struct.pack("<qq", a.shape[0], a.shape[1]))
        f.write(a.tobytes())


def load_matrix_f64(path):
    with open(path, "rb") as f:
        rows, cols = struct.unpack("<qq", f.read(16))
        arr = np.fromfile(f, dtype="<f8", count=rows * cols)
    return np.ascontiguousarray(arr.reshape((rows, cols)), dtype=np.float64)


def save_vector_f64(path, arr):
    a = np.ascontiguousarray(arr, dtype="<f8")
    with open(path, "wb") as f:
        f.write(struct.pack("<q", a.shape[0]))
        f.write(a.tobytes())


def load_vector_f64(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<q", f.read(8))
        arr = np.fromfile(f, dtype="<f8", count=n)
    return np.ascontiguousarray(arr, dtype=np.float64)


def save_vector_i32(path, arr):
    a = np.ascontiguousarray(arr, dtype="<i4")
    with open(path, "wb") as f:
        f.write(struct.pack("<q", a.shape[0]))
        f.write(a.tobytes())


def load_vector_i32(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<q", f.read(8))
        arr = np.fromfile(f, dtype="<i4", count=n)
    return np.ascontiguousarray(arr, dtype=np.int32)


def save_csr_f64(path, csr):
    mat = csr.tocsr()
    mat.sum_duplicates()
    mat.sort_indices()
    rows, cols = mat.shape
    nnz = mat.nnz
    with open(path, "wb") as f:
        f.write(struct.pack("<qqq", rows, cols, nnz))
        f.write(np.ascontiguousarray(mat.indptr, dtype="<i8").tobytes())
        f.write(np.ascontiguousarray(mat.indices, dtype="<i8").tobytes())
        f.write(np.ascontiguousarray(mat.data, dtype="<f8").tobytes())


def load_csr_f64(path):
    with open(path, "rb") as f:
        rows, cols, nnz = struct.unpack("<qqq", f.read(24))
        indptr = np.fromfile(f, dtype="<i8", count=rows + 1).astype(np.int64)
        indices = np.fromfile(f, dtype="<i8", count=nnz).astype(np.int64)
        data = np.fromfile(f, dtype="<f8", count=nnz).astype(np.float64)
    mat = sp.csr_matrix((data, indices, indptr), shape=(rows, cols), dtype=np.float64)
    mat.has_canonical_format = True
    return mat


def make_synthetic_regression(n_samples, n_features, seed=42):
    rng = np.random.RandomState(seed)
    weights = rng.randint(-1000, 1000, size=n_features) / 100.0
    X = rng.randint(-1000, 1000, size=(n_samples, n_features)) / 100.0
    dot_val = 2.5 + X.dot(weights)
    noise = rng.randint(-100, 100, size=n_samples) / 500.0
    y = dot_val + noise
    return np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(
        y, dtype=np.float64
    )


def make_synthetic_classification(n_samples, n_features, n_classes=2, seed=42):
    rng = np.random.RandomState(seed)
    centroids = np.zeros((n_classes, n_features), dtype=np.float64)
    for c in range(n_classes):
        centroids[c] = (c * 3.0) + (
            rng.randint(-100, 100, size=n_features)
        ) / 100.0

    X = np.zeros((n_samples, n_features), dtype=np.float64)
    y = np.zeros(n_samples, dtype=np.int32)
    for i in range(n_samples):
        c = i % n_classes
        y[i] = c
        offset = rng.randint(-1000, 1000, size=n_features) / 1000.0
        X[i] = centroids[c] + offset

    return np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(
        y, dtype=np.int32
    )


def make_synthetic_blobs(n_samples, n_features, n_clusters=5, seed=42):
    rng = np.random.RandomState(seed)
    centers = np.zeros((n_clusters, n_features), dtype=np.float64)
    for k in range(n_clusters):
        centers[k] = (k * 5.0) + (
            rng.randint(-100, 100, size=n_features)
        ) / 50.0

    X = np.zeros((n_samples, n_features), dtype=np.float64)
    for i in range(n_samples):
        k = i % n_clusters
        noise = rng.randint(-1000, 1000, size=n_features) / 1000.0
        X[i] = centers[k] + noise

    return np.ascontiguousarray(X, dtype=np.float64)


def make_synthetic_dense(rows, cols, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.uniform(-2.0, 2.0, size=(rows, cols))
    return np.ascontiguousarray(X, dtype=np.float64)


def make_synthetic_vector(n, seed=42):
    rng = np.random.RandomState(seed)
    v = rng.uniform(-2.0, 2.0, size=n)
    return np.ascontiguousarray(v, dtype=np.float64)


def make_synthetic_sparse(rows, cols, nnz_per_row=10, seed=42):
    rng = np.random.RandomState(seed)
    k = min(nnz_per_row, cols)
    indptr = np.arange(0, (rows + 1) * k, k, dtype=np.int64)
    indices = np.empty(rows * k, dtype=np.int64)
    for r in range(rows):
        indices[r * k : (r + 1) * k] = np.sort(
            rng.choice(cols, size=k, replace=False)
        )
    data = rng.randint(1, 1000, size=rows * k).astype(np.float64) / 100.0
    mat = sp.csr_matrix(
        (data, indices, indptr), shape=(rows, cols), dtype=np.float64
    )
    mat.has_canonical_format = True
    return mat


def make_synthetic_counts(n_samples, n_features, n_classes=3, seed=42):
    rng = np.random.RandomState(seed)
    X = np.zeros((n_samples, n_features), dtype=np.float64)
    y = np.zeros(n_samples, dtype=np.int32)
    for i in range(n_samples):
        c = i % n_classes
        y[i] = c
        for j in range(n_features):
            base_rate = 5 if (j % n_classes) == c else 1
            X[i, j] = float(rng.randint(0, base_rate * 3 + 1))
    return np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(
        y, dtype=np.int32
    )


def make_synthetic_sparse_counts(
    n_samples, n_features, n_classes=3, nnz_per_row=4, seed=42
):
    rng = np.random.RandomState(seed)
    k = min(max(2, nnz_per_row), n_features)
    y = np.array([i % n_classes for i in range(n_samples)], dtype=np.int32)

    class_cols = [
        np.array([j for j in range(n_features) if j % n_classes == c], dtype=np.int64)
        for c in range(n_classes)
    ]

    indptr = np.arange(0, (n_samples + 1) * k, k, dtype=np.int64)
    indices = np.empty(n_samples * k, dtype=np.int64)
    data = np.empty(n_samples * k, dtype=np.float64)

    for i in range(n_samples):
        c = int(y[i])
        preferred = class_cols[c]
        if len(preferred) >= k:
            cols_chosen = np.sort(rng.choice(preferred, size=k, replace=False))
            vals = rng.randint(3, 12, size=k).astype(np.float64)
        else:
            all_cols = rng.choice(n_features, size=k, replace=False)
            cols_chosen = np.sort(all_cols)
            vals = np.where(cols_chosen % n_classes == c, 8.0, 1.0)
        indices[i * k : (i + 1) * k] = cols_chosen
        data[i * k : (i + 1) * k] = vals

    mat = sp.csr_matrix(
        (data, indices, indptr), shape=(n_samples, n_features), dtype=np.float64
    )
    mat.has_canonical_format = True
    return mat, np.ascontiguousarray(y, dtype=np.int32)
