import json
from pathlib import Path
import sys
import time
from sklearn.cluster import DBSCAN, KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA, TruncatedSVD

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_utils import (
    compute_stats,
    load_csr_f64,
    load_matrix_f64,
    make_synthetic_blobs,
    make_synthetic_sparse,
)


def run_kmeans(samples, features, warmups, iters, data_dir):
    X = (
        load_matrix_f64(str(Path(data_dir) / "blobs_k8_X.f64"))
        if data_dir
        else make_synthetic_blobs(samples, features, n_clusters=8, seed=42)
    )

    for _ in range(warmups):
        km = KMeans(
            n_clusters=8,
            init="k-means++",
            max_iter=100,
            n_init=3,
            tol=1e-4,
            algorithm="lloyd",
            random_state=42,
        )
        km.fit(X)
        _ = km.predict(X)

    fit_times, pred_times = [], []
    last_inertia = 0.0

    for _ in range(iters):
        km = KMeans(
            n_clusters=8,
            init="k-means++",
            max_iter=100,
            n_init=3,
            tol=1e-4,
            algorithm="lloyd",
            random_state=42,
        )
        t0 = time.perf_counter_ns()
        km.fit(X)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        _ = km.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_inertia = float(km.inertia_)

    print(json.dumps(compute_stats("KMeans", "fit", X.shape[0], X.shape[1], fit_times, "inertia", last_inertia)))
    print(json.dumps(compute_stats("KMeans", "predict", X.shape[0], X.shape[1], pred_times, "inertia", last_inertia)))


def run_minibatch_kmeans(samples, features, warmups, iters, data_dir):
    X = (
        load_matrix_f64(str(Path(data_dir) / "blobs_k8_X.f64"))
        if data_dir
        else make_synthetic_blobs(samples, features, n_clusters=8, seed=42)
    )

    for _ in range(warmups):
        mbk = MiniBatchKMeans(n_clusters=8, batch_size=256, max_iter=100, n_init=1, random_state=42)
        mbk.fit(X)
        _ = mbk.predict(X)

    fit_times, pred_times = [], []
    last_inertia = 0.0

    for _ in range(iters):
        mbk = MiniBatchKMeans(n_clusters=8, batch_size=256, max_iter=100, n_init=1, random_state=42)
        t0 = time.perf_counter_ns()
        mbk.fit(X)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        _ = mbk.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_inertia = float(mbk.inertia_)

    print(json.dumps(compute_stats("MiniBatchKMeans", "fit", X.shape[0], X.shape[1], fit_times, "inertia", last_inertia)))
    print(json.dumps(compute_stats("MiniBatchKMeans", "predict", X.shape[0], X.shape[1], pred_times, "inertia", last_inertia)))


def run_dbscan(samples, features, warmups, iters, data_dir):
    n_dbscan = min(samples, 5000)
    X = (
        load_matrix_f64(str(Path(data_dir) / "dbscan_X.f64"))
        if data_dir
        else make_synthetic_blobs(n_dbscan, features, n_clusters=5, seed=44)
    )

    for _ in range(warmups):
        db = DBSCAN(eps=2.0, min_samples=5, n_jobs=1)
        db.fit(X)

    fit_times = []
    last_n_clusters = 0.0

    for _ in range(iters):
        db = DBSCAN(eps=2.0, min_samples=5, n_jobs=1)
        t0 = time.perf_counter_ns()
        db.fit(X)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        unique_labels = set(db.labels_)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        last_n_clusters = float(n_clusters)

    print(json.dumps(compute_stats("DBSCAN", "fit", X.shape[0], X.shape[1], fit_times, "n_clusters", last_n_clusters)))


def run_pca(samples, features, warmups, iters, data_dir):
    X = (
        load_matrix_f64(str(Path(data_dir) / "blobs_k5_X.f64"))
        if data_dir
        else make_synthetic_blobs(samples, features, n_clusters=5, seed=43)
    )
    n_comp = min(5, X.shape[1])

    for _ in range(warmups):
        pca = PCA(n_components=n_comp)
        pca.fit(X)
        _ = pca.transform(X)

    fit_times, trans_times = [], []
    last_evr = 0.0

    for _ in range(iters):
        pca = PCA(n_components=n_comp)
        t0 = time.perf_counter_ns()
        pca.fit(X)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        _ = pca.transform(X)
        t3 = time.perf_counter_ns()
        trans_times.append(t3 - t2)

        last_evr = float(pca.explained_variance_ratio_[0])

    print(json.dumps(compute_stats("PCA", "fit", X.shape[0], X.shape[1], fit_times, "explained_variance_ratio_0", last_evr)))
    print(json.dumps(compute_stats("PCA", "transform", X.shape[0], X.shape[1], trans_times, "explained_variance_ratio_0", last_evr)))


def run_truncated_svd(samples, features, warmups, iters, data_dir):
    X_csr = (
        load_csr_f64(str(Path(data_dir) / "svd_X.csr"))
        if data_dir
        else make_synthetic_sparse(samples, features, nnz_per_row=min(10, features), seed=45)
    )
    n_comp = min(5, X_csr.shape[1])

    for _ in range(warmups):
        svd_model = TruncatedSVD(n_components=n_comp, random_state=42)
        svd_model.fit(X_csr)
        _ = svd_model.transform(X_csr)

    fit_times, trans_times = [], []
    sv_sum = 0.0

    for _ in range(iters):
        svd_model = TruncatedSVD(n_components=n_comp, random_state=42)
        t0 = time.perf_counter_ns()
        svd_model.fit(X_csr)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        _ = svd_model.transform(X_csr)
        t3 = time.perf_counter_ns()
        trans_times.append(t3 - t2)

        sv_sum = float(svd_model.singular_values_.sum())

    print(json.dumps(compute_stats("TruncatedSVD_CSR", "fit", X_csr.shape[0], X_csr.shape[1], fit_times, "singular_values_sum", sv_sum)))
    print(json.dumps(compute_stats("TruncatedSVD_CSR", "transform", X_csr.shape[0], X_csr.shape[1], trans_times, "singular_values_sum", sv_sum)))


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    features = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    warmups = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    data_dir = sys.argv[5] if len(sys.argv) > 5 else ""

    run_kmeans(samples, features, warmups, iters, data_dir)
    run_minibatch_kmeans(samples, features, warmups, iters, data_dir)
    run_dbscan(samples, features, warmups, iters, data_dir)
    run_pca(samples, features, warmups, iters, data_dir)
    run_truncated_svd(samples, features, warmups, iters, data_dir)


if __name__ == "__main__":
    main()
