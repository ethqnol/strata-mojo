import json
from pathlib import Path
import sys
import time
from sklearn.metrics import accuracy_score, r2_score
from sklearn.neighbors import (
    KNeighborsClassifier,
    KNeighborsRegressor,
    NearestNeighbors,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_utils import (
    compute_stats,
    load_matrix_f64,
    load_vector_f64,
    load_vector_i32,
    make_synthetic_blobs,
    make_synthetic_classification,
    make_synthetic_regression,
)


def run_nearest_neighbors(X, warmups, iters):
    query_samples = min(X.shape[0], 500)
    X_query = X[:query_samples]

    for _ in range(warmups):
        nn = NearestNeighbors(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
        nn.fit(X)
        _ = nn.kneighbors(X_query)

    fit_times, query_times = [], []
    mean_dist = 0.0

    for _ in range(iters):
        nn = NearestNeighbors(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
        t0 = time.perf_counter_ns()
        nn.fit(X)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        dists, _ = nn.kneighbors(X_query)
        t3 = time.perf_counter_ns()
        query_times.append(t3 - t2)

        mean_dist = float(dists.mean())

    print(json.dumps(compute_stats("NearestNeighbors", "fit", X.shape[0], X.shape[1], fit_times, "mean_dist", mean_dist)))
    print(json.dumps(compute_stats("NearestNeighbors", "kneighbors", query_samples, X.shape[1], query_times, "mean_dist", mean_dist)))


def run_kneighbors_classifier(X, y, warmups, iters):
    query_samples = min(X.shape[0], 500)
    X_query = X[:query_samples]
    y_query = y[:query_samples]

    for _ in range(warmups):
        clf = KNeighborsClassifier(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
        clf.fit(X, y)
        _ = clf.predict(X_query)

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        clf = KNeighborsClassifier(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
        t0 = time.perf_counter_ns()
        clf.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = clf.predict(X_query)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y_query, preds))

    print(json.dumps(compute_stats("KNeighborsClassifier", "fit", X.shape[0], X.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats("KNeighborsClassifier", "predict", query_samples, X.shape[1], pred_times, "accuracy", last_acc)))


def run_kneighbors_regressor(X, y, warmups, iters):
    query_samples = min(X.shape[0], 500)
    X_query = X[:query_samples]
    y_query = y[:query_samples]

    for _ in range(warmups):
        reg = KNeighborsRegressor(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
        reg.fit(X, y)
        _ = reg.predict(X_query)

    fit_times, pred_times = [], []
    last_r2 = 0.0

    for _ in range(iters):
        reg = KNeighborsRegressor(n_neighbors=5, algorithm="brute", metric="euclidean", n_jobs=1)
        t0 = time.perf_counter_ns()
        reg.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = reg.predict(X_query)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_r2 = float(r2_score(y_query, preds))

    print(json.dumps(compute_stats("KNeighborsRegressor", "fit", X.shape[0], X.shape[1], fit_times, "r2_score", last_r2)))
    print(json.dumps(compute_stats("KNeighborsRegressor", "predict", query_samples, X.shape[1], pred_times, "r2_score", last_r2)))


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    features = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    warmups = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    data_dir = sys.argv[5] if len(sys.argv) > 5 else ""

    if data_dir:
        d = Path(data_dir)
        blobs_X = load_matrix_f64(str(d / "blobs_X.f64"))
        clf_X = load_matrix_f64(str(d / "clf_X.f64"))
        clf_y = load_vector_i32(str(d / "clf_y.i32"))
        reg_X = load_matrix_f64(str(d / "reg_X.f64"))
        reg_y = load_vector_f64(str(d / "reg_y.f64"))
    else:
        blobs_X = make_synthetic_blobs(samples, features, n_clusters=5, seed=42)
        clf_X, clf_y = make_synthetic_classification(samples, features, n_classes=2, seed=42)
        reg_X, reg_y = make_synthetic_regression(samples, features, seed=42)

    run_nearest_neighbors(blobs_X, warmups, iters)
    run_kneighbors_classifier(clf_X, clf_y, warmups, iters)
    run_kneighbors_regressor(reg_X, reg_y, warmups, iters)


if __name__ == "__main__":
    main()
