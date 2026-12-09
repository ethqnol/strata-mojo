import json
from pathlib import Path
import sys
import time
from sklearn.preprocessing import (
    MinMaxScaler,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_utils import (
    compute_stats,
    load_matrix_f64,
    make_synthetic_blobs,
    matrix_frobenius_norm,
)


def run_standard_scaler(X, warmups, iters):
    for _ in range(warmups):
        scaler = StandardScaler()
        scaler.fit(X)
        _ = scaler.transform(X)

    fit_times, trans_times = [], []
    last_out = None

    for _ in range(iters):
        scaler = StandardScaler()
        t0 = time.perf_counter_ns()
        scaler.fit(X)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        last_out = scaler.transform(X)
        t3 = time.perf_counter_ns()
        trans_times.append(t3 - t2)

    fro = matrix_frobenius_norm(last_out)
    print(json.dumps(compute_stats("StandardScaler", "fit", X.shape[0], X.shape[1], fit_times, "fro_norm", fro)))
    print(json.dumps(compute_stats("StandardScaler", "transform", X.shape[0], X.shape[1], trans_times, "fro_norm", fro)))


def run_minmax_scaler(X, warmups, iters):
    for _ in range(warmups):
        scaler = MinMaxScaler()
        scaler.fit(X)
        _ = scaler.transform(X)

    fit_times, trans_times = [], []
    last_out = None

    for _ in range(iters):
        scaler = MinMaxScaler()
        t0 = time.perf_counter_ns()
        scaler.fit(X)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        last_out = scaler.transform(X)
        t3 = time.perf_counter_ns()
        trans_times.append(t3 - t2)

    fro = matrix_frobenius_norm(last_out)
    print(json.dumps(compute_stats("MinMaxScaler", "fit", X.shape[0], X.shape[1], fit_times, "fro_norm", fro)))
    print(json.dumps(compute_stats("MinMaxScaler", "transform", X.shape[0], X.shape[1], trans_times, "fro_norm", fro)))


def run_robust_scaler(X, warmups, iters):
    for _ in range(warmups):
        scaler = RobustScaler()
        scaler.fit(X)
        _ = scaler.transform(X)

    fit_times, trans_times = [], []
    last_out = None

    for _ in range(iters):
        scaler = RobustScaler()
        t0 = time.perf_counter_ns()
        scaler.fit(X)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        last_out = scaler.transform(X)
        t3 = time.perf_counter_ns()
        trans_times.append(t3 - t2)

    fro = matrix_frobenius_norm(last_out)
    print(json.dumps(compute_stats("RobustScaler", "fit", X.shape[0], X.shape[1], fit_times, "fro_norm", fro)))
    print(json.dumps(compute_stats("RobustScaler", "transform", X.shape[0], X.shape[1], trans_times, "fro_norm", fro)))


def run_polynomial_features(X, warmups, iters):
    for _ in range(warmups):
        poly = PolynomialFeatures(degree=2, include_bias=True)
        poly.fit(X)
        _ = poly.transform(X)

    fit_times, trans_times = [], []
    last_out = None

    for _ in range(iters):
        poly = PolynomialFeatures(degree=2, include_bias=True)
        t0 = time.perf_counter_ns()
        poly.fit(X)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        last_out = poly.transform(X)
        t3 = time.perf_counter_ns()
        trans_times.append(t3 - t2)

    fro = matrix_frobenius_norm(last_out)
    print(json.dumps(compute_stats("PolynomialFeatures_d2", "fit", X.shape[0], X.shape[1], fit_times, "fro_norm", fro)))
    print(json.dumps(compute_stats("PolynomialFeatures_d2", "transform", X.shape[0], X.shape[1], trans_times, "fro_norm", fro)))


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
    features = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    warmups = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    data_dir = sys.argv[5] if len(sys.argv) > 5 else ""

    if data_dir:
        d = Path(data_dir)
        blobs_X = load_matrix_f64(str(d / "blobs_X.f64"))
        poly_X = load_matrix_f64(str(d / "poly_X.f64"))
    else:
        blobs_X = make_synthetic_blobs(samples, features, n_clusters=5, seed=42)
        poly_X = make_synthetic_blobs(samples, min(features, 10), n_clusters=3, seed=43)

    run_standard_scaler(blobs_X, warmups, iters)
    run_minmax_scaler(blobs_X, warmups, iters)
    run_robust_scaler(blobs_X, warmups, iters)
    run_polynomial_features(poly_X, warmups, iters)


if __name__ == "__main__":
    main()
