from std.time import perf_counter_ns
from std.sys import argv
from strata import (
    Matrix,
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    PolynomialFeatures,
)
from benchmarks.mojo.bench_utils import (
    BenchTimer,
    load_matrix_f64,
    make_synthetic_blobs,
    matrix_frobenius_norm,
)


def run_standard_scaler(
    X: Matrix[DType.float64], warmups: Int, iters: Int
) raises:
    for _ in range(warmups):
        var scaler = StandardScaler()
        scaler.fit(X)
        _ = scaler.transform(X)

    var fit_timer = BenchTimer()
    var trans_timer = BenchTimer()
    var last_out = Matrix[DType.float64](0, 0, 0.0)

    for _ in range(iters):
        var scaler = StandardScaler()
        var t0 = perf_counter_ns()
        scaler.fit(X)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var out = scaler.transform(X)
        var t3 = perf_counter_ns()
        trans_timer.add(t3 - t2)
        last_out = out^

    var fro = matrix_frobenius_norm(last_out)
    print(
        fit_timer.compute_stats(
            "StandardScaler", "fit", X.rows, X.cols, "fro_norm", fro
        ).to_json()
    )
    print(
        trans_timer.compute_stats(
            "StandardScaler", "transform", X.rows, X.cols, "fro_norm", fro
        ).to_json()
    )


def run_minmax_scaler(
    X: Matrix[DType.float64], warmups: Int, iters: Int
) raises:
    for _ in range(warmups):
        var scaler = MinMaxScaler()
        scaler.fit(X)
        _ = scaler.transform(X)

    var fit_timer = BenchTimer()
    var trans_timer = BenchTimer()
    var last_out = Matrix[DType.float64](0, 0, 0.0)

    for _ in range(iters):
        var scaler = MinMaxScaler()
        var t0 = perf_counter_ns()
        scaler.fit(X)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var out = scaler.transform(X)
        var t3 = perf_counter_ns()
        trans_timer.add(t3 - t2)
        last_out = out^

    var fro = matrix_frobenius_norm(last_out)
    print(
        fit_timer.compute_stats(
            "MinMaxScaler", "fit", X.rows, X.cols, "fro_norm", fro
        ).to_json()
    )
    print(
        trans_timer.compute_stats(
            "MinMaxScaler", "transform", X.rows, X.cols, "fro_norm", fro
        ).to_json()
    )


def run_robust_scaler(
    X: Matrix[DType.float64], warmups: Int, iters: Int
) raises:
    for _ in range(warmups):
        var scaler = RobustScaler()
        scaler.fit(X)
        _ = scaler.transform(X)

    var fit_timer = BenchTimer()
    var trans_timer = BenchTimer()
    var last_out = Matrix[DType.float64](0, 0, 0.0)

    for _ in range(iters):
        var scaler = RobustScaler()
        var t0 = perf_counter_ns()
        scaler.fit(X)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var out = scaler.transform(X)
        var t3 = perf_counter_ns()
        trans_timer.add(t3 - t2)
        last_out = out^

    var fro = matrix_frobenius_norm(last_out)
    print(
        fit_timer.compute_stats(
            "RobustScaler", "fit", X.rows, X.cols, "fro_norm", fro
        ).to_json()
    )
    print(
        trans_timer.compute_stats(
            "RobustScaler", "transform", X.rows, X.cols, "fro_norm", fro
        ).to_json()
    )


def run_polynomial_features(
    X: Matrix[DType.float64], warmups: Int, iters: Int
) raises:
    for _ in range(warmups):
        var poly = PolynomialFeatures(degree=2, include_bias=True)
        poly.fit(X)
        _ = poly.transform(X)

    var fit_timer = BenchTimer()
    var trans_timer = BenchTimer()
    var last_out = Matrix[DType.float64](0, 0, 0.0)

    for _ in range(iters):
        var poly = PolynomialFeatures(degree=2, include_bias=True)
        var t0 = perf_counter_ns()
        poly.fit(X)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var out = poly.transform(X)
        var t3 = perf_counter_ns()
        trans_timer.add(t3 - t2)
        last_out = out^

    var fro = matrix_frobenius_norm(last_out)
    print(
        fit_timer.compute_stats(
            "PolynomialFeatures_d2", "fit", X.rows, X.cols, "fro_norm", fro
        ).to_json()
    )
    print(
        trans_timer.compute_stats(
            "PolynomialFeatures_d2",
            "transform",
            X.rows,
            X.cols,
            "fro_norm",
            fro,
        ).to_json()
    )


def main() raises:
    var args = argv()
    var samples = 50000
    var features = 30
    var warmups = 2
    var iters = 5
    var data_dir = String("")

    if len(args) > 1:
        samples = Int(args[1])
    if len(args) > 2:
        features = Int(args[2])
    if len(args) > 3:
        warmups = Int(args[3])
    if len(args) > 4:
        iters = Int(args[4])
    if len(args) > 5:
        data_dir = String(args[5])

    var blobs_X: Matrix[DType.float64]
    var poly_X: Matrix[DType.float64]

    if data_dir != "":
        blobs_X = load_matrix_f64(data_dir + "/blobs_X.f64")
        poly_X = load_matrix_f64(data_dir + "/poly_X.f64")
    else:
        blobs_X = make_synthetic_blobs(samples, features, n_clusters=5, seed=42)
        poly_X = make_synthetic_blobs(
            samples, min(features, 10), n_clusters=3, seed=43
        )

    run_standard_scaler(blobs_X, warmups, iters)
    run_minmax_scaler(blobs_X, warmups, iters)
    run_robust_scaler(blobs_X, warmups, iters)
    run_polynomial_features(poly_X, warmups, iters)
