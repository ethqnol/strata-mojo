from std.time import perf_counter_ns
from std.sys import argv
from strata import (
    Matrix,
    NearestNeighbors,
    KNeighborsClassifier,
    KNeighborsRegressor,
    accuracy_score,
    r2_score,
)
from benchmarks.mojo.bench_utils import (
    BenchTimer,
    load_matrix_f64,
    load_vector_f64,
    load_vector_i32,
    make_synthetic_regression,
    make_synthetic_classification,
    make_synthetic_blobs,
)


def run_nearest_neighbors(
    X: Matrix[DType.float64], warmups: Int, iters: Int
) raises:
    var query_samples = min(X.rows, 500)
    var X_query = X.slice_rows(0, query_samples).to_matrix()

    for _ in range(warmups):
        var nn = NearestNeighbors(
            n_neighbors=5, algorithm="brute", metric="euclidean"
        )
        nn.fit(X)
        _ = nn.kneighbors(X_query)

    var fit_timer = BenchTimer()
    var query_timer = BenchTimer()
    var mean_dist: Float64 = 0.0

    for _ in range(iters):
        var nn = NearestNeighbors(
            n_neighbors=5, algorithm="brute", metric="euclidean"
        )
        var t0 = perf_counter_ns()
        nn.fit(X)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var res = nn.kneighbors(X_query)
        var t3 = perf_counter_ns()
        query_timer.add(t3 - t2)

        var dists = res[0].copy()
        var total_dist: Float64 = 0.0
        for idx in range(len(dists.data)):
            total_dist += dists.data[idx]
        mean_dist = total_dist / Float64(len(dists.data))

    print(
        fit_timer.compute_stats(
            "NearestNeighbors", "fit", X.rows, X.cols, "mean_dist", mean_dist
        ).to_json()
    )
    print(
        query_timer.compute_stats(
            "NearestNeighbors",
            "kneighbors",
            query_samples,
            X.cols,
            "mean_dist",
            mean_dist,
        ).to_json()
    )


def run_kneighbors_classifier(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    var query_samples = min(X.rows, 500)
    var X_query = X.slice_rows(0, query_samples).to_matrix()
    var y_query = List[Scalar[DType.int32]](capacity=query_samples)
    for i in range(query_samples):
        y_query.append(y[i])

    for _ in range(warmups):
        var clf = KNeighborsClassifier(
            n_neighbors=5, algorithm="brute", metric="euclidean"
        )
        clf.fit(X, y)
        _ = clf.predict(X_query)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var clf = KNeighborsClassifier(
            n_neighbors=5, algorithm="brute", metric="euclidean"
        )
        var t0 = perf_counter_ns()
        clf.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = clf.predict(X_query)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_acc = accuracy_score(y_query, preds)

    print(
        fit_timer.compute_stats(
            "KNeighborsClassifier", "fit", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "KNeighborsClassifier",
            "predict",
            query_samples,
            X.cols,
            "accuracy",
            last_acc,
        ).to_json()
    )


def run_kneighbors_regressor(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    var query_samples = min(X.rows, 500)
    var X_query = X.slice_rows(0, query_samples).to_matrix()
    var y_query = List[Scalar[DType.float64]](capacity=query_samples)
    for i in range(query_samples):
        y_query.append(y[i])

    for _ in range(warmups):
        var reg = KNeighborsRegressor(
            n_neighbors=5, algorithm="brute", metric="euclidean"
        )
        reg.fit(X, y)
        _ = reg.predict(X_query)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_r2: Float64 = 0.0

    for _ in range(iters):
        var reg = KNeighborsRegressor(
            n_neighbors=5, algorithm="brute", metric="euclidean"
        )
        var t0 = perf_counter_ns()
        reg.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = reg.predict(X_query)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_r2 = r2_score(y_query, preds)

    print(
        fit_timer.compute_stats(
            "KNeighborsRegressor", "fit", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "KNeighborsRegressor",
            "predict",
            query_samples,
            X.cols,
            "r2_score",
            last_r2,
        ).to_json()
    )


def main() raises:
    var args = argv()
    var samples = 5000
    var features = 15
    var warmups = 1
    var iters = 3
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
    var clf_X: Matrix[DType.float64]
    var clf_y: List[Scalar[DType.int32]]
    var reg_X: Matrix[DType.float64]
    var reg_y: List[Scalar[DType.float64]]

    if data_dir != "":
        blobs_X = load_matrix_f64(data_dir + "/blobs_X.f64")
        clf_X = load_matrix_f64(data_dir + "/clf_X.f64")
        clf_y = load_vector_i32(data_dir + "/clf_y.i32")
        reg_X = load_matrix_f64(data_dir + "/reg_X.f64")
        reg_y = load_vector_f64(data_dir + "/reg_y.f64")
    else:
        blobs_X = make_synthetic_blobs(samples, features, n_clusters=5, seed=42)
        var c_data = make_synthetic_classification(
            samples, features, n_classes=2, seed=42
        )
        clf_X = c_data[0].copy()
        clf_y = c_data[1].copy()
        var r_data = make_synthetic_regression(samples, features, seed=42)
        reg_X = r_data[0].copy()
        reg_y = r_data[1].copy()

    run_nearest_neighbors(blobs_X, warmups, iters)
    run_kneighbors_classifier(clf_X, clf_y, warmups, iters)
    run_kneighbors_regressor(reg_X, reg_y, warmups, iters)
