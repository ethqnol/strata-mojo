from std.time import perf_counter_ns
from std.sys import argv
from strata import (
    Matrix,
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    LogisticRegression,
    SGDRegressor,
    SGDClassifier,
    LinearSVC,
    LinearSVR,
    r2_score,
    accuracy_score,
)
from benchmarks.mojo.bench_utils import (
    BenchTimer,
    load_matrix_f64,
    load_vector_f64,
    load_vector_i32,
    make_synthetic_regression,
    make_synthetic_classification,
)


def run_linear_regression(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var reg = LinearRegression(solver="lstsq")
        reg.fit(X, y)
        _ = reg.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_r2: Float64 = 0.0

    for _ in range(iters):
        var reg = LinearRegression(solver="lstsq")
        var t0 = perf_counter_ns()
        reg.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = reg.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_r2 = r2_score(y, preds)

    print(
        fit_timer.compute_stats(
            "LinearRegression", "fit", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "LinearRegression", "predict", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )


def run_ridge(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var reg = Ridge(alpha=1.0, solver="cholesky")
        reg.fit(X, y)
        _ = reg.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_r2: Float64 = 0.0

    for _ in range(iters):
        var reg = Ridge(alpha=1.0, solver="cholesky")
        var t0 = perf_counter_ns()
        reg.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = reg.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_r2 = r2_score(y, preds)

    print(
        fit_timer.compute_stats(
            "Ridge", "fit", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "Ridge", "predict", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )


def run_lasso(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var reg = Lasso(alpha=0.1, max_iter=200, tol=1e-4)
        reg.fit(X, y)
        _ = reg.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_r2: Float64 = 0.0

    for _ in range(iters):
        var reg = Lasso(alpha=0.1, max_iter=200, tol=1e-4)
        var t0 = perf_counter_ns()
        reg.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = reg.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_r2 = r2_score(y, preds)

    print(
        fit_timer.compute_stats(
            "Lasso", "fit", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "Lasso", "predict", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )


def run_elastic_net(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var reg = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=200, tol=1e-4)
        reg.fit(X, y)
        _ = reg.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_r2: Float64 = 0.0

    for _ in range(iters):
        var reg = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=200, tol=1e-4)
        var t0 = perf_counter_ns()
        reg.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = reg.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_r2 = r2_score(y, preds)

    print(
        fit_timer.compute_stats(
            "ElasticNet", "fit", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "ElasticNet", "predict", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )


def run_logistic_regression(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var clf = LogisticRegression(C=1.0, max_iter=100, tol=1e-4)
        clf.fit(X, y)
        _ = clf.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var clf = LogisticRegression(C=1.0, max_iter=100, tol=1e-4)
        var t0 = perf_counter_ns()
        clf.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = clf.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_acc = accuracy_score(y, preds)

    print(
        fit_timer.compute_stats(
            "LogisticRegression", "fit", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "LogisticRegression",
            "predict",
            X.rows,
            X.cols,
            "accuracy",
            last_acc,
        ).to_json()
    )


def run_sgd_regressor(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var reg = SGDRegressor(max_iter=100, random_state=42)
        reg.fit(X, y)
        _ = reg.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_r2: Float64 = 0.0

    for _ in range(iters):
        var reg = SGDRegressor(max_iter=100, random_state=42)
        var t0 = perf_counter_ns()
        reg.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = reg.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_r2 = r2_score(y, preds)

    print(
        fit_timer.compute_stats(
            "SGDRegressor", "fit", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "SGDRegressor", "predict", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )


def run_sgd_classifier(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var clf = SGDClassifier(max_iter=100, random_state=42)
        clf.fit(X, y)
        _ = clf.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var clf = SGDClassifier(max_iter=100, random_state=42)
        var t0 = perf_counter_ns()
        clf.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = clf.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_acc = accuracy_score(y, preds)

    print(
        fit_timer.compute_stats(
            "SGDClassifier", "fit", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "SGDClassifier", "predict", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )


def run_linear_svc(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var clf = LinearSVC(
            dual=True, C=1.0, tol=1e-4, max_iter=1000, random_state=42
        )
        clf.fit(X, y)
        _ = clf.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var clf = LinearSVC(
            dual=True, C=1.0, tol=1e-4, max_iter=1000, random_state=42
        )
        var t0 = perf_counter_ns()
        clf.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = clf.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_acc = accuracy_score(y, preds)

    print(
        fit_timer.compute_stats(
            "LinearSVC", "fit", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "LinearSVC", "predict", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )


def run_linear_svr(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var reg = LinearSVR(
            dual=True,
            C=1.0,
            epsilon=0.1,
            tol=1e-4,
            max_iter=1000,
            random_state=42,
        )
        reg.fit(X, y)
        _ = reg.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_r2: Float64 = 0.0

    for _ in range(iters):
        var reg = LinearSVR(
            dual=True,
            C=1.0,
            epsilon=0.1,
            tol=1e-4,
            max_iter=1000,
            random_state=42,
        )
        var t0 = perf_counter_ns()
        reg.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = reg.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_r2 = r2_score(y, preds)

    print(
        fit_timer.compute_stats(
            "LinearSVR", "fit", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "LinearSVR", "predict", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )


def main() raises:
    var args = argv()
    var samples = 10000
    var features = 20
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

    var reg_X: Matrix[DType.float64]
    var reg_y: List[Scalar[DType.float64]]
    var clf_X: Matrix[DType.float64]
    var clf_y: List[Scalar[DType.int32]]

    if data_dir != "":
        reg_X = load_matrix_f64(data_dir + "/reg_X.f64")
        reg_y = load_vector_f64(data_dir + "/reg_y.f64")
        clf_X = load_matrix_f64(data_dir + "/clf_X.f64")
        clf_y = load_vector_i32(data_dir + "/clf_y.i32")
    else:
        var r_data = make_synthetic_regression(samples, features, seed=42)
        reg_X = r_data[0].copy()
        reg_y = r_data[1].copy()
        var c_data = make_synthetic_classification(
            samples, features, n_classes=2, seed=42
        )
        clf_X = c_data[0].copy()
        clf_y = c_data[1].copy()

    run_linear_regression(reg_X, reg_y, warmups, iters)
    run_ridge(reg_X, reg_y, warmups, iters)
    run_lasso(reg_X, reg_y, warmups, iters)
    run_elastic_net(reg_X, reg_y, warmups, iters)
    run_logistic_regression(clf_X, clf_y, warmups, iters)
    run_sgd_regressor(reg_X, reg_y, warmups, iters)
    run_sgd_classifier(clf_X, clf_y, warmups, iters)
    run_linear_svc(clf_X, clf_y, warmups, iters)
    run_linear_svr(reg_X, reg_y, warmups, iters)
