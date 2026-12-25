from std.time import perf_counter_ns
from std.sys import argv
from strata import (
    Matrix,
    Classifier,
    Regressor,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    VotingClassifier,
    VotingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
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
)


def benchmark_classifier[
    T: Classifier
](
    prototype: T,
    name: String,
    X: Matrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var clf = prototype.copy()
        clf.fit(X, y)
        _ = clf.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var clf = prototype.copy()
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
            name,
            "fit",
            X.rows,
            X.cols,
            "accuracy",
            last_acc,
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            name,
            "predict",
            X.rows,
            X.cols,
            "accuracy",
            last_acc,
        ).to_json()
    )


def benchmark_regressor[
    T: Regressor
](
    prototype: T,
    name: String,
    X: Matrix[DType.float64],
    y: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var reg = prototype.copy()
        reg.fit(X, y)
        _ = reg.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_r2: Float64 = 0.0

    for _ in range(iters):
        var reg = prototype.copy()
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
            name, "fit", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            name,
            "predict",
            X.rows,
            X.cols,
            "r2_score",
            last_r2,
        ).to_json()
    )


def run_random_forest_classifier(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var clf = RandomForestClassifier(
            n_estimators=20, max_depth=10, max_features="sqrt", random_state=42
        )
        clf.fit(X, y)
        _ = clf.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var clf = RandomForestClassifier(
            n_estimators=20, max_depth=10, max_features="sqrt", random_state=42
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
            "RandomForestClassifier",
            "fit",
            X.rows,
            X.cols,
            "accuracy",
            last_acc,
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "RandomForestClassifier",
            "predict",
            X.rows,
            X.cols,
            "accuracy",
            last_acc,
        ).to_json()
    )


def run_random_forest_regressor(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var reg = RandomForestRegressor(
            n_estimators=20, max_depth=10, max_features="sqrt", random_state=42
        )
        reg.fit(X, y)
        _ = reg.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_r2: Float64 = 0.0

    for _ in range(iters):
        var reg = RandomForestRegressor(
            n_estimators=20, max_depth=10, max_features="sqrt", random_state=42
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
            "RandomForestRegressor", "fit", X.rows, X.cols, "r2_score", last_r2
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "RandomForestRegressor",
            "predict",
            X.rows,
            X.cols,
            "r2_score",
            last_r2,
        ).to_json()
    )


def run_hist_gradient_boosting_classifier(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var clf = HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=30,
            max_leaf_nodes=31,
            max_depth=6,
            min_samples_leaf=20,
            l2_regularization=0.0,
            max_bins=255,
            early_stopping=False,
            random_state=42,
        )
        clf.fit(X, y)
        _ = clf.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var clf = HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=30,
            max_leaf_nodes=31,
            max_depth=6,
            min_samples_leaf=20,
            l2_regularization=0.0,
            max_bins=255,
            early_stopping=False,
            random_state=42,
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
            "HistGradientBoostingClassifier",
            "fit",
            X.rows,
            X.cols,
            "accuracy",
            last_acc,
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "HistGradientBoostingClassifier",
            "predict",
            X.rows,
            X.cols,
            "accuracy",
            last_acc,
        ).to_json()
    )


def run_hist_gradient_boosting_regressor(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var reg = HistGradientBoostingRegressor(
            learning_rate=0.1,
            max_iter=30,
            max_leaf_nodes=31,
            max_depth=6,
            min_samples_leaf=20,
            l2_regularization=0.0,
            max_bins=255,
            early_stopping=False,
            random_state=42,
        )
        reg.fit(X, y)
        _ = reg.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_r2: Float64 = 0.0

    for _ in range(iters):
        var reg = HistGradientBoostingRegressor(
            learning_rate=0.1,
            max_iter=30,
            max_leaf_nodes=31,
            max_depth=6,
            min_samples_leaf=20,
            l2_regularization=0.0,
            max_bins=255,
            early_stopping=False,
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
            "HistGradientBoostingRegressor",
            "fit",
            X.rows,
            X.cols,
            "r2_score",
            last_r2,
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "HistGradientBoostingRegressor",
            "predict",
            X.rows,
            X.cols,
            "r2_score",
            last_r2,
        ).to_json()
    )


def main() raises:
    var args = argv()
    var samples = 10000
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

    var clf_X: Matrix[DType.float64]
    var clf_y: List[Scalar[DType.int32]]
    var reg_X: Matrix[DType.float64]
    var reg_y: List[Scalar[DType.float64]]

    if data_dir != "":
        clf_X = load_matrix_f64(data_dir + "/clf_X.f64")
        clf_y = load_vector_i32(data_dir + "/clf_y.i32")
        reg_X = load_matrix_f64(data_dir + "/reg_X.f64")
        reg_y = load_vector_f64(data_dir + "/reg_y.f64")
    else:
        var c_data = make_synthetic_classification(
            samples, features, n_classes=2, seed=42
        )
        clf_X = c_data[0].copy()
        clf_y = c_data[1].copy()
        var r_data = make_synthetic_regression(samples, features, seed=42)
        reg_X = r_data[0].copy()
        reg_y = r_data[1].copy()

    benchmark_classifier(
        DecisionTreeClassifier(max_depth=10, random_state=42),
        "DecisionTreeClassifier",
        clf_X,
        clf_y,
        warmups,
        iters,
    )
    # A threshold on the multi-feature regression target lets the trees disagree.
    var voting_y = List[Int32](capacity=reg_X.rows)
    for target in reg_y:
        voting_y.append(Int32(target > 0))
    for mode in [String("hard"), String("soft")]:
        var ensemble = VotingClassifier(
            (
                DecisionTreeClassifier(max_depth=2, random_state=42),
                DecisionTreeClassifier(max_depth=4, random_state=42),
                DecisionTreeClassifier(max_depth=6, random_state=42),
            ),
            voting=mode,
            weights=[2, 2, 3],
        )
        benchmark_classifier(
            ensemble,
            "VotingClassifier-" + mode,
            reg_X,
            voting_y,
            warmups,
            iters,
        )
    benchmark_regressor(
        DecisionTreeRegressor(max_depth=10, random_state=42),
        "DecisionTreeRegressor",
        reg_X,
        reg_y,
        warmups,
        iters,
    )
    var ensemble = VotingRegressor(
        (
            DecisionTreeRegressor(max_depth=2, random_state=42),
            DecisionTreeRegressor(max_depth=4, random_state=42),
            DecisionTreeRegressor(max_depth=6, random_state=42),
        ),
        weights=[2, 2, 3],
    )
    benchmark_regressor(
        ensemble, "VotingRegressor", reg_X, reg_y, warmups, iters
    )
    run_random_forest_classifier(clf_X, clf_y, warmups, iters)
    run_random_forest_regressor(reg_X, reg_y, warmups, iters)
    run_hist_gradient_boosting_classifier(clf_X, clf_y, warmups, iters)
    run_hist_gradient_boosting_regressor(reg_X, reg_y, warmups, iters)
