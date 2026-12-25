import json
from pathlib import Path
import sys
import time
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    VotingClassifier,
    VotingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_utils import (
    compute_stats,
    load_matrix_f64,
    load_vector_f64,
    load_vector_i32,
    make_synthetic_classification,
    make_synthetic_regression,
)


def benchmark_classifier(prototype, name, X, y, warmups, iters):
    for _ in range(warmups):
        clf = clone(prototype)
        clf.fit(X, y)
        _ = clf.predict(X)

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        clf = clone(prototype)
        t0 = time.perf_counter_ns()
        clf.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = clf.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y, preds))

    print(json.dumps(compute_stats(name, "fit", X.shape[0], X.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats(name, "predict", X.shape[0], X.shape[1], pred_times, "accuracy", last_acc)))


def benchmark_regressor(prototype, name, X, y, warmups, iters):
    for _ in range(warmups):
        reg = clone(prototype)
        reg.fit(X, y)
        _ = reg.predict(X)

    fit_times, pred_times = [], []
    last_r2 = 0.0

    for _ in range(iters):
        reg = clone(prototype)
        t0 = time.perf_counter_ns()
        reg.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = reg.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_r2 = float(r2_score(y, preds))

    print(json.dumps(compute_stats(name, "fit", X.shape[0], X.shape[1], fit_times, "r2_score", last_r2)))
    print(json.dumps(compute_stats(name, "predict", X.shape[0], X.shape[1], pred_times, "r2_score", last_r2)))


def run_random_forest_classifier(X, y, warmups, iters):
    for _ in range(warmups):
        clf = RandomForestClassifier(
            n_estimators=20, max_depth=10, max_features="sqrt", random_state=42, n_jobs=1
        )
        clf.fit(X, y)
        _ = clf.predict(X)

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        clf = RandomForestClassifier(
            n_estimators=20, max_depth=10, max_features="sqrt", random_state=42, n_jobs=1
        )
        t0 = time.perf_counter_ns()
        clf.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = clf.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y, preds))

    print(json.dumps(compute_stats("RandomForestClassifier", "fit", X.shape[0], X.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats("RandomForestClassifier", "predict", X.shape[0], X.shape[1], pred_times, "accuracy", last_acc)))


def run_random_forest_regressor(X, y, warmups, iters):
    for _ in range(warmups):
        reg = RandomForestRegressor(
            n_estimators=20, max_depth=10, max_features="sqrt", random_state=42, n_jobs=1
        )
        reg.fit(X, y)
        _ = reg.predict(X)

    fit_times, pred_times = [], []
    last_r2 = 0.0

    for _ in range(iters):
        reg = RandomForestRegressor(
            n_estimators=20, max_depth=10, max_features="sqrt", random_state=42, n_jobs=1
        )
        t0 = time.perf_counter_ns()
        reg.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = reg.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_r2 = float(r2_score(y, preds))

    print(json.dumps(compute_stats("RandomForestRegressor", "fit", X.shape[0], X.shape[1], fit_times, "r2_score", last_r2)))
    print(json.dumps(compute_stats("RandomForestRegressor", "predict", X.shape[0], X.shape[1], pred_times, "r2_score", last_r2)))


def run_hist_gradient_boosting_classifier(X, y, warmups, iters):
    for _ in range(warmups):
        clf = HistGradientBoostingClassifier(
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

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        clf = HistGradientBoostingClassifier(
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
        t0 = time.perf_counter_ns()
        clf.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = clf.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y, preds))

    print(json.dumps(compute_stats("HistGradientBoostingClassifier", "fit", X.shape[0], X.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats("HistGradientBoostingClassifier", "predict", X.shape[0], X.shape[1], pred_times, "accuracy", last_acc)))


def run_hist_gradient_boosting_regressor(X, y, warmups, iters):
    for _ in range(warmups):
        reg = HistGradientBoostingRegressor(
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

    fit_times, pred_times = [], []
    last_r2 = 0.0

    for _ in range(iters):
        reg = HistGradientBoostingRegressor(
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
        t0 = time.perf_counter_ns()
        reg.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = reg.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_r2 = float(r2_score(y, preds))

    print(json.dumps(compute_stats("HistGradientBoostingRegressor", "fit", X.shape[0], X.shape[1], fit_times, "r2_score", last_r2)))
    print(json.dumps(compute_stats("HistGradientBoostingRegressor", "predict", X.shape[0], X.shape[1], pred_times, "r2_score", last_r2)))


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    features = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    warmups = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    data_dir = sys.argv[5] if len(sys.argv) > 5 else ""

    if data_dir:
        d = Path(data_dir)
        clf_X = load_matrix_f64(str(d / "clf_X.f64"))
        clf_y = load_vector_i32(str(d / "clf_y.i32"))
        reg_X = load_matrix_f64(str(d / "reg_X.f64"))
        reg_y = load_vector_f64(str(d / "reg_y.f64"))
    else:
        clf_X, clf_y = make_synthetic_classification(samples, features, n_classes=2, seed=42)
        reg_X, reg_y = make_synthetic_regression(samples, features, seed=42)

    benchmark_classifier(
        DecisionTreeClassifier(max_depth=10, random_state=42),
        "DecisionTreeClassifier", clf_X, clf_y, warmups, iters,
    )
    classifiers = [
        (f"tree_{depth}", DecisionTreeClassifier(max_depth=depth, random_state=42))
        for depth in (2, 4, 6)
    ]
    # Same thresholded regression target as the Mojo voting cases.
    voting_y = (reg_y > 0).astype("int32")
    for mode in ("hard", "soft"):
        benchmark_classifier(
            VotingClassifier(classifiers, voting=mode, weights=[2, 2, 3]),
            f"VotingClassifier-{mode}", reg_X, voting_y, warmups, iters,
        )
    benchmark_regressor(
        DecisionTreeRegressor(max_depth=10, random_state=42),
        "DecisionTreeRegressor", reg_X, reg_y, warmups, iters,
    )
    regressors = [
        (f"tree_{depth}", DecisionTreeRegressor(max_depth=depth, random_state=42))
        for depth in (2, 4, 6)
    ]
    benchmark_regressor(
        VotingRegressor(regressors, weights=[2, 2, 3]),
        "VotingRegressor", reg_X, reg_y, warmups, iters,
    )
    run_random_forest_classifier(clf_X, clf_y, warmups, iters)
    run_random_forest_regressor(reg_X, reg_y, warmups, iters)
    run_hist_gradient_boosting_classifier(clf_X, clf_y, warmups, iters)
    run_hist_gradient_boosting_regressor(reg_X, reg_y, warmups, iters)


if __name__ == "__main__":
    main()
