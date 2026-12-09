import json
from pathlib import Path
import sys
import time
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
    SGDClassifier,
    SGDRegressor,
)
from sklearn.metrics import accuracy_score, r2_score
from sklearn.svm import LinearSVC, LinearSVR

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_utils import (
    compute_stats,
    load_matrix_f64,
    load_vector_f64,
    load_vector_i32,
    make_synthetic_classification,
    make_synthetic_regression,
)


def run_linear_regression(X, y, warmups, iters):
    for _ in range(warmups):
        reg = LinearRegression()
        reg.fit(X, y)
        _ = reg.predict(X)

    fit_times, pred_times = [], []
    last_r2 = 0.0

    for _ in range(iters):
        reg = LinearRegression()
        t0 = time.perf_counter_ns()
        reg.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = reg.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_r2 = float(r2_score(y, preds))

    print(json.dumps(compute_stats("LinearRegression", "fit", X.shape[0], X.shape[1], fit_times, "r2_score", last_r2)))
    print(json.dumps(compute_stats("LinearRegression", "predict", X.shape[0], X.shape[1], pred_times, "r2_score", last_r2)))


def run_ridge(X, y, warmups, iters):
    for _ in range(warmups):
        reg = Ridge(alpha=1.0, solver="cholesky")
        reg.fit(X, y)
        _ = reg.predict(X)

    fit_times, pred_times = [], []
    last_r2 = 0.0

    for _ in range(iters):
        reg = Ridge(alpha=1.0, solver="cholesky")
        t0 = time.perf_counter_ns()
        reg.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = reg.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_r2 = float(r2_score(y, preds))

    print(json.dumps(compute_stats("Ridge", "fit", X.shape[0], X.shape[1], fit_times, "r2_score", last_r2)))
    print(json.dumps(compute_stats("Ridge", "predict", X.shape[0], X.shape[1], pred_times, "r2_score", last_r2)))


def run_lasso(X, y, warmups, iters):
    for _ in range(warmups):
        reg = Lasso(alpha=0.1, max_iter=200, tol=1e-4)
        reg.fit(X, y)
        _ = reg.predict(X)

    fit_times, pred_times = [], []
    last_r2 = 0.0

    for _ in range(iters):
        reg = Lasso(alpha=0.1, max_iter=200, tol=1e-4)
        t0 = time.perf_counter_ns()
        reg.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = reg.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_r2 = float(r2_score(y, preds))

    print(json.dumps(compute_stats("Lasso", "fit", X.shape[0], X.shape[1], fit_times, "r2_score", last_r2)))
    print(json.dumps(compute_stats("Lasso", "predict", X.shape[0], X.shape[1], pred_times, "r2_score", last_r2)))


def run_elastic_net(X, y, warmups, iters):
    for _ in range(warmups):
        reg = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=200, tol=1e-4)
        reg.fit(X, y)
        _ = reg.predict(X)

    fit_times, pred_times = [], []
    last_r2 = 0.0

    for _ in range(iters):
        reg = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=200, tol=1e-4)
        t0 = time.perf_counter_ns()
        reg.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = reg.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_r2 = float(r2_score(y, preds))

    print(json.dumps(compute_stats("ElasticNet", "fit", X.shape[0], X.shape[1], fit_times, "r2_score", last_r2)))
    print(json.dumps(compute_stats("ElasticNet", "predict", X.shape[0], X.shape[1], pred_times, "r2_score", last_r2)))


def run_logistic_regression(X, y, warmups, iters):
    for _ in range(warmups):
        clf = LogisticRegression(C=1.0, max_iter=100, tol=1e-4, solver="lbfgs")
        clf.fit(X, y)
        _ = clf.predict(X)

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        clf = LogisticRegression(C=1.0, max_iter=100, tol=1e-4, solver="lbfgs")
        t0 = time.perf_counter_ns()
        clf.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = clf.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y, preds))

    print(json.dumps(compute_stats("LogisticRegression", "fit", X.shape[0], X.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats("LogisticRegression", "predict", X.shape[0], X.shape[1], pred_times, "accuracy", last_acc)))


def run_sgd_regressor(X, y, warmups, iters):
    for _ in range(warmups):
        reg = SGDRegressor(max_iter=100, random_state=42)
        reg.fit(X, y)
        _ = reg.predict(X)

    fit_times, pred_times = [], []
    last_r2 = 0.0

    for _ in range(iters):
        reg = SGDRegressor(max_iter=100, random_state=42)
        t0 = time.perf_counter_ns()
        reg.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = reg.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_r2 = float(r2_score(y, preds))

    print(json.dumps(compute_stats("SGDRegressor", "fit", X.shape[0], X.shape[1], fit_times, "r2_score", last_r2)))
    print(json.dumps(compute_stats("SGDRegressor", "predict", X.shape[0], X.shape[1], pred_times, "r2_score", last_r2)))


def run_sgd_classifier(X, y, warmups, iters):
    for _ in range(warmups):
        clf = SGDClassifier(max_iter=100, random_state=42)
        clf.fit(X, y)
        _ = clf.predict(X)

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        clf = SGDClassifier(max_iter=100, random_state=42)
        t0 = time.perf_counter_ns()
        clf.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = clf.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y, preds))

    print(json.dumps(compute_stats("SGDClassifier", "fit", X.shape[0], X.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats("SGDClassifier", "predict", X.shape[0], X.shape[1], pred_times, "accuracy", last_acc)))


def run_linear_svc(X, y, warmups, iters):
    for _ in range(warmups):
        clf = LinearSVC(dual=True, C=1.0, tol=1e-4, max_iter=1000, random_state=42)
        clf.fit(X, y)
        _ = clf.predict(X)

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        clf = LinearSVC(dual=True, C=1.0, tol=1e-4, max_iter=1000, random_state=42)
        t0 = time.perf_counter_ns()
        clf.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = clf.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y, preds))

    print(json.dumps(compute_stats("LinearSVC", "fit", X.shape[0], X.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats("LinearSVC", "predict", X.shape[0], X.shape[1], pred_times, "accuracy", last_acc)))


def run_linear_svr(X, y, warmups, iters):
    for _ in range(warmups):
        reg = LinearSVR(dual=True, C=1.0, epsilon=0.1, tol=1e-4, max_iter=1000, random_state=42)
        reg.fit(X, y)
        _ = reg.predict(X)

    fit_times, pred_times = [], []
    last_r2 = 0.0

    for _ in range(iters):
        reg = LinearSVR(dual=True, C=1.0, epsilon=0.1, tol=1e-4, max_iter=1000, random_state=42)
        t0 = time.perf_counter_ns()
        reg.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = reg.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_r2 = float(r2_score(y, preds))

    print(json.dumps(compute_stats("LinearSVR", "fit", X.shape[0], X.shape[1], fit_times, "r2_score", last_r2)))
    print(json.dumps(compute_stats("LinearSVR", "predict", X.shape[0], X.shape[1], pred_times, "r2_score", last_r2)))


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    features = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    warmups = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    data_dir = sys.argv[5] if len(sys.argv) > 5 else ""

    if data_dir:
        d = Path(data_dir)
        reg_X = load_matrix_f64(str(d / "reg_X.f64"))
        reg_y = load_vector_f64(str(d / "reg_y.f64"))
        clf_X = load_matrix_f64(str(d / "clf_X.f64"))
        clf_y = load_vector_i32(str(d / "clf_y.i32"))
    else:
        reg_X, reg_y = make_synthetic_regression(samples, features, seed=42)
        clf_X, clf_y = make_synthetic_classification(samples, features, n_classes=2, seed=42)

    run_linear_regression(reg_X, reg_y, warmups, iters)
    run_ridge(reg_X, reg_y, warmups, iters)
    run_lasso(reg_X, reg_y, warmups, iters)
    run_elastic_net(reg_X, reg_y, warmups, iters)
    run_logistic_regression(clf_X, clf_y, warmups, iters)
    run_sgd_regressor(reg_X, reg_y, warmups, iters)
    run_sgd_classifier(clf_X, clf_y, warmups, iters)
    run_linear_svc(clf_X, clf_y, warmups, iters)
    run_linear_svr(reg_X, reg_y, warmups, iters)


if __name__ == "__main__":
    main()
