import json
from pathlib import Path
import sys
import time
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import (
    BernoulliNB,
    ComplementNB,
    GaussianNB,
    MultinomialNB,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_utils import (
    compute_stats,
    load_csr_f64,
    load_matrix_f64,
    load_vector_i32,
    make_synthetic_classification,
    make_synthetic_counts,
    make_synthetic_sparse_counts,
)


def run_gaussian_nb(X, y, warmups, iters):
    for _ in range(warmups):
        gnb = GaussianNB()
        gnb.fit(X, y)
        _ = gnb.predict(X)

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        gnb = GaussianNB()
        t0 = time.perf_counter_ns()
        gnb.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = gnb.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y, preds))

    print(json.dumps(compute_stats("GaussianNB", "fit", X.shape[0], X.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats("GaussianNB", "predict", X.shape[0], X.shape[1], pred_times, "accuracy", last_acc)))


def run_multinomial_nb(X, y, warmups, iters):
    for _ in range(warmups):
        mnb = MultinomialNB()
        mnb.fit(X, y)
        _ = mnb.predict(X)

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        mnb = MultinomialNB()
        t0 = time.perf_counter_ns()
        mnb.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = mnb.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y, preds))

    print(json.dumps(compute_stats("MultinomialNB", "fit", X.shape[0], X.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats("MultinomialNB", "predict", X.shape[0], X.shape[1], pred_times, "accuracy", last_acc)))


def run_multinomial_nb_csr(X_csr, y, warmups, iters):
    for _ in range(warmups):
        mnb = MultinomialNB()
        mnb.fit(X_csr, y)
        _ = mnb.predict(X_csr)

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        mnb = MultinomialNB()
        t0 = time.perf_counter_ns()
        mnb.fit(X_csr, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = mnb.predict(X_csr)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y, preds))

    print(json.dumps(compute_stats("MultinomialNB_CSR", "fit", X_csr.shape[0], X_csr.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats("MultinomialNB_CSR", "predict", X_csr.shape[0], X_csr.shape[1], pred_times, "accuracy", last_acc)))


def run_bernoulli_nb(X, y, warmups, iters):
    for _ in range(warmups):
        bnb = BernoulliNB(binarize=2.0)
        bnb.fit(X, y)
        _ = bnb.predict(X)

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        bnb = BernoulliNB(binarize=2.0)
        t0 = time.perf_counter_ns()
        bnb.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = bnb.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y, preds))

    print(json.dumps(compute_stats("BernoulliNB", "fit", X.shape[0], X.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats("BernoulliNB", "predict", X.shape[0], X.shape[1], pred_times, "accuracy", last_acc)))


def run_complement_nb(X, y, warmups, iters):
    for _ in range(warmups):
        cnb = ComplementNB(norm=True)
        cnb.fit(X, y)
        _ = cnb.predict(X)

    fit_times, pred_times = [], []
    last_acc = 0.0

    for _ in range(iters):
        cnb = ComplementNB(norm=True)
        t0 = time.perf_counter_ns()
        cnb.fit(X, y)
        t1 = time.perf_counter_ns()
        fit_times.append(t1 - t0)

        t2 = time.perf_counter_ns()
        preds = cnb.predict(X)
        t3 = time.perf_counter_ns()
        pred_times.append(t3 - t2)

        last_acc = float(accuracy_score(y, preds))

    print(json.dumps(compute_stats("ComplementNB", "fit", X.shape[0], X.shape[1], fit_times, "accuracy", last_acc)))
    print(json.dumps(compute_stats("ComplementNB", "predict", X.shape[0], X.shape[1], pred_times, "accuracy", last_acc)))


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    features = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    warmups = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    data_dir = sys.argv[5] if len(sys.argv) > 5 else ""

    if data_dir:
        d = Path(data_dir)
        clf_X = load_matrix_f64(str(d / "clf_X.f64"))
        clf_y = load_vector_i32(str(d / "clf_y.i32"))
        cnt_X = load_matrix_f64(str(d / "cnt_X.f64"))
        cnt_y = load_vector_i32(str(d / "cnt_y.i32"))
        cnt_csr_X = load_csr_f64(str(d / "cnt_csr_X.csr"))
        cnt_csr_y = load_vector_i32(str(d / "cnt_csr_y.i32"))
    else:
        clf_X, clf_y = make_synthetic_classification(samples, features, n_classes=3, seed=42)
        cnt_X, cnt_y = make_synthetic_counts(samples, features, n_classes=3, seed=42)
        nnz = max(2, features // 4)
        cnt_csr_X, cnt_csr_y = make_synthetic_sparse_counts(samples, features, n_classes=3, nnz_per_row=nnz, seed=42)

    run_gaussian_nb(clf_X, clf_y, warmups, iters)
    run_multinomial_nb(cnt_X, cnt_y, warmups, iters)
    run_multinomial_nb_csr(cnt_csr_X, cnt_csr_y, warmups, iters)
    run_bernoulli_nb(cnt_X, cnt_y, warmups, iters)
    run_complement_nb(cnt_X, cnt_y, warmups, iters)


if __name__ == "__main__":
    main()
