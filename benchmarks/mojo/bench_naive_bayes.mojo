from std.time import perf_counter_ns
from std.sys import argv
from strata import (
    Matrix,
    CSRMatrix,
    GaussianNB,
    MultinomialNB,
    BernoulliNB,
    ComplementNB,
    accuracy_score,
)
from benchmarks.mojo.bench_utils import (
    BenchTimer,
    load_csr_f64,
    load_matrix_f64,
    load_vector_i32,
    make_synthetic_classification,
    make_synthetic_counts,
    make_synthetic_sparse,
)


def run_gaussian_nb(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var gnb = GaussianNB()
        gnb.fit(X, y)
        _ = gnb.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var gnb = GaussianNB()
        var t0 = perf_counter_ns()
        gnb.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = gnb.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_acc = accuracy_score(y, preds)

    print(
        fit_timer.compute_stats(
            "GaussianNB", "fit", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "GaussianNB", "predict", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )


def run_multinomial_nb(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var mnb = MultinomialNB()
        mnb.fit(X, y)
        _ = mnb.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var mnb = MultinomialNB()
        var t0 = perf_counter_ns()
        mnb.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = mnb.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_acc = accuracy_score(y, preds)

    print(
        fit_timer.compute_stats(
            "MultinomialNB", "fit", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "MultinomialNB", "predict", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )


def run_multinomial_nb_csr(
    X_csr: CSRMatrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var mnb = MultinomialNB()
        mnb.fit(X_csr, y)
        _ = mnb.predict(X_csr)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var mnb = MultinomialNB()
        var t0 = perf_counter_ns()
        mnb.fit(X_csr, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = mnb.predict(X_csr)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_acc = accuracy_score(y, preds)

    print(
        fit_timer.compute_stats(
            "MultinomialNB_CSR",
            "fit",
            X_csr.rows,
            X_csr.cols,
            "accuracy",
            last_acc,
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "MultinomialNB_CSR",
            "predict",
            X_csr.rows,
            X_csr.cols,
            "accuracy",
            last_acc,
        ).to_json()
    )


def run_bernoulli_nb(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var bnb = BernoulliNB(binarize=2.0)
        bnb.fit(X, y)
        _ = bnb.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var bnb = BernoulliNB(binarize=2.0)
        var t0 = perf_counter_ns()
        bnb.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = bnb.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_acc = accuracy_score(y, preds)

    print(
        fit_timer.compute_stats(
            "BernoulliNB", "fit", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "BernoulliNB", "predict", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )


def run_complement_nb(
    X: Matrix[DType.float64],
    y: List[Scalar[DType.int32]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        var cnb = ComplementNB(norm=True)
        cnb.fit(X, y)
        _ = cnb.predict(X)

    var fit_timer = BenchTimer()
    var pred_timer = BenchTimer()
    var last_acc: Float64 = 0.0

    for _ in range(iters):
        var cnb = ComplementNB(norm=True)
        var t0 = perf_counter_ns()
        cnb.fit(X, y)
        var t1 = perf_counter_ns()
        fit_timer.add(t1 - t0)

        var t2 = perf_counter_ns()
        var preds = cnb.predict(X)
        var t3 = perf_counter_ns()
        pred_timer.add(t3 - t2)

        last_acc = accuracy_score(y, preds)

    print(
        fit_timer.compute_stats(
            "ComplementNB", "fit", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )
    print(
        pred_timer.compute_stats(
            "ComplementNB", "predict", X.rows, X.cols, "accuracy", last_acc
        ).to_json()
    )


def main() raises:
    var args = argv()
    var samples = 20000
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

    var clf_X: Matrix[DType.float64]
    var clf_y: List[Scalar[DType.int32]]
    var cnt_X: Matrix[DType.float64]
    var cnt_y: List[Scalar[DType.int32]]
    var cnt_csr_X: CSRMatrix[DType.float64]
    var cnt_csr_y: List[Scalar[DType.int32]]

    if data_dir != "":
        clf_X = load_matrix_f64(data_dir + "/clf_X.f64")
        clf_y = load_vector_i32(data_dir + "/clf_y.i32")
        cnt_X = load_matrix_f64(data_dir + "/cnt_X.f64")
        cnt_y = load_vector_i32(data_dir + "/cnt_y.i32")
        cnt_csr_X = load_csr_f64(data_dir + "/cnt_csr_X.csr")
        cnt_csr_y = load_vector_i32(data_dir + "/cnt_csr_y.i32")
    else:
        var c_data = make_synthetic_classification(
            samples, features, n_classes=3, seed=42
        )
        clf_X = c_data[0].copy()
        clf_y = c_data[1].copy()
        var cnt_data = make_synthetic_counts(
            samples, features, n_classes=3, seed=42
        )
        cnt_X = cnt_data[0].copy()
        cnt_y = cnt_data[1].copy()
        cnt_csr_X = make_synthetic_sparse(
            samples,
            features,
            nnz_per_row=features // 4 if features >= 4 else 2,
            seed=42,
        )
        cnt_csr_y = cnt_y.copy()

    run_gaussian_nb(clf_X, clf_y, warmups, iters)
    run_multinomial_nb(cnt_X, cnt_y, warmups, iters)
    run_multinomial_nb_csr(cnt_csr_X, cnt_csr_y, warmups, iters)
    run_bernoulli_nb(cnt_X, cnt_y, warmups, iters)
    run_complement_nb(cnt_X, cnt_y, warmups, iters)
