from std.time import perf_counter_ns
from std.sys import argv
from strata import (
    Matrix,
    CSRMatrix,
    gemm,
    dense_dot_vec,
    spmv,
    spmm,
    spgemm,
)
from benchmarks.mojo.bench_utils import (
    BenchTimer,
    load_csr_f64,
    load_matrix_f64,
    load_vector_f64,
    make_synthetic_sparse,
    matrix_frobenius_norm,
    vector_l2_norm,
)


def run_gemm(
    A: Matrix[DType.float64],
    B: Matrix[DType.float64],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        _ = gemm(A, B)

    var timer = BenchTimer()
    var last_out = Matrix[DType.float64](0, 0, 0.0)

    for _ in range(iters):
        var t0 = perf_counter_ns()
        var out = gemm(A, B)
        var t1 = perf_counter_ns()
        timer.add(t1 - t0)
        last_out = out^

    var fro = matrix_frobenius_norm(last_out)
    print(
        timer.compute_stats(
            "Dense_GEMM", "matmul", A.rows, A.cols, "fro_norm", fro
        ).to_json()
    )


def run_dense_dot_vec(
    A: Matrix[DType.float64],
    x: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        _ = dense_dot_vec(A, x)

    var timer = BenchTimer()
    var last_out = List[Scalar[DType.float64]]()

    for _ in range(iters):
        var t0 = perf_counter_ns()
        var out = dense_dot_vec(A, x)
        var t1 = perf_counter_ns()
        timer.add(t1 - t0)
        last_out = out^

    var l2 = vector_l2_norm(last_out)
    print(
        timer.compute_stats(
            "Dense_Dot_Vec", "matvec", A.rows, A.cols, "l2_norm", l2
        ).to_json()
    )


def run_spmv(
    A: CSRMatrix[DType.float64],
    x: List[Scalar[DType.float64]],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        _ = spmv(A, x)

    var timer = BenchTimer()
    var last_out = List[Scalar[DType.float64]]()

    for _ in range(iters):
        var t0 = perf_counter_ns()
        var out = spmv(A, x)
        var t1 = perf_counter_ns()
        timer.add(t1 - t0)
        last_out = out^

    var l2 = vector_l2_norm(last_out)
    print(
        timer.compute_stats(
            "Sparse_SpMV", "matvec", A.rows, A.cols, "l2_norm", l2
        ).to_json()
    )


def run_spmm(
    A: CSRMatrix[DType.float64],
    B: Matrix[DType.float64],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        _ = spmm(A, B)

    var timer = BenchTimer()
    var last_out = Matrix[DType.float64](0, 0, 0.0)

    for _ in range(iters):
        var t0 = perf_counter_ns()
        var out = spmm(A, B)
        var t1 = perf_counter_ns()
        timer.add(t1 - t0)
        last_out = out^

    var fro = matrix_frobenius_norm(last_out)
    print(
        timer.compute_stats(
            "Sparse_SpMM", "matmul", A.rows, B.cols, "fro_norm", fro
        ).to_json()
    )


def run_spgemm(
    A: CSRMatrix[DType.float64],
    B: CSRMatrix[DType.float64],
    warmups: Int,
    iters: Int,
) raises:
    for _ in range(warmups):
        _ = spgemm(A, B)

    var timer = BenchTimer()
    var init_indptr = List[Int]()
    init_indptr.append(0)
    var last_out = CSRMatrix[DType.float64](
        0, 0, List[Scalar[DType.float64]](), List[Int](), init_indptr^
    )

    for _ in range(iters):
        var t0 = perf_counter_ns()
        var out = spgemm(A, B)
        var t1 = perf_counter_ns()
        timer.add(t1 - t0)
        last_out = out^

    var fro = vector_l2_norm(last_out.data)
    print(
        timer.compute_stats(
            "Sparse_SpGEMM", "matmul", A.rows, B.cols, "fro_norm", fro
        ).to_json()
    )


def main() raises:
    var args = argv()
    var gemm_size = 512
    var rows = 50000
    var cols = 50
    var sparse_dim = 10000
    var warmups = 2
    var iters = 5
    var data_dir = String("")

    if len(args) > 1:
        gemm_size = Int(args[1])
    if len(args) > 2:
        rows = Int(args[2])
    if len(args) > 3:
        warmups = Int(args[3])
    if len(args) > 4:
        iters = Int(args[4])
    if len(args) > 5:
        data_dir = String(args[5])

    var gemm_A: Matrix[DType.float64]
    var gemm_B: Matrix[DType.float64]
    var dot_A: Matrix[DType.float64]
    var dot_x: List[Scalar[DType.float64]]
    var spmv_A: CSRMatrix[DType.float64]
    var spmv_x: List[Scalar[DType.float64]]
    var spmm_A: CSRMatrix[DType.float64]
    var spmm_B: Matrix[DType.float64]
    var spgemm_A: CSRMatrix[DType.float64]
    var spgemm_B: CSRMatrix[DType.float64]

    if data_dir != "":
        gemm_A = load_matrix_f64(data_dir + "/gemm_A.f64")
        gemm_B = load_matrix_f64(data_dir + "/gemm_B.f64")
        dot_A = load_matrix_f64(data_dir + "/dot_A.f64")
        dot_x = load_vector_f64(data_dir + "/dot_x.f64")
        spmv_A = load_csr_f64(data_dir + "/spmv_A.csr")
        spmv_x = load_vector_f64(data_dir + "/spmv_x.f64")
        spmm_A = load_csr_f64(data_dir + "/spmm_A.csr")
        spmm_B = load_matrix_f64(data_dir + "/spmm_B.f64")
        spgemm_A = load_csr_f64(data_dir + "/spgemm_A.csr")
        spgemm_B = load_csr_f64(data_dir + "/spgemm_B.csr")
    else:
        gemm_A = Matrix[DType.float64](gemm_size, gemm_size, 1.5)
        gemm_B = Matrix[DType.float64](gemm_size, gemm_size, 2.5)
        dot_A = Matrix[DType.float64](rows, cols, 1.25)
        dot_x = List[Scalar[DType.float64]](capacity=cols)
        for _ in range(cols):
            dot_x.append(0.75)
        spmv_A = make_synthetic_sparse(
            sparse_dim, sparse_dim, nnz_per_row=20, seed=46
        )
        spmv_x = List[Scalar[DType.float64]](capacity=sparse_dim)
        for _ in range(sparse_dim):
            spmv_x.append(1.0)
        var spmm_dim = min(sparse_dim, 2000)
        spmm_A = make_synthetic_sparse(
            spmm_dim, spmm_dim, nnz_per_row=20, seed=48
        )
        spmm_B = Matrix[DType.float64](spmm_dim, 64, 1.0)
        spgemm_A = make_synthetic_sparse(
            spmm_dim, spmm_dim, nnz_per_row=10, seed=50
        )
        spgemm_B = make_synthetic_sparse(
            spmm_dim, spmm_dim, nnz_per_row=10, seed=51
        )

    run_gemm(gemm_A, gemm_B, warmups, iters)
    run_dense_dot_vec(dot_A, dot_x, warmups, iters)
    run_spmv(spmv_A, spmv_x, warmups, iters)
    run_spmm(spmm_A, spmm_B, warmups, iters)
    run_spgemm(spgemm_A, spgemm_B, warmups, iters)
