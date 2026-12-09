import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_utils import (
    compute_stats,
    load_csr_f64,
    load_matrix_f64,
    load_vector_f64,
    make_synthetic_dense,
    make_synthetic_sparse,
    make_synthetic_vector,
    matrix_frobenius_norm,
    vector_l2_norm,
)


def run_gemm(A, B, warmups, iters):
    for _ in range(warmups):
        _ = A.dot(B)

    times = []
    last_out = None
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        last_out = A.dot(B)
        t1 = time.perf_counter_ns()
        times.append(t1 - t0)

    fro = matrix_frobenius_norm(last_out)
    print(json.dumps(compute_stats("Dense_GEMM", "matmul", A.shape[0], A.shape[1], times, "fro_norm", fro)))


def run_dense_dot_vec(A, x, warmups, iters):
    for _ in range(warmups):
        _ = A.dot(x)

    times = []
    last_out = None
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        last_out = A.dot(x)
        t1 = time.perf_counter_ns()
        times.append(t1 - t0)

    l2 = vector_l2_norm(last_out)
    print(json.dumps(compute_stats("Dense_Dot_Vec", "matvec", A.shape[0], A.shape[1], times, "l2_norm", l2)))


def run_spmv(A, x, warmups, iters):
    for _ in range(warmups):
        _ = A.dot(x)

    times = []
    last_out = None
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        last_out = A.dot(x)
        t1 = time.perf_counter_ns()
        times.append(t1 - t0)

    l2 = vector_l2_norm(last_out)
    print(json.dumps(compute_stats("Sparse_SpMV", "matvec", A.shape[0], A.shape[1], times, "l2_norm", l2)))


def run_spmm(A, B, warmups, iters):
    for _ in range(warmups):
        _ = A.dot(B)

    times = []
    last_out = None
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        last_out = A.dot(B)
        t1 = time.perf_counter_ns()
        times.append(t1 - t0)

    fro = matrix_frobenius_norm(last_out)
    print(json.dumps(compute_stats("Sparse_SpMM", "matmul", A.shape[0], B.shape[1], times, "fro_norm", fro)))


def run_spgemm(A, B, warmups, iters):
    for _ in range(warmups):
        _ = A.dot(B)

    times = []
    last_out = None
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        last_out = A.dot(B)
        t1 = time.perf_counter_ns()
        times.append(t1 - t0)

    last_out.sum_duplicates()
    fro = float(np.linalg.norm(last_out.data))
    print(json.dumps(compute_stats("Sparse_SpGEMM", "matmul", A.shape[0], B.shape[1], times, "fro_norm", fro)))


def main():
    gemm_size = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    rows = int(sys.argv[2]) if len(sys.argv) > 2 else 50000
    cols = 50
    sparse_dim = 10000
    warmups = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    data_dir = sys.argv[5] if len(sys.argv) > 5 else ""

    if data_dir:
        d = Path(data_dir)
        gemm_A = load_matrix_f64(str(d / "gemm_A.f64"))
        gemm_B = load_matrix_f64(str(d / "gemm_B.f64"))
        dot_A = load_matrix_f64(str(d / "dot_A.f64"))
        dot_x = load_vector_f64(str(d / "dot_x.f64"))
        spmv_A = load_csr_f64(str(d / "spmv_A.csr"))
        spmv_x = load_vector_f64(str(d / "spmv_x.f64"))
        spmm_A = load_csr_f64(str(d / "spmm_A.csr"))
        spmm_B = load_matrix_f64(str(d / "spmm_B.f64"))
        spgemm_A = load_csr_f64(str(d / "spgemm_A.csr"))
        spgemm_B = load_csr_f64(str(d / "spgemm_B.csr"))
    else:
        spmm_dim = min(sparse_dim, 2000)
        gemm_A = make_synthetic_dense(gemm_size, gemm_size, seed=42)
        gemm_B = make_synthetic_dense(gemm_size, gemm_size, seed=43)
        dot_A = make_synthetic_dense(rows, cols, seed=44)
        dot_x = make_synthetic_vector(cols, seed=45)
        spmv_A = make_synthetic_sparse(sparse_dim, sparse_dim, nnz_per_row=20, seed=46)
        spmv_x = make_synthetic_vector(sparse_dim, seed=47)
        spmm_A = make_synthetic_sparse(spmm_dim, spmm_dim, nnz_per_row=20, seed=48)
        spmm_B = make_synthetic_dense(spmm_dim, 64, seed=49)
        spgemm_A = make_synthetic_sparse(spmm_dim, spmm_dim, nnz_per_row=10, seed=50)
        spgemm_B = make_synthetic_sparse(spmm_dim, spmm_dim, nnz_per_row=10, seed=51)

    run_gemm(gemm_A, gemm_B, warmups, iters)
    run_dense_dot_vec(dot_A, dot_x, warmups, iters)
    run_spmv(spmv_A, spmv_x, warmups, iters)
    run_spmm(spmm_A, spmm_B, warmups, iters)
    run_spgemm(spgemm_A, spgemm_B, warmups, iters)


if __name__ == "__main__":
    main()
