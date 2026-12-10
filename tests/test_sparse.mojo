from std.testing import (
    TestSuite,
    assert_equal,
    assert_true,
    assert_raises,
    assert_almost_equal,
)
from strata import (
    Matrix,
    CSRMatrix,
    CSCMatrix,
    spmv,
    spvm,
    spmm,
    spgemm,
    sddmm,
    DimensionMismatchError,
)


def test_sparse_validation_invariants() raises:
    # 1. Invalid indptr length for 3x3 matrix (needs len=4, given len=3)
    var data: List[Scalar[DType.float64]] = [1.0, 2.0]
    var indices: List[Int] = [0, 1]
    var bad_indptr_len: List[Int] = [0, 1, 2]

    with assert_raises():
        _ = CSRMatrix(3, 3, data.copy(), indices.copy(), bad_indptr_len.copy())

    with assert_raises():
        _ = CSCMatrix(3, 3, data.copy(), indices.copy(), bad_indptr_len.copy())

    # 2. Non-monotonic indptr: indptr[i] > indptr[i+1]
    var non_monotonic_indptr: List[Int] = [0, 2, 1, 2]
    with assert_raises():
        _ = CSRMatrix(
            3, 3, data.copy(), indices.copy(), non_monotonic_indptr.copy()
        )

    # 3. Indptr doesn't start with 0
    var nonzero_start_indptr: List[Int] = [1, 1, 2, 2]
    with assert_raises():
        _ = CSRMatrix(
            3, 3, data.copy(), indices.copy(), nonzero_start_indptr.copy()
        )

    # 4. Out of bounds column index in indices: index >= cols
    var oob_indices: List[Int] = [0, 5]  # cols=3, so 5 is invalid
    var valid_indptr: List[Int] = [0, 1, 2, 2]
    with assert_raises():
        _ = CSRMatrix(
            3, 3, data.copy(), oob_indices.copy(), valid_indptr.copy()
        )

    # 5. Negative rows or cols
    with assert_raises():
        _ = CSRMatrix(-1, 3, data.copy(), indices.copy(), valid_indptr.copy())


def test_sparse_empty_matrix() raises:
    # 3x3 Empty Sparse Matrix (0 non-zeros)
    var dense_zero = Matrix[DType.float64].zeros(3, 3)
    var csr_empty = CSRMatrix[DType.float64].from_dense(dense_zero)
    assert_equal(csr_empty.nnz(), 0)
    assert_equal(csr_empty.rows, 3)
    assert_equal(csr_empty.cols, 3)

    var x: List[Scalar[DType.float64]] = [1.0, 2.0, 3.0]
    var y = spmv(csr_empty, x, bias=5.0)
    assert_equal(len(y), 3)
    assert_equal(y[0], 5.0)
    assert_equal(y[1], 5.0)
    assert_equal(y[2], 5.0)

    var dense_back = csr_empty.to_dense()
    for r in range(3):
        for c in range(3):
            assert_equal(dense_back[r, c], 0.0)


def test_sparse_dense_roundtrips() raises:
    # 3x3 sparse matrix
    var dense = Matrix[DType.float64](3, 3, 0)
    dense[0, 0] = 10.0
    dense[1, 2] = 20.0
    dense[2, 1] = 30.0

    var csr = CSRMatrix[DType.float64].from_dense(dense)
    assert_equal(csr.nnz(), 3)
    assert_equal(csr.rows, 3)
    assert_equal(csr.cols, 3)

    var dense_back = csr.to_dense()
    for r in range(3):
        for c in range(3):
            assert_equal(dense_back[r, c], dense[r, c])

    var csc = CSCMatrix[DType.float64].from_dense(dense)
    assert_equal(csc.nnz(), 3)
    var csc_dense_back = csc.to_dense()
    for r in range(3):
        for c in range(3):
            assert_equal(csc_dense_back[r, c], dense[r, c])


def test_csr_csc_cross_conversions() raises:
    var dense = Matrix[DType.float64](4, 3, 0)
    dense[0, 1] = 1.5
    dense[2, 0] = 3.5
    dense[3, 2] = 7.5

    var csr = CSRMatrix[DType.float64].from_dense(dense)
    var csc = csr.to_csc()
    assert_equal(csc.rows, 4)
    assert_equal(csc.cols, 3)
    assert_equal(csc.nnz(), 3)

    var csr_roundtrip = csc.to_csr()
    assert_equal(csr_roundtrip.nnz(), 3)
    var dense_recovered = csr_roundtrip.to_dense()
    for r in range(4):
        for c in range(3):
            assert_equal(dense_recovered[r, c], dense[r, c])


def test_spmv_and_spvm() raises:
    # CSR Matrix:
    # [ 2.0,  0.0,  1.0 ]
    # [ 0.0,  3.0,  0.0 ]
    var dense = Matrix[DType.float64](2, 3, 0)
    dense[0, 0] = 2.0
    dense[0, 2] = 1.0
    dense[1, 1] = 3.0

    var csr = CSRMatrix[DType.float64].from_dense(dense)

    # 1. SpMV: y = A @ x + bias
    var x: List[Scalar[DType.float64]] = [4.0, 5.0, 6.0]
    var y = spmv(csr, x, bias=10.0)
    # y[0] = 2*4 + 1*6 + 10 = 8 + 6 + 10 = 24
    # y[1] = 3*5 + 10 = 15 + 10 = 25
    assert_equal(len(y), 2)
    assert_equal(y[0], 24.0)
    assert_equal(y[1], 25.0)

    # 2. SpVM: y^T = x^T @ A
    var x_left: List[Scalar[DType.float64]] = [2.0, 3.0]
    var y_left = spvm(x_left, csr)
    # y_left[0] = 2*2 + 3*0 = 4
    # y_left[1] = 2*0 + 3*3 = 9
    # y_left[2] = 2*1 + 3*0 = 2
    assert_equal(len(y_left), 3)
    assert_equal(y_left[0], 4.0)
    assert_equal(y_left[1], 9.0)
    assert_equal(y_left[2], 2.0)


def test_spmm_and_spgemm() raises:
    # A = [ [1, 2], [0, 3] ]
    var dense_A = Matrix[DType.float64](2, 2, 0)
    dense_A[0, 0] = 1.0
    dense_A[0, 1] = 2.0
    dense_A[1, 1] = 3.0
    var csr_A = CSRMatrix[DType.float64].from_dense(dense_A)

    # B = [ [4, 5], [6, 7] ]
    var dense_B = Matrix[DType.float64](2, 2, 0)
    dense_B[0, 0] = 4.0
    dense_B[0, 1] = 5.0
    dense_B[1, 0] = 6.0
    dense_B[1, 1] = 7.0
    var csr_B = CSRMatrix[DType.float64].from_dense(dense_B)

    # 1. SpMM: Sparse A @ Dense B
    var C_dense = spmm(csr_A, dense_B)
    assert_equal(C_dense[0, 0], 16.0)  # 1*4 + 2*6 = 16
    assert_equal(C_dense[0, 1], 19.0)  # 1*5 + 2*7 = 19
    assert_equal(C_dense[1, 0], 18.0)  # 0*4 + 3*6 = 18
    assert_equal(C_dense[1, 1], 21.0)  # 0*5 + 3*7 = 21

    # 2. SpGEMM: Sparse A @ Sparse B
    var C_sparse = spgemm(csr_A, csr_B)
    var C_sparse_dense = C_sparse.to_dense()
    assert_equal(C_sparse_dense[0, 0], 16.0)
    assert_equal(C_sparse_dense[0, 1], 19.0)
    assert_equal(C_sparse_dense[1, 0], 18.0)
    assert_equal(C_sparse_dense[1, 1], 21.0)


def test_sparse_identity_multiplication() raises:
    var Eye = Matrix[DType.float64].eye(3)
    var Eye_csr = CSRMatrix[DType.float64].from_dense(Eye)
    assert_equal(Eye_csr.nnz(), 3)

    var x: List[Scalar[DType.float64]] = [10.0, 20.0, 30.0]
    var y = spmv(Eye_csr, x, 0.0)
    assert_equal(y[0], 10.0)
    assert_equal(y[1], 20.0)
    assert_equal(y[2], 30.0)


def test_sddmm() raises:
    # A = 2x3, B = 3x2, S = 2x2 sparsity mask
    var A = Matrix[DType.float64](2, 3, 1.0)
    var B = Matrix[DType.float64](3, 2, 2.0)
    # A @ B = [[6.0, 6.0], [6.0, 6.0]]

    # Pattern mask S with only diagonal non-zeros
    var dense_S = Matrix[DType.float64].zeros(2, 2)
    dense_S[0, 0] = 1.0
    dense_S[1, 1] = 0.5
    var S = CSRMatrix[DType.float64].from_dense(dense_S)

    # P = (A @ B) ⊙ S
    var P = sddmm(A, B, S)
    assert_equal(P.nnz(), 2)
    var P_dense = P.to_dense()
    assert_equal(P_dense[0, 0], 6.0)  # 6.0 * 1.0
    assert_equal(P_dense[0, 1], 0.0)  # Filtered by mask
    assert_equal(P_dense[1, 0], 0.0)  # Filtered by mask
    assert_equal(P_dense[1, 1], 3.0)  # 6.0 * 0.5


def test_sparse_cast() raises:
    var dense_i32 = Matrix[DType.int32](2, 2, 0)
    dense_i32[0, 0] = 5
    dense_i32[1, 1] = 10

    var csr_i32 = CSRMatrix[DType.int32].from_dense(dense_i32)
    var csr_f64 = csr_i32.cast[DType.float64]()

    assert_equal(csr_f64.nnz(), 2)
    assert_equal(csr_f64.data[0], 5.0)
    assert_equal(csr_f64.data[1], 10.0)


def test_csr_to_csc_and_back_roundtrip() raises:
    var dense = Matrix[DType.float64](3, 3, 0)
    dense[0, 1] = 5.0
    dense[1, 0] = 3.0
    dense[2, 2] = 8.0

    var csr = CSRMatrix[DType.float64].from_dense(dense)
    var csc = csr.to_csc()
    assert_equal(csc.nnz(), 3)
    assert_equal(csc.rows, 3)
    assert_equal(csc.cols, 3)

    var csr_back = csc.to_csr()
    assert_equal(csr_back.nnz(), 3)
    var dense_back = csr_back.to_dense()
    for r in range(3):
        for c in range(3):
            assert_equal(dense_back[r, c], dense[r, c])


def test_sparse_spvm_vector_transpose_product() raises:
    # y = x^T @ A
    var dense = Matrix[DType.float64](2, 3, 0)
    dense[0, 0] = 1.0
    dense[0, 2] = 2.0
    dense[1, 1] = 3.0
    dense[1, 2] = 4.0
    var csr = CSRMatrix[DType.float64].from_dense(dense)

    var x: List[Scalar[DType.float64]] = [2.0, 3.0]
    var y = spvm(x, csr)
    assert_equal(len(y), 3)
    # y[0] = 2*1 = 2
    # y[1] = 3*3 = 9
    # y[2] = 2*2 + 3*4 = 16
    assert_equal(y[0], 2.0)
    assert_equal(y[1], 9.0)
    assert_equal(y[2], 16.0)


def test_sparse_spmm_rectangular_matrices() raises:
    # Sparse 3x2 @ Dense 2x4 -> Dense 3x4
    var dense_A = Matrix[DType.float64](3, 2, 0)
    dense_A[0, 0] = 2.0
    dense_A[1, 1] = 3.0
    dense_A[2, 0] = 1.0
    dense_A[2, 1] = 1.0
    var csr_A = CSRMatrix[DType.float64].from_dense(dense_A)

    var dense_B = Matrix[DType.float64](2, 4, 1.0)
    var C = spmm(csr_A, dense_B)

    assert_equal(C.rows, 3)
    assert_equal(C.cols, 4)
    for c in range(4):
        assert_equal(C[0, c], 2.0)
        assert_equal(C[1, c], 3.0)
        assert_equal(C[2, c], 2.0)


def test_sparse_spgemm_chain_multiplication() raises:
    var dense_A = Matrix[DType.float64](2, 2, 0)
    dense_A[0, 0] = 1.0
    dense_A[0, 1] = 2.0
    dense_A[1, 1] = 3.0
    var csr_A = CSRMatrix[DType.float64].from_dense(dense_A)

    var dense_B = Matrix[DType.float64](2, 2, 0)
    dense_B[0, 0] = 4.0
    dense_B[1, 0] = 5.0
    dense_B[1, 1] = 6.0
    var csr_B = CSRMatrix[DType.float64].from_dense(dense_B)

    var csr_C = spgemm(csr_A, csr_B)
    var C_dense = csr_C.to_dense()

    assert_equal(C_dense[0, 0], 14.0)  # 1*4 + 2*5
    assert_equal(C_dense[0, 1], 12.0)  # 2*6
    assert_equal(C_dense[1, 0], 15.0)  # 3*5
    assert_equal(C_dense[1, 1], 18.0)  # 3*6


def test_sparse_diagonal_matrix_scaling() raises:
    var dense = Matrix[DType.float64](4, 4, 0)
    dense[0, 0] = 2.0
    dense[1, 1] = 3.0
    dense[2, 2] = 4.0
    dense[3, 3] = 5.0
    var csr = CSRMatrix[DType.float64].from_dense(dense)

    var x: List[Scalar[DType.float64]] = [1.0, 10.0, 100.0, 1000.0]
    var y = spmv(csr, x, 0.0)

    assert_equal(y[0], 2.0)
    assert_equal(y[1], 30.0)
    assert_equal(y[2], 400.0)
    assert_equal(y[3], 5000.0)


def test_sparse_float32_spmv() raises:
    var dense = Matrix[DType.float32](2, 2, 0)
    dense[0, 0] = 3.0
    dense[1, 1] = 4.0
    var csr = CSRMatrix[DType.float32].from_dense(dense)

    var x: List[Scalar[DType.float32]] = [2.0, 3.0]
    var y = spmv(csr, x, 0.0)
    assert_equal(y[0], 6.0)
    assert_equal(y[1], 12.0)


def test_sparse_bfloat16_spmv() raises:
    var dense = Matrix[DType.bfloat16](2, 2, 0)
    dense[0, 0] = 2.0
    dense[1, 1] = 5.0
    var csr = CSRMatrix[DType.bfloat16].from_dense(dense)

    var x: List[Scalar[DType.bfloat16]] = [3.0, 2.0]
    var y = spmv(csr, x, 0.0)
    assert_almost_equal(Float64(y[0]), 6.0, rtol=1e-2)
    assert_almost_equal(Float64(y[1]), 10.0, rtol=1e-2)


def test_sparse_bfloat16_spmm_vectorized() raises:
    # B.cols = 20 exercises SIMD paths and scalar broadcasts in spmm[bfloat16].
    var dense_A = Matrix[DType.bfloat16](4, 4, 0)
    dense_A[0, 0] = 2.0
    dense_A[0, 3] = 1.0
    dense_A[2, 1] = 3.0
    dense_A[3, 2] = 4.0
    var csr_A = CSRMatrix[DType.bfloat16].from_dense(dense_A)

    var B = Matrix[DType.bfloat16](4, 20, 1.5)
    var C = spmm(csr_A, B)
    assert_equal(C.rows, 4)
    assert_equal(C.cols, 20)
    assert_almost_equal(Float64(C[0, 0]), 4.5, rtol=1e-2)
    assert_almost_equal(Float64(C[0, 19]), 4.5, rtol=1e-2)
    assert_almost_equal(Float64(C[1, 10]), 0.0, atol=1e-4)
    assert_almost_equal(Float64(C[2, 19]), 4.5, rtol=1e-2)
    assert_almost_equal(Float64(C[3, 19]), 6.0, rtol=1e-2)


def test_sparse_dimension_mismatch_spmv() raises:
    var dense = Matrix[DType.float64](3, 3, 1.0)
    var csr = CSRMatrix[DType.float64].from_dense(dense)

    # Incompatible vector length: expected 3, given 2
    var bad_x: List[Scalar[DType.float64]] = [1.0, 2.0]
    with assert_raises():
        _ = spmv(csr, bad_x)


def test_sparse_dimension_mismatch_spmm() raises:
    var dense_A = Matrix[DType.float64](3, 3, 1.0)
    var csr_A = CSRMatrix[DType.float64].from_dense(dense_A)

    # Incompatible dense matrix inner dimension: expected 3 rows, given 2 rows
    var bad_B = Matrix[DType.float64](2, 4, 1.0)
    with assert_raises():
        _ = spmm(csr_A, bad_B)


def test_sparse_copy_constructor_isolation() raises:
    var dense = Matrix[DType.float64](2, 2, 0)
    dense[0, 0] = 10.0
    dense[1, 1] = 20.0
    var csr1 = CSRMatrix[DType.float64].from_dense(dense)

    var csr2 = csr1.copy()
    assert_equal(csr2.nnz(), 2)
    assert_equal(csr2.data[0], 10.0)
    assert_equal(csr2.data[1], 20.0)


def test_sparse_string_representation() raises:
    var dense = Matrix[DType.float64](3, 3, 0)
    dense[0, 0] = 1.0
    var csr = CSRMatrix[DType.float64].from_dense(dense)
    var s = String(csr)
    assert_true(s.byte_length() > 0)


def test_sparse_empty_factory() raises:
    var empty_csr = CSRMatrix[DType.float64].empty(5, 5)
    assert_equal(empty_csr.rows, 5)
    assert_equal(empty_csr.cols, 5)
    assert_equal(empty_csr.nnz(), 0)

    var empty_csc = empty_csr.to_csc()
    assert_equal(empty_csc.rows, 5)
    assert_equal(empty_csc.cols, 5)
    assert_equal(empty_csc.nnz(), 0)


def test_sparse_dot_methods_convenience() raises:
    var dense = Matrix[DType.float64](2, 2, 0)
    dense[0, 0] = 2.0
    dense[1, 1] = 3.0
    var csr = CSRMatrix[DType.float64].from_dense(dense)

    var x: List[Scalar[DType.float64]] = [4.0, 5.0]
    var y = csr.dot_vec(x)
    assert_equal(y[0], 8.0)
    assert_equal(y[1], 15.0)


def test_sparse_simd_tails_and_unroll() raises:
    # Rows with 0, 1, 3, 4, and 9 nonzeros to exercise 4-way unroll + tail in spmv.
    var dense_A = Matrix[DType.float64](5, 11, 0.0)
    # row 0: 0 nonzeros
    dense_A[1, 3] = 2.5  # 1 nonzero
    dense_A[2, 0] = 1.0
    dense_A[2, 5] = -2.0
    dense_A[2, 10] = 3.0  # 3 nonzeros
    dense_A[3, 1] = 1.0
    dense_A[3, 2] = 2.0
    dense_A[3, 4] = 3.0
    dense_A[3, 7] = 4.0  # 4 nonzeros
    for c in range(9):  # 9 nonzeros
        dense_A[4, c] = Float64(c + 1)

    var csr_A = CSRMatrix[DType.float64].from_dense(dense_A)
    var x = List[Scalar[DType.float64]](capacity=11)
    for c in range(11):
        x.append(Float64(c + 1))

    var y = spmv(csr_A, x, bias=1.5)
    assert_equal(len(y), 5)
    assert_almost_equal(y[0], 1.5, atol=1e-12)
    assert_almost_equal(y[1], 1.5 + 2.5 * 4.0, atol=1e-12)
    assert_almost_equal(y[2], 1.5 + 1.0 - 12.0 + 33.0, atol=1e-12)
    assert_almost_equal(y[3], 1.5 + 2.0 + 6.0 + 15.0 + 32.0, atol=1e-12)
    assert_almost_equal(y[4], 1.5 + 285.0, atol=1e-12)

    var w: List[Scalar[DType.float64]] = [10.0, 2.0, -1.0, 0.5, 1.0]
    var vm = spvm(w, csr_A)
    assert_equal(len(vm), 11)
    assert_almost_equal(vm[3], 2.0 * 2.5 + 1.0 * 4.0, atol=1e-12)
    assert_almost_equal(vm[10], -1.0 * 3.0, atol=1e-12)

    # Non-SIMD-multiple dense column widths for spmm
    var widths: List[Int] = [1, 5, 13, 67]
    for w_idx in range(len(widths)):
        var N = widths[w_idx]
        var B = Matrix[DType.float64](11, N, 0.0)
        for r in range(11):
            for c in range(N):
                B[r, c] = Float64(r + 1) * 0.5 - Float64(c % 7)
        var C = spmm(csr_A, B)
        assert_equal(C.rows, 5)
        assert_equal(C.cols, N)
        for i in range(5):
            for j in range(N):
                var expected: Float64 = 0.0
                for k in range(11):
                    expected += dense_A[i, k] * B[k, j]
                assert_almost_equal(C[i, j], expected, atol=1e-10)


def test_spgemm_cancellation_and_empty_rows() raises:
    var A_dense = Matrix[DType.float64](3, 3, 0.0)
    A_dense[0, 0] = 1.0
    A_dense[0, 1] = 1.0
    # row 1 intentionally empty
    A_dense[2, 2] = 4.0

    var B_dense = Matrix[DType.float64](3, 3, 0.0)
    B_dense[0, 0] = 1.0
    B_dense[1, 0] = -1.0  # cancels (0, 0) in A @ B
    B_dense[2, 1] = 2.5

    var A = CSRMatrix[DType.float64].from_dense(A_dense)
    var B = CSRMatrix[DType.float64].from_dense(B_dense)
    var C = spgemm(A, B)

    assert_equal(C.rows, 3)
    assert_equal(C.cols, 3)
    assert_equal(C.nnz(), 1)
    assert_equal(C.indptr[0], 0)
    assert_equal(C.indptr[1], 0)
    assert_equal(C.indptr[2], 0)
    assert_equal(C.indptr[3], 1)
    var C_dense = C.to_dense()
    assert_equal(C_dense[0, 0], 0.0)
    assert_almost_equal(C_dense[2, 1], 10.0, atol=1e-12)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
