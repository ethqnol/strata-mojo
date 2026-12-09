from std.sys.info import simd_width_of
from .matrix import Matrix
from .csr_matrix import CSRMatrix
from ..exceptions.errors import DimensionMismatchError


def spmv[
    dtype: DType = DType.float64
](
    A: CSRMatrix[dtype],
    x: List[Scalar[dtype]],
    bias: Scalar[dtype] = 0,
) raises -> List[Scalar[dtype]]:
    """Sparse matrix-vector multiplication: y = A @ x + bias."""
    if A.cols != len(x):
        raise DimensionMismatchError.error(
            "len(x) == " + String(A.cols),
            "len(x) == " + String(len(x)),
            "spmv",
        )

    var y = List[Scalar[dtype]](capacity=A.rows)
    if A.rows == 0:
        return y^
    y.resize(unsafe_uninit_length=A.rows)

    var indptr_ptr = A.indptr.unsafe_ptr()
    var indices_ptr = A.indices.unsafe_ptr()
    var data_ptr = A.data.unsafe_ptr()
    var x_ptr = x.unsafe_ptr()
    var y_ptr = y.unsafe_ptr()

    for r in range(A.rows):
        var start = indptr_ptr.unsafe_offset(r).unsafe_load()
        var end = indptr_ptr.unsafe_offset(r + 1).unsafe_load()
        var s0: Scalar[dtype] = 0
        var s1: Scalar[dtype] = 0
        var s2: Scalar[dtype] = 0
        var s3: Scalar[dtype] = 0
        var idx = start
        while idx + 4 <= end:
            var c0 = indices_ptr.unsafe_offset(idx).unsafe_load()
            var c1 = indices_ptr.unsafe_offset(idx + 1).unsafe_load()
            var c2 = indices_ptr.unsafe_offset(idx + 2).unsafe_load()
            var c3 = indices_ptr.unsafe_offset(idx + 3).unsafe_load()
            s0 += (
                data_ptr.unsafe_offset(idx).unsafe_load()
                * x_ptr.unsafe_offset(c0).unsafe_load()
            )
            s1 += (
                data_ptr.unsafe_offset(idx + 1).unsafe_load()
                * x_ptr.unsafe_offset(c1).unsafe_load()
            )
            s2 += (
                data_ptr.unsafe_offset(idx + 2).unsafe_load()
                * x_ptr.unsafe_offset(c2).unsafe_load()
            )
            s3 += (
                data_ptr.unsafe_offset(idx + 3).unsafe_load()
                * x_ptr.unsafe_offset(c3).unsafe_load()
            )
            idx += 4
        while idx < end:
            var c = indices_ptr.unsafe_offset(idx).unsafe_load()
            s0 += (
                data_ptr.unsafe_offset(idx).unsafe_load()
                * x_ptr.unsafe_offset(c).unsafe_load()
            )
            idx += 1
        y_ptr.unsafe_offset(r).unsafe_store(bias + (s0 + s1) + (s2 + s3))
    return y^


def spvm[
    dtype: DType = DType.float64
](x: List[Scalar[dtype]], A: CSRMatrix[dtype]) raises -> List[Scalar[dtype]]:
    """Vector-sparse matrix multiplication: y^T = x^T @ A."""
    if len(x) != A.rows:
        raise DimensionMismatchError.error(
            "len(x) == " + String(A.rows),
            "len(x) == " + String(len(x)),
            "spvm",
        )

    var y = List[Scalar[dtype]](capacity=A.cols)
    if A.cols == 0:
        return y^
    y.resize(A.cols, 0)

    var indptr_ptr = A.indptr.unsafe_ptr()
    var indices_ptr = A.indices.unsafe_ptr()
    var data_ptr = A.data.unsafe_ptr()
    var x_ptr = x.unsafe_ptr()
    var y_ptr = y.unsafe_ptr()

    for r in range(A.rows):
        var x_r = x_ptr.unsafe_offset(r).unsafe_load()
        if x_r == 0:
            continue

        var start = indptr_ptr.unsafe_offset(r).unsafe_load()
        var end = indptr_ptr.unsafe_offset(r + 1).unsafe_load()
        for idx in range(start, end):
            var c = indices_ptr.unsafe_offset(idx).unsafe_load()
            var cur = y_ptr.unsafe_offset(c).unsafe_load()
            y_ptr.unsafe_offset(c).unsafe_store(
                cur + x_r * data_ptr.unsafe_offset(idx).unsafe_load()
            )

    return y^


def spmm[
    dtype: DType = DType.float64
](A: CSRMatrix[dtype], B: Matrix[dtype]) raises -> Matrix[dtype]:
    """Sparse-Dense matrix multiplication: C = A @ B."""
    if A.cols != B.rows:
        raise DimensionMismatchError.error(
            "A.cols == B.rows",
            "A("
            + String(A.rows)
            + "x"
            + String(A.cols)
            + ") @ B("
            + String(B.rows)
            + "x"
            + String(B.cols)
            + ")",
            "spmm",
        )

    var M = A.rows
    var N = B.cols
    var C = Matrix[dtype].zeros(M, N)
    if M == 0 or N == 0 or A.cols == 0:
        return C^

    comptime simd_w = simd_width_of[dtype]()
    var a_indptr = A.indptr.unsafe_ptr()
    var a_indices = A.indices.unsafe_ptr()
    var a_data = A.data.unsafe_ptr()
    var b_ptr = B.data.unsafe_ptr()
    var c_ptr = C.data.unsafe_ptr()

    for i in range(M):
        var start = a_indptr.unsafe_offset(i).unsafe_load()
        var end = a_indptr.unsafe_offset(i + 1).unsafe_load()
        var c_offset = i * N

        for idx in range(start, end):
            var k = a_indices.unsafe_offset(idx).unsafe_load()
            var a_val = a_data.unsafe_offset(idx).unsafe_load()
            if a_val == 0:
                continue
            var b_offset = k * N
            var a_vec = SIMD[dtype, simd_w](a_val)

            var j = 0
            while j + simd_w <= N:
                var b_vec = b_ptr.unsafe_offset(b_offset + j).unsafe_load[
                    width=simd_w
                ]()
                var c_vec = c_ptr.unsafe_offset(c_offset + j).unsafe_load[
                    width=simd_w
                ]()
                c_ptr.unsafe_offset(c_offset + j).unsafe_store[width=simd_w](
                    a_vec.fma(b_vec, c_vec)
                )
                j += simd_w

            while j < N:
                var cur = c_ptr.unsafe_offset(c_offset + j).unsafe_load()
                c_ptr.unsafe_offset(c_offset + j).unsafe_store(
                    cur
                    + a_val * b_ptr.unsafe_offset(b_offset + j).unsafe_load()
                )
                j += 1

    return C^


def sddmm[
    dtype: DType
](
    A: Matrix[dtype],
    B: Matrix[dtype],
    S: CSRMatrix[dtype],
) raises -> CSRMatrix[
    dtype
]:
    """Sampled Dense-Dense Matrix Multiplication: P = (A @ B) ⊙ S."""
    if A.cols != B.rows:
        raise DimensionMismatchError.error(
            "A.cols == B.rows",
            "A.cols=" + String(A.cols) + ", B.rows=" + String(B.rows),
            "sddmm inner dimension",
        )
    if A.rows != S.rows or B.cols != S.cols:
        raise DimensionMismatchError.error(
            "Product shape (A.rows, B.cols) == S shape",
            "A("
            + String(A.rows)
            + "), B("
            + String(B.cols)
            + "), S("
            + String(S.rows)
            + "x"
            + String(S.cols)
            + ")",
            "sddmm pattern shape",
        )

    var K = A.cols
    var out_data = List[Scalar[dtype]](capacity=len(S.data))

    for r in range(S.rows):
        var start = S.indptr[r]
        var end = S.indptr[r + 1]
        var a_row_offset = r * K

        for idx in range(start, end):
            var c = S.indices[idx]
            var s_val = S.data[idx]
            var dot_prod: Scalar[dtype] = 0

            for k in range(K):
                dot_prod += A.data[a_row_offset + k] * B.data[k * B.cols + c]

            out_data.append(dot_prod * s_val)

    var indptr_copy = S.indptr.copy()
    var indices_copy = S.indices.copy()

    return CSRMatrix[dtype](
        S.rows,
        S.cols,
        out_data^,
        indices_copy^,
        indptr_copy^,
    )


def spgemm[
    dtype: DType
](A: CSRMatrix[dtype], B: CSRMatrix[dtype],) raises -> CSRMatrix[dtype]:
    """Sparse-sparse matrix multiplication: C = A @ B."""
    if A.cols != B.rows:
        raise DimensionMismatchError.error(
            "A.cols == B.rows ("
            + String(A.cols)
            + " == "
            + String(B.rows)
            + ")",
            "A("
            + String(A.rows)
            + "x"
            + String(A.cols)
            + ") @ B("
            + String(B.rows)
            + "x"
            + String(B.cols)
            + ")",
            "spgemm",
        )

    var M = A.rows
    var N = B.cols

    var c_indptr = List[Int](capacity=M + 1)
    c_indptr.resize(M + 1, 0)

    if M == 0 or N == 0 or A.cols == 0:
        return CSRMatrix[dtype](
            M, N, List[Scalar[dtype]](), List[Int](), c_indptr^
        )

    var a_indptr = A.indptr.unsafe_ptr()
    var a_indices = A.indices.unsafe_ptr()
    var a_data = A.data.unsafe_ptr()
    var b_indptr = B.indptr.unsafe_ptr()
    var b_indices = B.indices.unsafe_ptr()
    var b_data = B.data.unsafe_ptr()
    var ci_ptr = c_indptr.unsafe_ptr()

    var marker = List[Int](capacity=N)
    marker.resize(N, -1)
    var m_ptr = marker.unsafe_ptr()

    # Pass 1: Symbolic pass to size output buffers accurately in one allocation.
    var nnz_est = 0
    var max_row_nnz = 0
    for i in range(M):
        var a_start = a_indptr.unsafe_offset(i).unsafe_load()
        var a_end = a_indptr.unsafe_offset(i + 1).unsafe_load()
        var row_cnt = 0
        for a_idx in range(a_start, a_end):
            var k = a_indices.unsafe_offset(a_idx).unsafe_load()
            var b_start = b_indptr.unsafe_offset(k).unsafe_load()
            var b_end = b_indptr.unsafe_offset(k + 1).unsafe_load()
            for b_idx in range(b_start, b_end):
                var j = b_indices.unsafe_offset(b_idx).unsafe_load()
                if m_ptr.unsafe_offset(j).unsafe_load() != i:
                    m_ptr.unsafe_offset(j).unsafe_store(i)
                    row_cnt += 1
        nnz_est += row_cnt
        if row_cnt > max_row_nnz:
            max_row_nnz = row_cnt

    var c_data = List[Scalar[dtype]](capacity=nnz_est)
    var c_indices = List[Int](capacity=nnz_est)
    var accumulator = List[Scalar[dtype]](capacity=N)
    accumulator.resize(N, 0)
    var acc_ptr = accumulator.unsafe_ptr()
    var row_cols = List[Int](capacity=max_row_nnz)
    for j in range(N):
        m_ptr.unsafe_offset(j).unsafe_store(-1)

    # Pass 2: Numeric Gustavson scatter-accumulate reusing row_cols.
    for i in range(M):
        row_cols.clear()
        var a_start = a_indptr.unsafe_offset(i).unsafe_load()
        var a_end = a_indptr.unsafe_offset(i + 1).unsafe_load()

        for a_idx in range(a_start, a_end):
            var k = a_indices.unsafe_offset(a_idx).unsafe_load()
            var a_val = a_data.unsafe_offset(a_idx).unsafe_load()
            var b_start = b_indptr.unsafe_offset(k).unsafe_load()
            var b_end = b_indptr.unsafe_offset(k + 1).unsafe_load()

            for b_idx in range(b_start, b_end):
                var j = b_indices.unsafe_offset(b_idx).unsafe_load()
                var prod = a_val * b_data.unsafe_offset(b_idx).unsafe_load()
                if m_ptr.unsafe_offset(j).unsafe_load() != i:
                    m_ptr.unsafe_offset(j).unsafe_store(i)
                    row_cols.append(j)
                    acc_ptr.unsafe_offset(j).unsafe_store(prod)
                else:
                    var cur = acc_ptr.unsafe_offset(j).unsafe_load()
                    acc_ptr.unsafe_offset(j).unsafe_store(cur + prod)

        var rc_ptr = row_cols.unsafe_ptr()
        var row_len = len(row_cols)
        for idx in range(row_len):
            var j = rc_ptr.unsafe_offset(idx).unsafe_load()
            var val = acc_ptr.unsafe_offset(j).unsafe_load()
            if val != 0:
                c_data.append(val)
                c_indices.append(j)
            acc_ptr.unsafe_offset(j).unsafe_store(0)

        ci_ptr.unsafe_offset(i + 1).unsafe_store(len(c_data))

    return CSRMatrix[dtype](M, N, c_data^, c_indices^, c_indptr^)
