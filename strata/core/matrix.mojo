from std.math import sqrt
from std.memory import unsafe_memcpy
from ._simd import _simd_width_of
from std.python import PythonObject
from .types import ArrayLike
from .view import MatrixView
from ..exceptions.errors import DimensionMismatchError, InvalidParameterError


struct Matrix[dtype: DType = DType.float64](
    ArrayLike, Copyable, Movable, Writable
):
    """Dense 2D row-major matrix container with striding and view support.

    Provides contiguous buffer allocation, SIMD-compatible row-major layout,
    slicing, element-wise arithmetic, and BLAS/LAPACK interop.

    Parameters:
        dtype: Numerical data type of matrix elements. Default DType.float64.

    Attributes:
        rows: Number of matrix rows ($N$).
        cols: Number of matrix columns ($D$).
        data: Flat 1D buffer of matrix elements in row-major order.

    Examples:
        ```mojo
        from strata.core import Matrix

        var A = Matrix[DType.float64](2, 3, fill=1.0)
        var B = Matrix[DType.float64].eye(3)
        var C = A.dot(B)
        ```
    """

    var rows: Int
    var cols: Int
    var data: List[Scalar[Self.dtype]]

    def __init__(out self, rows: Int, cols: Int, fill: Scalar[Self.dtype] = 0):
        """Initialize a Matrix of shape (rows, cols) filled with a constant value.

        Args:
            rows: Number of rows ($N >= 0$).
            cols: Number of columns ($D >= 0$).
            fill: Constant scalar value to fill the buffer. Default 0.
        """
        self.rows = rows
        self.cols = cols
        var total = rows * cols
        var d = List[Scalar[Self.dtype]](capacity=total)
        if total > 0:
            d.resize(total, fill)
        self.data = d^

    @staticmethod
    def _uninitialized(rows: Int, cols: Int) -> Self:
        """Create a Matrix with an uninitialized element buffer of shape (rows, cols).
        """
        var total = rows * cols
        var d = List[Scalar[Self.dtype]](capacity=total)
        if total > 0:
            d.resize(unsafe_uninit_length=total)
        return Self(rows, cols, d^)

    def __init__(
        out self, rows: Int, cols: Int, var data: List[Scalar[Self.dtype]]
    ):
        """Initialize a Matrix from an existing 1D buffer.

        Args:
            rows: Number of rows ($N >= 0$).
            cols: Number of columns ($D >= 0$).
            data: Flat row-major element buffer of length `rows * cols`.
        """

        self.rows = rows
        self.cols = cols
        self.data = data^

    @staticmethod
    def zeros(rows: Int, cols: Int) -> Self:
        """Create a zero-filled Matrix of shape (rows, cols)."""
        return Self(rows, cols, 0)

    @staticmethod
    def ones(rows: Int, cols: Int) -> Self:
        """Create a one-filled Matrix of shape (rows, cols)."""
        return Self(rows, cols, 1)

    @staticmethod
    def eye(n: Int) -> Self:
        """Create an identity Matrix of shape (n, n)."""
        var res = Self.zeros(n, n)
        for i in range(n):
            res[i, i] = 1
        return res^

    @staticmethod
    def from_numpy(np_arr: PythonObject) raises -> Self:
        from .interop import matrix_from_numpy

        return matrix_from_numpy[Self.dtype](np_arr)

    def to_numpy(self) raises -> PythonObject:
        from .interop import matrix_to_numpy

        return matrix_to_numpy[Self.dtype](self)

    def num_rows(self) -> Int:
        return self.rows

    def num_cols(self) -> Int:
        return self.cols

    def num_elements(self) -> Int:
        return self.rows * self.cols

    def shape(self) -> Tuple[Int, Int]:
        return (self.rows, self.cols)

    def view(ref self) -> MatrixView[Self.dtype, origin_of(self.data[0])]:
        return MatrixView[Self.dtype, origin_of(self.data[0])](
            self.data.unsafe_ptr(), self.rows, self.cols, self.cols, 1
        )

    def slice_rows(
        ref self, start_row: Int, end_row: Int
    ) raises -> MatrixView[Self.dtype, origin_of(self.data[0])]:
        return self.view().slice_rows(start_row, end_row)

    def slice_cols(
        ref self, start_col: Int, end_col: Int
    ) raises -> MatrixView[Self.dtype, origin_of(self.data[0])]:
        return self.view().slice_cols(start_col, end_col)

    def slice_2d(
        ref self,
        start_row: Int,
        end_row: Int,
        start_col: Int,
        end_col: Int,
    ) raises -> MatrixView[Self.dtype, origin_of(self.data[0])]:
        return self.view().slice_2d(start_row, end_row, start_col, end_col)

    def __getitem__(self, r: Int, c: Int) -> Scalar[Self.dtype]:
        debug_assert(r >= 0 and r < self.rows, "row index out of bounds")
        debug_assert(c >= 0 and c < self.cols, "column index out of bounds")
        return self.data[r * self.cols + c]

    def __setitem__(mut self, r: Int, c: Int, val: Scalar[Self.dtype]):
        debug_assert(r >= 0 and r < self.rows, "row index out of bounds")
        debug_assert(c >= 0 and c < self.cols, "column index out of bounds")
        self.data[r * self.cols + c] = val

    def row(self, r: Int) -> List[Scalar[Self.dtype]]:
        var res = List[Scalar[Self.dtype]](capacity=self.cols)
        var start_idx = r * self.cols
        for c in range(self.cols):
            res.append(self.data[start_idx + c])
        return res^

    def col(self, c: Int) -> List[Scalar[Self.dtype]]:
        var res = List[Scalar[Self.dtype]](capacity=self.rows)
        for r in range(self.rows):
            res.append(self.data[r * self.cols + c])
        return res^

    def cast[target_dtype: DType](self) -> Matrix[target_dtype]:
        """Promotes or converts the Matrix elements to target_dtype."""
        var total = self.rows * self.cols
        var res = Matrix[target_dtype]._uninitialized(self.rows, self.cols)
        if total == 0:
            return res^

        var src_ptr = self.data.unsafe_ptr()
        var dst_ptr = res.data.unsafe_ptr()

        comptime if Self.dtype == target_dtype:
            unsafe_memcpy(
                dest=dst_ptr,
                src=src_ptr.unsafe_bitcast[Scalar[target_dtype]](),
                count=total,
            )
        else:
            comptime simd_w = min(
                _simd_width_of[Self.dtype](), _simd_width_of[target_dtype]()
            )
            var i = 0
            while i + simd_w <= total:
                var v = src_ptr.unsafe_offset(i).unsafe_load[width=simd_w]()
                dst_ptr.unsafe_offset(i).unsafe_store[width=simd_w](
                    v.cast[target_dtype]()
                )
                i += simd_w
            while i < total:
                dst_ptr.unsafe_offset(i).unsafe_store(
                    Scalar[target_dtype](src_ptr.unsafe_offset(i).unsafe_load())
                )
                i += 1
        return res^

    def transpose(self) -> Self:
        var rows = self.rows
        var cols = self.cols
        var res = Self._uninitialized(cols, rows)
        if rows == 0 or cols == 0:
            return res^

        var src_ptr = self.data.unsafe_ptr()
        var dst_ptr = res.data.unsafe_ptr()
        comptime TILE = 32
        for r0 in range(0, rows, TILE):
            var r_max = min(r0 + TILE, rows)
            for c0 in range(0, cols, TILE):
                var c_max = min(c0 + TILE, cols)
                for r in range(r0, r_max):
                    var src_off = r * cols
                    for c in range(c0, c_max):
                        dst_ptr.unsafe_offset(c * rows + r).unsafe_store(
                            src_ptr.unsafe_offset(src_off + c).unsafe_load()
                        )
        return res^

    def select_columns(self, indices: List[Int]) raises -> Self:
        """Extracts an $N \\times K$ submatrix containing only the specified column indices in order.

        Args:
            indices: List of column indices to extract.

        Returns:
            Matrix[dtype]: Submatrix of shape (self.rows, len(indices)).

        Raises:
            InvalidParameterError: If any index is negative or >= self.cols.
        """
        var n_sub_cols = len(indices)
        for i in range(n_sub_cols):
            var c = indices[i]
            if c < 0 or c >= self.cols:
                raise InvalidParameterError.error(
                    "indices[" + String(i) + "]",
                    "Column index "
                    + String(c)
                    + " is out of bounds for matrix with "
                    + String(self.cols)
                    + " columns",
                )

        var res = Self(self.rows, n_sub_cols)
        for r in range(self.rows):
            var row_offset = r * self.cols
            var out_offset = r * n_sub_cols
            for c_idx in range(n_sub_cols):
                var src_col = indices[c_idx]
                res.data[out_offset + c_idx] = self.data[row_offset + src_col]
        return res^

    def select_rows(self, indices: List[Int]) raises -> Self:
        """Extracts an $M \\times D$ submatrix containing only the specified row indices in order.

        Args:
            indices: List of row indices to extract.

        Returns:
            Matrix[dtype]: Submatrix of shape (len(indices), self.cols).

        Raises:
            InvalidParameterError: If any index is negative or >= self.rows.
        """
        var n_sub_rows = len(indices)
        for i in range(n_sub_rows):
            var r = indices[i]
            if r < 0 or r >= self.rows:
                raise InvalidParameterError.error(
                    "indices[" + String(i) + "]",
                    "Row index "
                    + String(r)
                    + " is out of bounds for matrix with "
                    + String(self.rows)
                    + " rows",
                )

        var res = Self(n_sub_rows, self.cols)
        for r_idx in range(n_sub_rows):
            var src_row = indices[r_idx]
            var src_offset = src_row * self.cols
            var out_offset = r_idx * self.cols
            for c in range(self.cols):
                res.data[out_offset + c] = self.data[src_offset + c]
        return res^

    def __add__(self, other: Self) raises -> Self:
        """Element-wise matrix addition."""
        if self.rows != other.rows or self.cols != other.cols:
            raise DimensionMismatchError.error(
                "Matching shapes for addition ("
                + String(self.rows)
                + "x"
                + String(self.cols)
                + ")",
                "(" + String(other.rows) + "x" + String(other.cols) + ")",
                "Matrix.__add__",
            )
        var total = self.rows * self.cols
        var res = Self._uninitialized(self.rows, self.cols)
        if total == 0:
            return res^

        var a_ptr = self.data.unsafe_ptr()
        var b_ptr = other.data.unsafe_ptr()
        var c_ptr = res.data.unsafe_ptr()
        comptime simd_w = _simd_width_of[Self.dtype]()
        var i = 0
        while i + simd_w <= total:
            var va = a_ptr.unsafe_offset(i).unsafe_load[width=simd_w]()
            var vb = b_ptr.unsafe_offset(i).unsafe_load[width=simd_w]()
            c_ptr.unsafe_offset(i).unsafe_store[width=simd_w](va + vb)
            i += simd_w
        while i < total:
            c_ptr.unsafe_offset(i).unsafe_store(
                a_ptr.unsafe_offset(i).unsafe_load()
                + b_ptr.unsafe_offset(i).unsafe_load()
            )
            i += 1
        return res^

    def __sub__(self, other: Self) raises -> Self:
        """Element-wise matrix subtraction."""
        if self.rows != other.rows or self.cols != other.cols:
            raise DimensionMismatchError.error(
                "Matching shapes for subtraction ("
                + String(self.rows)
                + "x"
                + String(self.cols)
                + ")",
                "(" + String(other.rows) + "x" + String(other.cols) + ")",
                "Matrix.__sub__",
            )
        var total = self.rows * self.cols
        var res = Self._uninitialized(self.rows, self.cols)
        if total == 0:
            return res^

        var a_ptr = self.data.unsafe_ptr()
        var b_ptr = other.data.unsafe_ptr()
        var c_ptr = res.data.unsafe_ptr()
        comptime simd_w = _simd_width_of[Self.dtype]()
        var i = 0
        while i + simd_w <= total:
            var va = a_ptr.unsafe_offset(i).unsafe_load[width=simd_w]()
            var vb = b_ptr.unsafe_offset(i).unsafe_load[width=simd_w]()
            c_ptr.unsafe_offset(i).unsafe_store[width=simd_w](va - vb)
            i += simd_w
        while i < total:
            c_ptr.unsafe_offset(i).unsafe_store(
                a_ptr.unsafe_offset(i).unsafe_load()
                - b_ptr.unsafe_offset(i).unsafe_load()
            )
            i += 1
        return res^

    def __mul__(self, other: Self) raises -> Self:
        """Element-wise Hadamard matrix product."""
        if self.rows != other.rows or self.cols != other.cols:
            raise DimensionMismatchError.error(
                "Matching shapes for element-wise multiplication ("
                + String(self.rows)
                + "x"
                + String(self.cols)
                + ")",
                "(" + String(other.rows) + "x" + String(other.cols) + ")",
                "Matrix.__mul__",
            )
        var total = self.rows * self.cols
        var res = Self._uninitialized(self.rows, self.cols)
        if total == 0:
            return res^

        var a_ptr = self.data.unsafe_ptr()
        var b_ptr = other.data.unsafe_ptr()
        var c_ptr = res.data.unsafe_ptr()
        comptime simd_w = _simd_width_of[Self.dtype]()
        var i = 0
        while i + simd_w <= total:
            var va = a_ptr.unsafe_offset(i).unsafe_load[width=simd_w]()
            var vb = b_ptr.unsafe_offset(i).unsafe_load[width=simd_w]()
            c_ptr.unsafe_offset(i).unsafe_store[width=simd_w](va * vb)
            i += simd_w
        while i < total:
            c_ptr.unsafe_offset(i).unsafe_store(
                a_ptr.unsafe_offset(i).unsafe_load()
                * b_ptr.unsafe_offset(i).unsafe_load()
            )
            i += 1
        return res^

    def __mul__(self, scalar: Scalar[Self.dtype]) -> Self:
        """Scalar multiplication."""
        var total = self.rows * self.cols
        var res = Self._uninitialized(self.rows, self.cols)
        if total == 0:
            return res^

        var a_ptr = self.data.unsafe_ptr()
        var c_ptr = res.data.unsafe_ptr()
        comptime simd_w = _simd_width_of[Self.dtype]()
        var s_vec = SIMD[Self.dtype, simd_w](scalar)
        var i = 0
        while i + simd_w <= total:
            var va = a_ptr.unsafe_offset(i).unsafe_load[width=simd_w]()
            c_ptr.unsafe_offset(i).unsafe_store[width=simd_w](va * s_vec)
            i += simd_w
        while i < total:
            c_ptr.unsafe_offset(i).unsafe_store(
                a_ptr.unsafe_offset(i).unsafe_load() * scalar
            )
            i += 1
        return res^

    def __rmul__(self, scalar: Scalar[Self.dtype]) -> Self:
        """Right scalar multiplication."""
        return self * scalar

    def __truediv__(self, scalar: Scalar[Self.dtype]) -> Self:
        """Scalar division."""
        var total = self.rows * self.cols
        var res = Self._uninitialized(self.rows, self.cols)
        if total == 0:
            return res^

        var a_ptr = self.data.unsafe_ptr()
        var c_ptr = res.data.unsafe_ptr()
        comptime simd_w = _simd_width_of[Self.dtype]()
        var s_vec = SIMD[Self.dtype, simd_w](scalar)
        var i = 0
        while i + simd_w <= total:
            var va = a_ptr.unsafe_offset(i).unsafe_load[width=simd_w]()
            c_ptr.unsafe_offset(i).unsafe_store[width=simd_w](va / s_vec)
            i += simd_w
        while i < total:
            c_ptr.unsafe_offset(i).unsafe_store(
                a_ptr.unsafe_offset(i).unsafe_load() / scalar
            )
            i += 1
        return res^

    def __neg__(self) -> Self:
        """Unary negation."""
        var total = self.rows * self.cols
        var res = Self._uninitialized(self.rows, self.cols)
        if total == 0:
            return res^

        var a_ptr = self.data.unsafe_ptr()
        var c_ptr = res.data.unsafe_ptr()
        comptime simd_w = _simd_width_of[Self.dtype]()
        var i = 0
        while i + simd_w <= total:
            var va = a_ptr.unsafe_offset(i).unsafe_load[width=simd_w]()
            c_ptr.unsafe_offset(i).unsafe_store[width=simd_w](-va)
            i += simd_w
        while i < total:
            c_ptr.unsafe_offset(i).unsafe_store(
                -a_ptr.unsafe_offset(i).unsafe_load()
            )
            i += 1
        return res^

    def dot(self, other: Self) raises -> Self:
        from .linalg import gemm

        return gemm[Self.dtype](self, other)

    def dot_vec(
        self, vec: List[Scalar[Self.dtype]]
    ) raises -> List[Scalar[Self.dtype]]:
        from .linalg import dense_dot_vec

        return dense_dot_vec[Self.dtype](self, vec)

    def mean_along_axis_0(self) -> List[Scalar[Self.dtype]]:
        var cols = self.cols
        var rows = self.rows
        if cols == 0:
            return List[Scalar[Self.dtype]]()
        var means = List[Scalar[Self.dtype]](capacity=cols)
        if rows == 0:
            means.resize(cols, 0)
            return means^

        var acc = List[Float64](capacity=cols)
        acc.resize(cols, 0.0)
        var acc_ptr = acc.unsafe_ptr()
        var src_ptr = self.data.unsafe_ptr()

        comptime simd_w = _simd_width_of[DType.float64]()
        for r in range(rows):
            var row_off = r * cols
            var c = 0
            while c + simd_w <= cols:
                var cur = acc_ptr.unsafe_offset(c).unsafe_load[width=simd_w]()
                var row_v = (
                    src_ptr.unsafe_offset(row_off + c)
                    .unsafe_load[width=simd_w]()
                    .cast[DType.float64]()
                )
                acc_ptr.unsafe_offset(c).unsafe_store[width=simd_w](cur + row_v)
                c += simd_w
            while c < cols:
                var cur = acc_ptr.unsafe_offset(c).unsafe_load()
                var val = Float64(
                    src_ptr.unsafe_offset(row_off + c).unsafe_load()
                )
                acc_ptr.unsafe_offset(c).unsafe_store(cur + val)
                c += 1

        var n_rows = Float64(rows)
        means.resize(unsafe_uninit_length=cols)
        var out_ptr = means.unsafe_ptr()
        for c in range(cols):
            out_ptr.unsafe_offset(c).unsafe_store(
                Scalar[Self.dtype](
                    acc_ptr.unsafe_offset(c).unsafe_load() / n_rows
                )
            )
        return means^

    def std_along_axis_0(
        self, means: List[Scalar[Self.dtype]]
    ) -> List[Scalar[Self.dtype]]:
        var cols = self.cols
        var rows = self.rows
        if cols == 0:
            return List[Scalar[Self.dtype]]()
        var stds = List[Scalar[Self.dtype]](capacity=cols)
        if rows == 0:
            stds.resize(cols, 1)
            return stds^

        var means_f64 = List[Float64](capacity=cols)
        means_f64.resize(unsafe_uninit_length=cols)
        var mf_ptr = means_f64.unsafe_ptr()
        var m_ptr = means.unsafe_ptr()
        for c in range(cols):
            mf_ptr.unsafe_offset(c).unsafe_store(
                Float64(m_ptr.unsafe_offset(c).unsafe_load())
            )

        var acc = List[Float64](capacity=cols)
        acc.resize(cols, 0.0)
        var acc_ptr = acc.unsafe_ptr()
        var src_ptr = self.data.unsafe_ptr()

        comptime simd_w = _simd_width_of[DType.float64]()
        for r in range(rows):
            var row_off = r * cols
            var c = 0
            while c + simd_w <= cols:
                var cur = acc_ptr.unsafe_offset(c).unsafe_load[width=simd_w]()
                var row_v = (
                    src_ptr.unsafe_offset(row_off + c)
                    .unsafe_load[width=simd_w]()
                    .cast[DType.float64]()
                )
                var mean_v = mf_ptr.unsafe_offset(c).unsafe_load[width=simd_w]()
                var diff = row_v - mean_v
                acc_ptr.unsafe_offset(c).unsafe_store[width=simd_w](
                    diff.fma(diff, cur)
                )
                c += simd_w
            while c < cols:
                var cur = acc_ptr.unsafe_offset(c).unsafe_load()
                var diff = (
                    Float64(src_ptr.unsafe_offset(row_off + c).unsafe_load())
                    - mf_ptr.unsafe_offset(c).unsafe_load()
                )
                acc_ptr.unsafe_offset(c).unsafe_store(cur + diff * diff)
                c += 1

        var n_rows = Float64(rows)
        stds.resize(unsafe_uninit_length=cols)
        var out_ptr = stds.unsafe_ptr()
        for c in range(cols):
            var s = sqrt(acc_ptr.unsafe_offset(c).unsafe_load() / n_rows)
            if s == 0.0:
                s = 1.0
            out_ptr.unsafe_offset(c).unsafe_store(Scalar[Self.dtype](s))
        return stds^

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "Matrix[",
            String(Self.dtype),
            "](",
            self.rows,
            "x",
            self.cols,
            ")\n[",
        )
        for r in range(self.rows):
            if r > 0:
                writer.write(" ")
            writer.write("[")
            for c in range(self.cols):
                writer.write(self[r, c])
                if c + 1 < self.cols:
                    writer.write(", ")
            writer.write("]")
            if r + 1 < self.rows:
                writer.write("\n")
        writer.write("]")


def hstack[
    dtype: DType = DType.float64
](matrices: List[Matrix[dtype]]) raises -> Matrix[dtype]:
    """Horizontally stacks a list of matrices with matching row counts.

    Args:
        matrices: List of Matrix instances to concatenate along axis 1.

    Returns:
        Matrix[dtype]: Concatenated matrix of shape (rows, sum(cols)).

    Raises:
        InvalidParameterError: If matrices list is empty.
        DimensionMismatchError: If any matrix has a different row count.
    """
    var n_mats = len(matrices)
    if n_mats == 0:
        raise InvalidParameterError.error(
            "matrices", "Cannot hstack empty list of matrices"
        )
    if n_mats == 1:
        return matrices[0].copy()

    var rows = matrices[0].rows
    var total_cols = 0
    for i in range(n_mats):
        if matrices[i].rows != rows:
            raise DimensionMismatchError.error(
                "Matrix 0 has " + String(rows) + " rows",
                "Matrix "
                + String(i)
                + " has "
                + String(matrices[i].rows)
                + " rows",
                "hstack",
            )
        total_cols += matrices[i].cols

    var res = Matrix[dtype](rows, total_cols)
    var col_offset = 0
    for m_idx in range(n_mats):
        var m_cols = matrices[m_idx].cols
        for r in range(rows):
            var src_offset = r * m_cols
            var out_offset = r * total_cols + col_offset
            for c in range(m_cols):
                res.data[out_offset + c] = matrices[m_idx].data[src_offset + c]
        col_offset += m_cols

    return res^


def hstack[
    dtype: DType = DType.float64
](A: Matrix[dtype], B: Matrix[dtype]) raises -> Matrix[dtype]:
    """Horizontally stacks two matrices with matching row counts."""
    var mats = List[Matrix[dtype]](capacity=2)
    mats.append(A.copy())
    mats.append(B.copy())
    return hstack[dtype](mats)


def vstack[
    dtype: DType = DType.float64
](matrices: List[Matrix[dtype]]) raises -> Matrix[dtype]:
    """Vertically stacks a list of matrices with matching column counts.

    Args:
        matrices: List of Matrix instances to concatenate along axis 0.

    Returns:
        Matrix[dtype]: Concatenated matrix of shape (sum(rows), cols).

    Raises:
        InvalidParameterError: If matrices list is empty.
        DimensionMismatchError: If any matrix has a different column count.
    """
    var n_mats = len(matrices)
    if n_mats == 0:
        raise InvalidParameterError.error(
            "matrices", "Cannot vstack empty list of matrices"
        )
    if n_mats == 1:
        return matrices[0].copy()

    var cols = matrices[0].cols
    var total_rows = 0
    for i in range(n_mats):
        if matrices[i].cols != cols:
            raise DimensionMismatchError.error(
                "Matrix 0 has " + String(cols) + " cols",
                "Matrix "
                + String(i)
                + " has "
                + String(matrices[i].cols)
                + " cols",
                "vstack",
            )
        total_rows += matrices[i].rows

    var res = Matrix[dtype](total_rows, cols)
    var row_offset = 0
    for m_idx in range(n_mats):
        var m_rows = matrices[m_idx].rows
        var m_size = m_rows * cols
        var out_offset = row_offset * cols
        for i in range(m_size):
            res.data[out_offset + i] = matrices[m_idx].data[i]
        row_offset += m_rows

    return res^


def vstack[
    dtype: DType = DType.float64
](A: Matrix[dtype], B: Matrix[dtype]) raises -> Matrix[dtype]:
    """Vertically stacks two matrices with matching column counts."""
    var mats = List[Matrix[dtype]](capacity=2)
    mats.append(A.copy())
    mats.append(B.copy())
    return vstack[dtype](mats)
