from std.math import exp2, isinf, isnan, log
from ..core.matrix import Matrix
from ..utils.random import PRNG
from ..exceptions.errors import DataConversionError, InvalidParameterError
from ..io.serializer import BufferWriter, BufferReader

# Euler-Mascheroni constant used by the harmonic-number approximation.
comptime EULER_GAMMA: Float64 = 0.5772156649015329

# Threshold redraws before falling back to the node maximum.
comptime MAX_THRESHOLD_DRAWS = 64


# =========================================================================
# Isolation-forest math
# =========================================================================


def average_path_length(n: Int) -> Float64:
    """Returns c(n), the mean unsuccessful-search path length in an n-node BST.

    $c(n) = 2 (\\ln(n - 1) + \\gamma) - 2 (n - 1) / n$ for $n > 2$, with
    $c(n) = 0$ for $n \\le 1$ and $c(2) = 1$. It normalises isolation depths
    and extends the depth of leaves that still hold more than one sample.
    """
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    var nf = Float64(n)
    return 2.0 * (log(nf - 1.0) + EULER_GAMMA) - 2.0 * (nf - 1.0) / nf


def depth_limit(n_samples: Int) -> Int:
    """Returns `ceil(log2(max(n_samples, 2)))` using integer bit length.

    The bit length of `n - 1` equals the ceiling of `log2(n)` for `n >= 2` and
    never overflows or suffers floating-point rounding.
    """
    var m = n_samples - 1 if n_samples > 2 else 1
    var depth = 0
    while m > 0:
        m >>= 1
        depth += 1
    return depth


def anomaly_score(mean_path: Float64, c_norm: Float64) -> Float64:
    """Returns the sklearn-style score $-2^{-\\bar{h}(x) / c(\\psi)}$.

    Lies in $[-1, 0)$; higher means more normal. Requires `c_norm > 0`.
    """
    return -exp2(-mean_path / c_norm)


def percentile(values: List[Float64], q: Float64) -> Float64:
    """Returns the q-th percentile of `values` by NumPy's linear interpolation.

    Uses the virtual index $(q / 100)(n - 1)$ and NumPy's monotone `_lerp`
    (interpolating from the upper neighbour when the fraction is at least 0.5).
    Requires a non-empty list and `q` in $[0, 100]$.
    """
    var sorted_vals = values.copy()
    sort(sorted_vals)
    var n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    var rank = (q / 100.0) * Float64(n - 1)
    var lo = Int(rank)
    if lo < 0:
        lo = 0
    if lo > n - 1:
        lo = n - 1
    var hi = lo + 1 if lo < n - 1 else n - 1
    var t = rank - Float64(lo)
    var a = sorted_vals[lo]
    var b = sorted_vals[hi]
    var diff = b - a
    if t >= 0.5:
        return b - diff * (1.0 - t)
    return a + diff * t


# =========================================================================
# Hyperparameter handling
# =========================================================================


def validate_iforest_params(
    n_estimators: Int,
    max_samples: Int,
    max_samples_ratio: Float64,
    contamination: Float64,
    max_features: Float64,
) raises:
    """Validates IsolationForest hyperparameters.

    Raises:
        InvalidParameterError: If any hyperparameter is out of range.
    """
    if n_estimators < 1:
        raise InvalidParameterError.error(
            "n_estimators",
            "n_estimators must be >= 1, got " + String(n_estimators),
        )
    if max_samples < 0:
        raise InvalidParameterError.error(
            "max_samples",
            "max_samples must be >= 0 (0 means auto), got "
            + String(max_samples),
        )
    if (
        isnan(max_samples_ratio)
        or isinf(max_samples_ratio)
        or max_samples_ratio < 0.0
        or max_samples_ratio > 1.0
    ):
        raise InvalidParameterError.error(
            "max_samples_ratio",
            "max_samples_ratio must be a finite value in [0.0, 1.0] (0.0 means"
            " unset), got "
            + String(max_samples_ratio),
        )
    if max_samples > 0 and max_samples_ratio > 0.0:
        raise InvalidParameterError.error(
            "max_samples",
            "set at most one of max_samples ("
            + String(max_samples)
            + ") and max_samples_ratio ("
            + String(max_samples_ratio)
            + ")",
        )
    if isnan(contamination) or contamination < 0.0 or contamination > 0.5:
        raise InvalidParameterError.error(
            "contamination",
            "contamination must be 0.0 (auto) or in (0.0, 0.5], got "
            + String(contamination),
        )
    if (
        isnan(max_features)
        or isinf(max_features)
        or max_features <= 0.0
        or max_features > 1.0
    ):
        raise InvalidParameterError.error(
            "max_features",
            "max_features must be a finite value in (0.0, 1.0], got "
            + String(max_features),
        )


def resolve_max_samples(
    n_samples: Int, max_samples: Int, max_samples_ratio: Float64
) raises -> Int:
    """Returns the number of rows each tree draws.

    Auto (`max_samples == 0` and `max_samples_ratio == 0.0`) gives
    `min(256, N)`; a positive count is clamped to `N`; a ratio gives
    `Int(ratio * N)`.

    Raises:
        InvalidParameterError: If fewer than 2 rows would be drawn, since
            $c(1) = 0$ cannot normalise path lengths.
    """
    var n_draw: Int
    if max_samples > 0:
        n_draw = max_samples if max_samples < n_samples else n_samples
    elif max_samples_ratio > 0.0:
        n_draw = Int(max_samples_ratio * Float64(n_samples))
    else:
        n_draw = 256 if n_samples > 256 else n_samples
    if n_draw < 2:
        raise InvalidParameterError.error(
            "max_samples",
            "IsolationForest needs at least 2 samples per tree, got "
            + String(n_draw)
            + " from "
            + String(n_samples)
            + " training rows",
        )
    return n_draw


def resolve_n_features(n_features: Int, max_features: Float64) -> Int:
    """Returns `max(1, Int(max_features * D))`, clamped to `D`."""
    var n_feat = Int(max_features * Float64(n_features))
    if n_feat < 1:
        n_feat = 1
    if n_feat > n_features:
        n_feat = n_features
    return n_feat


# =========================================================================
# Flat-array isolation tree
# =========================================================================


def _uniform01(mut rng: PRNG) -> Float64:
    """Returns a uniform double in [0, 1) from the top 53 bits of a draw."""
    return Float64(rng.next_u64() >> 11) * (1.0 / 9007199254740992.0)


def _draw_threshold[
    dtype: DType
](lo: Scalar[dtype], hi: Scalar[dtype], mut rng: PRNG) -> Scalar[dtype]:
    """Draws a split threshold `t` in `(lo, hi]` so both sides are non-empty.

    `t` is uniform in $[lo, hi)$ and rounded to `dtype`; a draw that lands on
    `lo` (left side empty) is redrawn, and after `MAX_THRESHOLD_DRAWS` failures
    `hi` is used. Requires finite `lo < hi`.
    """
    var lo64 = Float64(lo)
    var hi64 = Float64(hi)
    for _ in range(MAX_THRESHOLD_DRAWS):
        var u = _uniform01(rng)
        var span = hi64 - lo64
        var t64: Float64
        if isinf(span):
            t64 = (1.0 - u) * lo64 + u * hi64
        else:
            t64 = lo64 + u * span
        var t = Scalar[dtype](t64)
        if t > hi:
            t = hi
        if t > lo:
            return t
    return hi


struct IsolationTree(Copyable, Movable):
    """Flat-array isolation tree over a fixed feature subset.

    Node `i` is a leaf when `feature[i] == -1` (then `left[i] == right[i] == -1`).
    Internal nodes send `x[features[feature[i]]] < threshold[i]` left and the
    rest right. `feature` indexes the tree's column subset, not `X`. Children
    always have larger ids than their parent.
    """

    var feature: List[Int]
    var threshold: List[Float64]
    var left: List[Int]
    var right: List[Int]
    var n_node_samples: List[Int]

    def __init__(out self):
        self.feature = List[Int]()
        self.threshold = List[Float64]()
        self.left = List[Int]()
        self.right = List[Int]()
        self.n_node_samples = List[Int]()

    def __init__(out self, *, copy: Self):
        self.feature = copy.feature.copy()
        self.threshold = copy.threshold.copy()
        self.left = copy.left.copy()
        self.right = copy.right.copy()
        self.n_node_samples = copy.n_node_samples.copy()

    def n_nodes(self) -> Int:
        """Returns the number of nodes."""
        return len(self.feature)

    def _add_node(mut self, n_samples: Int) -> Int:
        """Appends a leaf holding `n_samples` rows and returns its id."""
        self.feature.append(-1)
        self.threshold.append(0.0)
        self.left.append(-1)
        self.right.append(-1)
        self.n_node_samples.append(n_samples)
        return len(self.feature) - 1

    @staticmethod
    def build[
        dtype: DType
    ](
        X: Matrix[dtype],
        samples: List[Int],
        features: List[Int],
        max_depth: Int,
        mut rng: PRNG,
    ) -> IsolationTree:
        """Grows a tree on rows `samples` of `X` using columns `features`.

        A node becomes a leaf at `max_depth`, with at most one row, or when every
        feature is constant on its rows. Otherwise a feature is chosen uniformly
        among those that are non-constant on the node (by drawing features
        without replacement until a non-constant one appears) and split at a
        threshold from `_draw_threshold`. Requires non-empty `samples` and
        `features` with in-range indices.
        """
        var tree = IsolationTree()
        var idx = samples.copy()
        var n_feat = len(features)
        var order = List[Int](capacity=n_feat)
        for f in range(n_feat):
            order.append(f)

        # Explicit DFS stack of (node id, start, end, depth) over `idx`.
        var st_node = List[Int]()
        var st_start = List[Int]()
        var st_end = List[Int]()
        var st_depth = List[Int]()
        st_node.append(tree._add_node(len(idx)))
        st_start.append(0)
        st_end.append(len(idx))
        st_depth.append(0)

        while len(st_node) > 0:
            var node = st_node.pop()
            var start = st_start.pop()
            var end = st_end.pop()
            var depth = st_depth.pop()
            if depth >= max_depth or end - start <= 1:
                continue

            var chosen = -1
            var lo = Scalar[dtype](0)
            var hi = Scalar[dtype](0)
            var remaining = n_feat
            while remaining > 0:
                var k = rng.next_int(remaining)
                var f = order[k]
                order[k] = order[remaining - 1]
                order[remaining - 1] = f
                remaining -= 1
                var col = features[f]
                var mn = X.data[idx[start] * X.cols + col]
                var mx = mn
                for p in range(start + 1, end):
                    var v = X.data[idx[p] * X.cols + col]
                    if v < mn:
                        mn = v
                    if v > mx:
                        mx = v
                if mx > mn:
                    chosen = f
                    lo = mn
                    hi = mx
                    break
            if chosen < 0:
                continue

            var t = _draw_threshold(lo, hi, rng)
            var col = features[chosen]
            # Partition idx[start:end] so rows with x < t come first.
            var mid = start
            for p in range(start, end):
                if X.data[idx[p] * X.cols + col] < t:
                    var tmp = idx[p]
                    idx[p] = idx[mid]
                    idx[mid] = tmp
                    mid += 1

            var left_id = tree._add_node(mid - start)
            var right_id = tree._add_node(end - mid)
            tree.feature[node] = chosen
            tree.threshold[node] = Float64(t)
            tree.left[node] = left_id
            tree.right[node] = right_id
            st_node.append(right_id)
            st_start.append(mid)
            st_end.append(end)
            st_depth.append(depth + 1)
            st_node.append(left_id)
            st_start.append(start)
            st_end.append(mid)
            st_depth.append(depth + 1)
        return tree^

    def path_length[
        dtype: DType
    ](self, X: Matrix[dtype], row: Int, features: List[Int]) -> Float64:
        """Returns the depth of the leaf reached by row `row` plus c(leaf size).

        Thresholds are exact values of the build dtype, so comparing in
        `Float64` routes every sample exactly as during the build.
        """
        var node = 0
        var depth = 0
        var base = row * X.cols
        while self.feature[node] >= 0:
            var x = Float64(X.data[base + features[self.feature[node]]])
            if x < self.threshold[node]:
                node = self.left[node]
            else:
                node = self.right[node]
            depth += 1
        return Float64(depth) + average_path_length(self.n_node_samples[node])

    def serialize(self, mut writer: BufferWriter):
        """Writes the node count followed by every node's five fields."""
        writer.write_int(self.n_nodes())
        for i in range(self.n_nodes()):
            writer.write_int(self.feature[i])
            writer.write_float64(self.threshold[i])
            writer.write_int(self.left[i])
            writer.write_int(self.right[i])
            writer.write_int(self.n_node_samples[i])

    @staticmethod
    def deserialize(
        mut reader: BufferReader, n_features: Int, max_samples: Int
    ) raises -> IsolationTree:
        """Reads a tree and checks it is a well-formed tree over `n_features`.

        Raises:
            DataConversionError: If the buffer is truncated or the nodes break
                a structural invariant (dangling or backward child ids, feature
                out of range, non-finite threshold, sample counts outside
                $[1, max\\_samples]$).
        """
        var n_nodes = read_length(reader, 40, "isolation tree nodes")
        if n_nodes < 1:
            raise DataConversionError.error(
                "Corrupted IsolationForest buffer: tree has no nodes"
            )
        var tree = IsolationTree()
        for i in range(n_nodes):
            var f = reader.read_int()
            var t = reader.read_float64()
            var l = reader.read_int()
            var r = reader.read_int()
            var n = reader.read_int()
            if n < 1 or n > max_samples:
                raise DataConversionError.error(
                    "Corrupted IsolationForest buffer: node "
                    + String(i)
                    + " holds "
                    + String(n)
                    + " samples"
                )
            if f == -1:
                if l != -1 or r != -1:
                    raise DataConversionError.error(
                        "Corrupted IsolationForest buffer: leaf "
                        + String(i)
                        + " has children"
                    )
            else:
                if f < 0 or f >= n_features:
                    raise DataConversionError.error(
                        "Corrupted IsolationForest buffer: node "
                        + String(i)
                        + " splits on feature "
                        + String(f)
                    )
                if l <= i or l >= n_nodes or r <= i or r >= n_nodes or l == r:
                    raise DataConversionError.error(
                        "Corrupted IsolationForest buffer: node "
                        + String(i)
                        + " has invalid children"
                    )
                if isnan(t) or isinf(t):
                    raise DataConversionError.error(
                        "Corrupted IsolationForest buffer: node "
                        + String(i)
                        + " has a non-finite threshold"
                    )
            tree.feature.append(f)
            tree.threshold.append(t)
            tree.left.append(l)
            tree.right.append(r)
            tree.n_node_samples.append(n)
        return tree^


# =========================================================================
# Forest scoring & bounded deserialization helpers
# =========================================================================


def forest_scores[
    dtype: DType
](
    trees: List[IsolationTree],
    features: List[List[Int]],
    X: Matrix[dtype],
    max_samples: Int,
) -> List[Float64]:
    """Returns the anomaly score of every row of `X` averaged over `trees`.

    Requires a non-empty forest and `max_samples >= 2`.
    """
    var n_rows = X.rows
    var sums = List[Float64](capacity=n_rows)
    for _ in range(n_rows):
        sums.append(0.0)
    for m in range(len(trees)):
        for i in range(n_rows):
            sums[i] += trees[m].path_length(X, i, features[m])
    var n_trees = Float64(len(trees))
    var c_norm = average_path_length(max_samples)
    var scores = List[Float64](capacity=n_rows)
    for i in range(n_rows):
        scores.append(anomaly_score(sums[i] / n_trees, c_norm))
    return scores^


def read_length(
    mut reader: BufferReader, min_bytes_per_item: Int, what: String
) raises -> Int:
    """Reads a length prefix and checks the buffer can hold that many items.

    Bounding by the remaining bytes keeps corrupted lengths from triggering
    huge or negative allocations.

    Raises:
        DataConversionError: If the length is negative or exceeds the buffer.
    """
    var n = reader.read_int()
    var remaining = len(reader.buffer) - reader.cursor
    if n < 0 or n > remaining // min_bytes_per_item:
        raise DataConversionError.error(
            "Corrupted IsolationForest buffer: invalid "
            + what
            + " length "
            + String(n)
        )
    return n


def read_index_list(mut reader: BufferReader, what: String) raises -> List[Int]:
    """Reads a length-prefixed Int list with a bounds-checked length."""
    var n = read_length(reader, 8, what)
    var out = List[Int](capacity=n)
    for _ in range(n):
        out.append(reader.read_int())
    return out^
