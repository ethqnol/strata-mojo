from std.math import isnan, isinf
from ..core.matrix import Matrix
from ..utils.random import PRNG, permutation
from ..utils.validation import check_array
from ..exceptions.errors import (
    DataConversionError,
    DimensionMismatchError,
    InvalidParameterError,
)


struct _EncodedFeatures[dtype: DType](Copyable, Movable):
    """Integer-coded categorical matrix paired with per-column category lookup tables.
    """

    var X_enc: Matrix[DType.int64]
    var categories: List[List[Scalar[Self.dtype]]]

    def __init__(
        out self,
        var X_enc: Matrix[DType.int64],
        var categories: List[List[Scalar[Self.dtype]]],
    ):
        self.X_enc = X_enc^
        self.categories = categories^

    def __init__(out self, *, copy: Self):
        self.X_enc = copy.X_enc.copy()
        var cats = List[List[Scalar[Self.dtype]]](capacity=len(copy.categories))
        for j in range(len(copy.categories)):
            cats.append(copy.categories[j].copy())
        self.categories = cats^

    def __init__(out self, *, deinit move: Self):
        self.X_enc = move.X_enc^
        self.categories = move.categories^


@fieldwise_init
struct _AssignResult(Copyable, Movable):
    """Result of assigning samples to nearest modes."""

    var cost: Int
    var moves: Int


def _safe_cast_category[
    in_dtype: DType, out_dtype: DType
](val: Scalar[in_dtype], row: Int, col: Int) raises -> Scalar[out_dtype]:
    """Validate and losslessly cast a categorical value to `out_dtype`.

    Rejects NaN/Inf, fractional float-to-integer casts, integer precision loss
    in floating targets (e.g. > 2^53 for Float64 or > 2^24 for Float32), and
    signed/unsigned range overflows before performing any potentially lossy cast.
    Normalizes -0.0 to +0.0 for floating types.
    """
    comptime if in_dtype == out_dtype:
        comptime if in_dtype.is_floating_point():
            if isnan(val) or isinf(val):
                raise InvalidParameterError.error(
                    "X",
                    "Input contains NaN or infinity at ("
                    + String(row)
                    + ", "
                    + String(col)
                    + ")",
                )
            if val == 0:
                return Scalar[out_dtype](0)
        return val.cast[out_dtype]()
    elif in_dtype == DType.bool:
        return Scalar[out_dtype](1) if val else Scalar[out_dtype](0)
    elif out_dtype == DType.bool:
        comptime if in_dtype.is_floating_point():
            if isnan(val) or isinf(val):
                raise InvalidParameterError.error(
                    "X",
                    "Input contains NaN or infinity at ("
                    + String(row)
                    + ", "
                    + String(col)
                    + ")",
                )
        if val == 0:
            return Scalar[out_dtype](False)
        if val == 1:
            return Scalar[out_dtype](True)
        raise DataConversionError.error(
            "Cannot losslessly convert categorical value "
            + String(val)
            + " at ("
            + String(row)
            + ", "
            + String(col)
            + ") from "
            + String(in_dtype)
            + " to "
            + String(out_dtype)
        )
    elif in_dtype.is_floating_point():
        if isnan(val) or isinf(val):
            raise InvalidParameterError.error(
                "X",
                "Input contains NaN or infinity at ("
                + String(row)
                + ", "
                + String(col)
                + ")",
            )
        var clean_val = Scalar[in_dtype](0) if val == 0 else val
        comptime if out_dtype.is_floating_point():
            var out = clean_val.cast[out_dtype]()
            if isinf(out) or out.cast[in_dtype]() != clean_val:
                raise DataConversionError.error(
                    "Cannot losslessly convert categorical value "
                    + String(clean_val)
                    + " at ("
                    + String(row)
                    + ", "
                    + String(col)
                    + ") from "
                    + String(in_dtype)
                    + " to "
                    + String(out_dtype)
                )
            return out
        else:
            var f = Float64(clean_val)
            comptime if out_dtype == DType.int64:
                if f < -9223372036854775808.0 or f >= 9223372036854775808.0:
                    raise DataConversionError.error(
                        "Cannot losslessly convert out-of-range value "
                        + String(clean_val)
                        + " at ("
                        + String(row)
                        + ", "
                        + String(col)
                        + ") to "
                        + String(out_dtype)
                    )
            elif out_dtype == DType.uint64:
                if f < 0.0 or f >= 18446744073709551616.0:
                    raise DataConversionError.error(
                        "Cannot losslessly convert out-of-range value "
                        + String(clean_val)
                        + " at ("
                        + String(row)
                        + ", "
                        + String(col)
                        + ") to "
                        + String(out_dtype)
                    )
            else:
                if f < Float64(Scalar[out_dtype].MIN) or f > Float64(
                    Scalar[out_dtype].MAX
                ):
                    raise DataConversionError.error(
                        "Cannot losslessly convert out-of-range value "
                        + String(clean_val)
                        + " at ("
                        + String(row)
                        + ", "
                        + String(col)
                        + ") to "
                        + String(out_dtype)
                    )
            var out = clean_val.cast[out_dtype]()
            if out.cast[in_dtype]() != clean_val:
                raise DataConversionError.error(
                    "Cannot losslessly convert categorical value "
                    + String(clean_val)
                    + " at ("
                    + String(row)
                    + ", "
                    + String(col)
                    + ") from "
                    + String(in_dtype)
                    + " to "
                    + String(out_dtype)
                )
            return out
    else:
        comptime if out_dtype.is_floating_point():
            var out = val.cast[out_dtype]()
            if isinf(out):
                raise DataConversionError.error(
                    "Cannot losslessly convert categorical value "
                    + String(val)
                    + " at ("
                    + String(row)
                    + ", "
                    + String(col)
                    + ") from "
                    + String(in_dtype)
                    + " to "
                    + String(out_dtype)
                )
            var f_out = Float64(out)
            comptime if in_dtype == DType.int64:
                if (
                    f_out < -9223372036854775808.0
                    or f_out >= 9223372036854775808.0
                ):
                    raise DataConversionError.error(
                        "Cannot losslessly convert categorical value "
                        + String(val)
                        + " at ("
                        + String(row)
                        + ", "
                        + String(col)
                        + ") from "
                        + String(in_dtype)
                        + " to "
                        + String(out_dtype)
                    )
            elif in_dtype == DType.uint64:
                if f_out < 0.0 or f_out >= 18446744073709551616.0:
                    raise DataConversionError.error(
                        "Cannot losslessly convert categorical value "
                        + String(val)
                        + " at ("
                        + String(row)
                        + ", "
                        + String(col)
                        + ") from "
                        + String(in_dtype)
                        + " to "
                        + String(out_dtype)
                    )
            else:
                if f_out < Float64(Scalar[in_dtype].MIN) or f_out > Float64(
                    Scalar[in_dtype].MAX
                ):
                    raise DataConversionError.error(
                        "Cannot losslessly convert categorical value "
                        + String(val)
                        + " at ("
                        + String(row)
                        + ", "
                        + String(col)
                        + ") from "
                        + String(in_dtype)
                        + " to "
                        + String(out_dtype)
                    )
            if out.cast[in_dtype]() != val:
                raise DataConversionError.error(
                    "Cannot losslessly convert categorical value "
                    + String(val)
                    + " at ("
                    + String(row)
                    + ", "
                    + String(col)
                    + ") from "
                    + String(in_dtype)
                    + " to "
                    + String(out_dtype)
                )
            return out
        else:
            comptime if in_dtype.is_signed() and not out_dtype.is_signed():
                if val < 0:
                    raise DataConversionError.error(
                        "Cannot losslessly convert negative value "
                        + String(val)
                        + " at ("
                        + String(row)
                        + ", "
                        + String(col)
                        + ") to unsigned "
                        + String(out_dtype)
                    )
                if (
                    val.cast[DType.uint64]()
                    > Scalar[out_dtype].MAX.cast[DType.uint64]()
                ):
                    raise DataConversionError.error(
                        "Cannot losslessly convert out-of-range value "
                        + String(val)
                        + " at ("
                        + String(row)
                        + ", "
                        + String(col)
                        + ") to "
                        + String(out_dtype)
                    )
            elif not in_dtype.is_signed() and out_dtype.is_signed():
                if (
                    val.cast[DType.uint64]()
                    > Scalar[out_dtype].MAX.cast[DType.uint64]()
                ):
                    raise DataConversionError.error(
                        "Cannot losslessly convert out-of-range value "
                        + String(val)
                        + " at ("
                        + String(row)
                        + ", "
                        + String(col)
                        + ") to "
                        + String(out_dtype)
                    )
            elif in_dtype.is_signed() and out_dtype.is_signed():
                var v64 = val.cast[DType.int64]()
                if (
                    v64 < Scalar[out_dtype].MIN.cast[DType.int64]()
                    or v64 > Scalar[out_dtype].MAX.cast[DType.int64]()
                ):
                    raise DataConversionError.error(
                        "Cannot losslessly convert out-of-range value "
                        + String(val)
                        + " at ("
                        + String(row)
                        + ", "
                        + String(col)
                        + ") to "
                        + String(out_dtype)
                    )
            else:
                if (
                    val.cast[DType.uint64]()
                    > Scalar[out_dtype].MAX.cast[DType.uint64]()
                ):
                    raise DataConversionError.error(
                        "Cannot losslessly convert out-of-range value "
                        + String(val)
                        + " at ("
                        + String(row)
                        + ", "
                        + String(col)
                        + ") to "
                        + String(out_dtype)
                    )
            return val.cast[out_dtype]()


def _binary_search_category[
    dtype: DType
](categories: List[Scalar[dtype]], value: Scalar[dtype]) -> Int:
    """Return sorted index of `value` in `categories`, or -1 if absent."""
    var lo = 0
    var hi = len(categories)
    while lo < hi:
        var mid = (lo + hi) // 2
        if categories[mid] < value:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(categories) and categories[lo] == value:
        return lo
    return -1


def encode_features[
    in_dtype: DType, cat_dtype: DType
](X: Matrix[in_dtype]) raises -> _EncodedFeatures[cat_dtype]:
    """Encode a categorical matrix into lossless Int64 codes and lookup tables.

    Args:
        X: Input categorical matrix of shape (N, D).

    Returns:
        _EncodedFeatures[cat_dtype] containing Int64 codes and per-column
        sorted unique category values.
    """
    check_array[in_dtype](X)
    var n = X.rows
    var d = X.cols

    var X_enc = Matrix[DType.int64](n, d, 0)
    var categories = List[List[Scalar[cat_dtype]]](capacity=d)

    for j in range(d):
        var cast_col = List[Scalar[cat_dtype]](capacity=n)
        for i in range(n):
            cast_col.append(
                _safe_cast_category[in_dtype, cat_dtype](X[i, j], i, j)
            )

        var sorted_col = cast_col.copy()
        sort(sorted_col)

        var uniques = List[Scalar[cat_dtype]]()
        for i in range(n):
            if i == 0 or sorted_col[i] != sorted_col[i - 1]:
                uniques.append(sorted_col[i])

        for i in range(n):
            X_enc[i, j] = Int64(_binary_search_category(uniques, cast_col[i]))

        categories.append(uniques^)

    return _EncodedFeatures[cat_dtype](X_enc^, categories^)


def encode_features_with_categories[
    in_dtype: DType, cat_dtype: DType
](
    X: Matrix[in_dtype], categories: List[List[Scalar[cat_dtype]]]
) raises -> Matrix[DType.int64]:
    """Encode a categorical matrix using pre-fitted per-column categories.

    Unseen categories are encoded as -1 so they never match any valid mode code.
    """
    check_array[in_dtype](X)
    var n = X.rows
    var d = X.cols
    if d != len(categories):
        raise DimensionMismatchError.error(
            "X.cols == " + String(len(categories)),
            "X.cols == " + String(d),
            "encode_features_with_categories",
        )

    var X_enc = Matrix[DType.int64](n, d, 0)
    for j in range(d):
        for i in range(n):
            var val = _safe_cast_category[in_dtype, cat_dtype](X[i, j], i, j)
            X_enc[i, j] = Int64(_binary_search_category(categories[j], val))

    return X_enc^


def decode_centroids[
    cat_dtype: DType
](
    centroids_enc: Matrix[DType.int64],
    categories: List[List[Scalar[cat_dtype]]],
) raises -> Matrix[cat_dtype]:
    """Decode Int64-coded centroids back into original categorical values."""
    var k = centroids_enc.rows
    var d = centroids_enc.cols
    if d != len(categories):
        raise DimensionMismatchError.error(
            "centroids.cols == " + String(len(categories)),
            "centroids.cols == " + String(d),
            "decode_centroids",
        )

    var decoded = Matrix[cat_dtype](k, d, 0)
    for c in range(k):
        for j in range(d):
            var code = Int(centroids_enc[c, j])
            var n_cats = len(categories[j])
            if code < 0 or code >= n_cats:
                raise InvalidParameterError.error(
                    "centroids_enc",
                    "Encoded category code "
                    + String(code)
                    + " out of range [0, "
                    + String(n_cats)
                    + ") for feature "
                    + String(j),
                )
            decoded[c, j] = categories[j][code]

    return decoded^


def _normalize_kmodes_init(init: String) raises -> String:
    """Validate and canonicalize KModes initialization method name."""
    if init == "cao" or init == "Cao" or init == "CAO":
        return "cao"
    if init == "huang" or init == "Huang" or init == "HUANG":
        return "huang"
    if init == "random" or init == "Random" or init == "RANDOM":
        return "random"
    raise InvalidParameterError.error(
        "init",
        "init='"
        + init
        + "' is unsupported. Expected 'cao', 'huang', or 'random'.",
    )


def _hamming_distance(
    X_enc: Matrix[DType.int64],
    row_x: Int,
    C_enc: Matrix[DType.int64],
    row_c: Int,
) -> Int:
    """Compute exact Hamming dissimilarity (mismatch count) between two rows."""
    var d = X_enc.cols
    comptime simd_w = 4
    var x_ptr = X_enc.data.unsafe_ptr()
    var c_ptr = C_enc.data.unsafe_ptr()
    var x_offset = row_x * d
    var c_offset = row_c * d

    var ones = SIMD[DType.int64, simd_w](1)
    var zeros = SIMD[DType.int64, simd_w](0)
    var diff_simd = SIMD[DType.int64, simd_w](0)
    var j = 0
    while j + simd_w <= d:
        var x_vec = x_ptr.unsafe_offset(x_offset + j).unsafe_load[
            width=simd_w
        ]()
        var c_vec = c_ptr.unsafe_offset(c_offset + j).unsafe_load[
            width=simd_w
        ]()
        diff_simd += x_vec.ne(c_vec).select(ones, zeros)
        j += simd_w

    var dist = Int(diff_simd.reduce_add())
    while j < d:
        if (
            x_ptr.unsafe_offset(x_offset + j).unsafe_load()
            != c_ptr.unsafe_offset(c_offset + j).unsafe_load()
        ):
            dist += 1
        j += 1

    return dist


def _hamming_distance_row_list(
    X_enc: Matrix[DType.int64], row_x: Int, proto: List[Int64]
) -> Int:
    """Compute Hamming dissimilarity between X_enc[row_x] and a 1D prototype list.
    """
    var d = X_enc.cols
    var x_ptr = X_enc.data.unsafe_ptr()
    var x_offset = row_x * d
    var dist = 0
    for j in range(d):
        if x_ptr.unsafe_offset(x_offset + j).unsafe_load() != proto[j]:
            dist += 1
    return dist


def _compute_hamming_distances(
    X_enc: Matrix[DType.int64], C_enc: Matrix[DType.int64]
) -> Matrix[DType.float64]:
    """Compute pairwise (N, K) Hamming dissimilarity matrix."""
    var n = X_enc.rows
    var k = C_enc.rows
    var dists = Matrix[DType.float64](n, k, 0.0)
    for i in range(n):
        for c in range(k):
            dists[i, c] = Float64(_hamming_distance(X_enc, i, C_enc, c))
    return dists^


def _assign_nearest_and_cost(
    X_enc: Matrix[DType.int64],
    C_enc: Matrix[DType.int64],
    mut labels: List[Int],
    mut min_dists: List[Int],
    preserve_ties: Bool = False,
) -> _AssignResult:
    """Assign each row to its nearest mode by Hamming distance and return total cost and moves.
    """
    var n = X_enc.rows
    var k = C_enc.rows
    var total_cost = 0
    var moves = 0

    for i in range(n):
        var best_cluster = 0
        var best_dist = _hamming_distance(X_enc, i, C_enc, 0)
        for c in range(1, k):
            var dist = _hamming_distance(X_enc, i, C_enc, c)
            if dist < best_dist:
                best_dist = dist
                best_cluster = c

        if preserve_ties:
            var prev_c = labels[i]
            if prev_c >= 0 and prev_c < k and prev_c != best_cluster:
                if _hamming_distance(X_enc, i, C_enc, prev_c) == best_dist:
                    best_cluster = prev_c

        if labels[i] != best_cluster:
            moves += 1
        labels[i] = best_cluster
        min_dists[i] = best_dist
        total_cost += best_dist

    return _AssignResult(total_cost, moves)


def _rows_equal(
    X_enc: Matrix[DType.int64],
    row_x: Int,
    C_enc: Matrix[DType.int64],
    row_c: Int,
) -> Bool:
    """Return True if encoded row `row_x` identically equals centroid `row_c`.
    """
    return _hamming_distance(X_enc, row_x, C_enc, row_c) == 0


def _init_centroids_random_kmodes(
    X_enc: Matrix[DType.int64], n_clusters: Int, seed: Int
) raises -> Matrix[DType.int64]:
    """Select `n_clusters` distinct random observations as initial centroids."""
    var n = X_enc.rows
    var d = X_enc.cols
    if n_clusters > n:
        raise InvalidParameterError.error(
            "n_clusters",
            "n_clusters ("
            + String(n_clusters)
            + ") cannot exceed n_samples ("
            + String(n)
            + ")",
        )

    var perm = permutation(n, seed)
    var centroids = Matrix[DType.int64](n_clusters, d, 0)
    for c in range(n_clusters):
        var sample_idx = perm[c]
        for j in range(d):
            centroids[c, j] = X_enc[sample_idx, j]

    return centroids^


def _init_centroids_huang(
    X_enc: Matrix[DType.int64], n_clusters: Int, seed: Int
) raises -> Matrix[DType.int64]:
    """Initialize KModes centroids using Huang's frequency-based method (1998).

    Samples synthetic mode prototypes per feature proportionally to the empirical
    category distribution, then snaps each prototype to its closest unused real
    observation in `X_enc` to prevent empty initial clusters.
    """
    var n = X_enc.rows
    var d = X_enc.cols
    if n_clusters > n:
        raise InvalidParameterError.error(
            "n_clusters",
            "n_clusters ("
            + String(n_clusters)
            + ") cannot exceed n_samples ("
            + String(n)
            + ")",
        )

    var rng = PRNG(seed)
    var centroids = Matrix[DType.int64](n_clusters, d, 0)
    var used = List[Bool](capacity=n)
    for _ in range(n):
        used.append(False)

    var proto = List[Int64](capacity=d)
    for _ in range(d):
        proto.append(0)

    for c in range(n_clusters):
        for j in range(d):
            var r = rng.next_int(n)
            proto[j] = X_enc[r, j]

        var best_distinct = -1
        var best_distinct_dist = d + 1
        var best_any_unused = -1
        var best_any_dist = d + 1

        for i in range(n):
            if used[i]:
                continue
            var dist = _hamming_distance_row_list(X_enc, i, proto)
            if best_any_unused < 0 or dist < best_any_dist:
                best_any_dist = dist
                best_any_unused = i

            var is_dup = False
            for prev_c in range(c):
                if _rows_equal(X_enc, i, centroids, prev_c):
                    is_dup = True
                    break
            if not is_dup and (best_distinct < 0 or dist < best_distinct_dist):
                best_distinct_dist = dist
                best_distinct = i

        var chosen = best_distinct if best_distinct >= 0 else best_any_unused
        used[chosen] = True
        for j in range(d):
            centroids[c, j] = X_enc[chosen, j]

    return centroids^


def _init_centroids_cao(
    X_enc: Matrix[DType.int64], n_categories: List[Int], n_clusters: Int
) raises -> Matrix[DType.int64]:
    """Initialize KModes centroids deterministically via Cao et al. (2009).

    Selects the first centroid as the observation with highest average category
    frequency density, and each subsequent centroid as the unused observation
    maximizing `density(x) * min_{m < k} d_H(x, c_m)`.
    """
    var n = X_enc.rows
    var d = X_enc.cols
    if n_clusters > n:
        raise InvalidParameterError.error(
            "n_clusters",
            "n_clusters ("
            + String(n_clusters)
            + ") cannot exceed n_samples ("
            + String(n)
            + ")",
        )

    var freq = List[List[Int]](capacity=d)
    for j in range(d):
        var n_cat = n_categories[j]
        var col_freq = List[Int](capacity=n_cat)
        for _ in range(n_cat):
            col_freq.append(0)
        for i in range(n):
            col_freq[Int(X_enc[i, j])] += 1
        freq.append(col_freq^)

    var dens = List[Float64](capacity=n)
    var denom = Float64(n * d)
    for i in range(n):
        var count_sum = 0
        for j in range(d):
            count_sum += freq[j][Int(X_enc[i, j])]
        dens.append(Float64(count_sum) / denom)

    var centroids = Matrix[DType.int64](n_clusters, d, 0)
    var used = List[Bool](capacity=n)
    for _ in range(n):
        used.append(False)

    var first_idx = 0
    var max_dens = dens[0]
    for i in range(1, n):
        if dens[i] > max_dens:
            max_dens = dens[i]
            first_idx = i

    used[first_idx] = True
    for j in range(d):
        centroids[0, j] = X_enc[first_idx, j]

    if n_clusters == 1:
        return centroids^

    var min_dist = List[Int](capacity=n)
    for i in range(n):
        min_dist.append(_hamming_distance(X_enc, i, centroids, 0))

    for c in range(1, n_clusters):
        var best_idx = -1
        var best_score = -1.0
        var best_zero_dens = -1.0

        for i in range(n):
            if used[i]:
                continue
            var score = dens[i] * Float64(min_dist[i])
            if best_idx < 0 or score > best_score:
                best_idx = i
                best_score = score
                best_zero_dens = dens[i]
            elif (
                score == 0.0 and best_score == 0.0 and dens[i] > best_zero_dens
            ):
                best_idx = i
                best_zero_dens = dens[i]

        used[best_idx] = True
        for j in range(d):
            centroids[c, j] = X_enc[best_idx, j]

        if c + 1 < n_clusters:
            for i in range(n):
                var dist = _hamming_distance(X_enc, i, centroids, c)
                if dist < min_dist[i]:
                    min_dist[i] = dist

    return centroids^


def _update_modes_and_reseed_empty(
    X_enc: Matrix[DType.int64],
    mut centroids_enc: Matrix[DType.int64],
    mut labels: List[Int],
    mut min_dists: List[Int],
    max_cat: Int,
    mut counts_scratch: List[Int],
    mut cluster_counts: List[Int],
    mut cluster_offsets: List[Int],
    mut cluster_samples: List[Int],
) -> Bool:
    """Recover empty clusters if any, then update per-cluster feature modes."""
    var n = X_enc.rows
    var d = X_enc.cols
    var k = centroids_enc.rows
    var changed = False

    for c in range(k):
        cluster_counts[c] = 0
    for i in range(n):
        cluster_counts[labels[i]] += 1

    # Reseed any empty cluster using the farthest sample from a non-singleton cluster
    for c in range(k):
        if cluster_counts[c] == 0:
            var best_i = -1
            var best_dist = -1
            var best_donor_size = -1
            for i in range(n):
                var old_c = labels[i]
                var old_size = cluster_counts[old_c]
                if old_size > 1:
                    var dist_i = min_dists[i]
                    if dist_i > best_dist or (
                        dist_i == best_dist and old_size > best_donor_size
                    ):
                        best_i = i
                        best_dist = dist_i
                        best_donor_size = old_size

            var donor_c = labels[best_i]
            cluster_counts[donor_c] -= 1
            cluster_counts[c] += 1
            labels[best_i] = c
            min_dists[best_i] = 0
            changed = True

    # Group sample indices by cluster in O(N)
    cluster_offsets[0] = 0
    for c in range(k):
        cluster_offsets[c + 1] = cluster_offsets[c] + cluster_counts[c]
        cluster_counts[c] = cluster_offsets[c]

    for i in range(n):
        var c = labels[i]
        cluster_samples[cluster_counts[c]] = i
        cluster_counts[c] += 1

    # Compute exact mode per (cluster, feature), preserving current mode on ties
    for c in range(k):
        var start = cluster_offsets[c]
        var end = cluster_offsets[c + 1]
        for j in range(d):
            for idx in range(start, end):
                var cat = Int(X_enc[cluster_samples[idx], j])
                counts_scratch[cat] += 1

            var cur_mode = Int(centroids_enc[c, j])
            var best_cat = -1
            var best_count = -1
            if (
                cur_mode >= 0
                and cur_mode < max_cat
                and counts_scratch[cur_mode] > 0
            ):
                best_cat = cur_mode
                best_count = counts_scratch[cur_mode]

            for idx in range(start, end):
                var cat = Int(X_enc[cluster_samples[idx], j])
                var cnt = counts_scratch[cat]
                if cnt > best_count or (
                    cnt == best_count
                    and best_cat != cur_mode
                    and (best_cat < 0 or cat < best_cat)
                ):
                    best_count = cnt
                    best_cat = cat

            for idx in range(start, end):
                var cat = Int(X_enc[cluster_samples[idx], j])
                counts_scratch[cat] = 0

            if Int64(best_cat) != centroids_enc[c, j]:
                centroids_enc[c, j] = Int64(best_cat)
                changed = True

    return changed
