from ..core.matrix import Matrix
from ..utils.random import PRNG, permutation


def _lower_bound[
    dtype: DType
](values: List[Scalar[dtype]], target: Scalar[dtype]) -> Int:
    """Return the first index whose sorted value is >= target."""
    var lo = 0
    var hi = len(values)
    while lo < hi:
        var mid = (lo + hi) // 2
        if values[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _encode_categories[
    dtype: DType
](
    X: Matrix[dtype],
    mut codes: List[Int],
    mut categories: List[List[Scalar[dtype]]],
):
    """Replace every value by its rank among the distinct values of its column.

    Values are compared in their own dtype, so no two distinct inputs share a
    code.

    Args:
        X: Categorical matrix of shape $(N, D)$.
        codes: Output row-major code buffer of length $N \\cdot D$.
        categories: Output sorted distinct values of each column.
    """
    var n = X.rows
    var d = X.cols
    codes = List[Int](length=n * d, fill=0)
    categories = List[List[Scalar[dtype]]](capacity=d)

    @parameter
    def _less(a: Scalar[dtype], b: Scalar[dtype]) -> Bool:
        return Bool(a < b)

    for j in range(d):
        var col = List[Scalar[dtype]](capacity=n)
        for i in range(n):
            col.append(X[i, j])
        sort[_less](col)
        var uniq = List[Scalar[dtype]]()
        for i in range(n):
            if len(uniq) == 0 or col[i] != uniq[len(uniq) - 1]:
                uniq.append(col[i])
        for i in range(n):
            codes[i * d + j] = _lower_bound(uniq, X[i, j])
        categories.append(uniq^)


def _matching_dissim(
    codes: List[Int], row: Int, centroids: List[Int], c: Int, d: Int
) -> Int:
    """Count the attributes where a sample and a centroid disagree."""
    var dist = 0
    var r = row * d
    var cr = c * d
    for j in range(d):
        if codes[r + j] != centroids[cr + j]:
            dist += 1
    return dist


def _nearest_mode(
    codes: List[Int], row: Int, centroids: List[Int], k: Int, d: Int
) -> Int:
    """Index of the closest centroid under matching dissimilarity (lowest wins ties).
    """
    var best = 0
    var best_dist = _matching_dissim(codes, row, centroids, 0, d)
    for c in range(1, k):
        var dist = _matching_dissim(codes, row, centroids, c, d)
        if dist < best_dist:
            best_dist = dist
            best = c
    return best


def _labels_and_cost(
    codes: List[Int],
    centroids: List[Int],
    n: Int,
    k: Int,
    d: Int,
    mut labels: List[Int],
) -> Int:
    """Assign every sample to its nearest centroid and return the total mismatch count.
    """
    var cost = 0
    for i in range(n):
        var c = _nearest_mode(codes, i, centroids, k, d)
        labels[i] = c
        cost += _matching_dissim(codes, i, centroids, c, d)
    return cost


def _copy_row_to_centroid(
    codes: List[Int], row: Int, mut centroids: List[Int], c: Int, d: Int
):
    for j in range(d):
        centroids[c * d + j] = codes[row * d + j]


def _init_random(
    codes: List[Int], n: Int, k: Int, d: Int, seed: Int
) -> List[Int]:
    """Pick k distinct samples uniformly at random as the initial modes."""
    var perm = permutation(n, seed)
    var centroids = List[Int](length=k * d, fill=0)
    for c in range(k):
        _copy_row_to_centroid(codes, perm[c], centroids, c, d)
    return centroids^


def _init_huang(
    codes: List[Int], n: Int, k: Int, d: Int, mut rng: PRNG
) -> List[Int]:
    """Huang (1998) initialization.

    Draws each attribute of each mode from that attribute's empirical
    distribution, then snaps every mode to its closest sample, preferring a
    sample not already used by an earlier mode.
    """
    var centroids = List[Int](length=k * d, fill=0)
    for j in range(d):
        for c in range(k):
            var r = rng.next_int(n)
            centroids[c * d + j] = codes[r * d + j]

    for c in range(k):
        var best_row = -1
        var best_dist = d + 1
        var fallback_row = 0
        var fallback_dist = d + 1
        for i in range(n):
            var dist = _matching_dissim(codes, i, centroids, c, d)
            if dist < fallback_dist:
                fallback_dist = dist
                fallback_row = i
            if dist < best_dist:
                var duplicate = False
                for prev in range(c):
                    if _matching_dissim(codes, i, centroids, prev, d) == 0:
                        duplicate = True
                        break
                if not duplicate:
                    best_dist = dist
                    best_row = i
        var chosen = best_row if best_row >= 0 else fallback_row
        _copy_row_to_centroid(codes, chosen, centroids, c, d)
    return centroids^


def _init_cao(
    codes: List[Int],
    n: Int,
    k: Int,
    d: Int,
    offsets: List[Int],
    total_categories: Int,
) -> List[Int]:
    """Cao et al. (2009) density-based deterministic initialization.

    The first mode is the densest sample, where density is the mean relative
    frequency of a sample's attribute values. Each further mode maximizes
    density times the dissimilarity to the closest mode chosen so far.
    """
    var global_freq = List[Int](length=total_categories, fill=0)
    for i in range(n):
        for j in range(d):
            global_freq[offsets[j] + codes[i * d + j]] += 1

    var density = List[Float64](length=n, fill=0.0)
    var denom = Float64(n) * Float64(d)
    var first = 0
    for i in range(n):
        var s = 0
        for j in range(d):
            s += global_freq[offsets[j] + codes[i * d + j]]
        density[i] = Float64(s) / denom
        if density[i] > density[first]:
            first = i

    var centroids = List[Int](length=k * d, fill=0)
    _copy_row_to_centroid(codes, first, centroids, 0, d)

    var min_score = List[Float64](length=n, fill=0.0)
    for i in range(n):
        min_score[i] = (
            Float64(_matching_dissim(codes, i, centroids, 0, d)) * density[i]
        )

    for c in range(1, k):
        var chosen = 0
        var best_score: Float64 = -1.0
        for i in range(n):
            if min_score[i] > best_score:
                best_score = min_score[i]
                chosen = i
        _copy_row_to_centroid(codes, chosen, centroids, c, d)
        for i in range(n):
            var score = (
                Float64(_matching_dissim(codes, i, centroids, c, d))
                * density[i]
            )
            if score < min_score[i]:
                min_score[i] = score
    return centroids^


def _mode_code(freq: List[Int], base: Int, n_categories: Int) -> Int:
    """Most frequent code in freq[base : base + n_categories] (smallest code wins ties).
    """
    var best = 0
    var best_count = -1
    for t in range(n_categories):
        var count = freq[base + t]
        if count > best_count:
            best_count = count
            best = t
    return best


struct _KModesRun(Movable):
    """Outcome of one k-modes run from a single initialization."""

    var centroids: List[Int]
    var labels: List[Int]
    var cost: Int
    var n_iter: Int
    var epoch_costs: List[Float64]

    def __init__(
        out self,
        var centroids: List[Int],
        var labels: List[Int],
        cost: Int,
        n_iter: Int,
        var epoch_costs: List[Float64],
    ):
        self.centroids = centroids^
        self.labels = labels^
        self.cost = cost
        self.n_iter = n_iter
        self.epoch_costs = epoch_costs^


struct _ModeTables(Movable):
    """Per-cluster category counts that keep each mode current as samples move.
    """

    var k: Int
    var d: Int
    var total: Int
    var offsets: List[Int]
    var n_categories: List[Int]
    var freq: List[Int]
    var sizes: List[Int]

    def __init__(
        out self,
        k: Int,
        d: Int,
        offsets: List[Int],
        n_categories: List[Int],
        total: Int,
    ):
        self.k = k
        self.d = d
        self.total = total
        self.offsets = offsets.copy()
        self.n_categories = n_categories.copy()
        self.freq = List[Int](length=k * total, fill=0)
        self.sizes = List[Int](length=k, fill=0)

    def base(self, c: Int, j: Int) -> Int:
        return c * self.total + self.offsets[j]

    def add(mut self, codes: List[Int], row: Int, c: Int):
        self.sizes[c] += 1
        for j in range(self.d):
            self.freq[self.base(c, j) + codes[row * self.d + j]] += 1

    def mode(self, c: Int, j: Int) -> Int:
        return _mode_code(self.freq, self.base(c, j), self.n_categories[j])

    def move(
        mut self,
        codes: List[Int],
        row: Int,
        to_c: Int,
        from_c: Int,
        mut centroids: List[Int],
        mut membership: List[Int],
    ):
        """Move a sample between clusters, updating both modes incrementally.

        The destination mode switches to the sample's value only when that value
        becomes strictly more frequent; the source mode is recomputed only if it
        held the departing value.
        """
        membership[row] = to_c
        self.sizes[to_c] += 1
        self.sizes[from_c] -= 1
        var d = self.d
        for j in range(d):
            var code = codes[row * d + j]
            var to_base = self.base(to_c, j)
            self.freq[to_base + code] += 1
            var to_mode = centroids[to_c * d + j]
            if self.freq[to_base + to_mode] < self.freq[to_base + code]:
                centroids[to_c * d + j] = code

            var from_base = self.base(from_c, j)
            self.freq[from_base + code] -= 1
            if centroids[from_c * d + j] == code:
                centroids[from_c * d + j] = self.mode(from_c, j)


def _run_kmodes(
    codes: List[Int],
    n: Int,
    d: Int,
    k: Int,
    offsets: List[Int],
    n_categories: List[Int],
    total: Int,
    var centroids: List[Int],
    max_iter: Int,
    mut rng: PRNG,
) -> _KModesRun:
    """Run Huang's k-modes iterations from the given initial modes."""
    var tables = _ModeTables(k, d, offsets, n_categories, total)
    var membership = List[Int](length=n, fill=0)
    for i in range(n):
        var c = _nearest_mode(codes, i, centroids, k, d)
        membership[i] = c
        tables.add(codes, i, c)

    for c in range(k):
        for j in range(d):
            if tables.sizes[c] == 0:
                var r = rng.next_int(n)
                centroids[c * d + j] = codes[r * d + j]
            else:
                centroids[c * d + j] = tables.mode(c, j)

    var labels = List[Int](length=n, fill=0)
    var cost = _labels_and_cost(codes, centroids, n, k, d, labels)
    var epoch_costs = List[Float64]()
    epoch_costs.append(Float64(cost))

    var n_iter = 0
    var converged = False
    while n_iter < max_iter and not converged:
        n_iter += 1
        var moves = 0
        for i in range(n):
            var c = _nearest_mode(codes, i, centroids, k, d)
            var old_c = membership[i]
            if c == old_c:
                continue
            moves += 1
            tables.move(codes, i, c, old_c, centroids, membership)

            if tables.sizes[old_c] == 0:
                # Refill the emptied cluster with a random member of the largest one.
                var from_c = 0
                for cc in range(1, k):
                    if tables.sizes[cc] > tables.sizes[from_c]:
                        from_c = cc
                var members = List[Int]()
                for r in range(n):
                    if membership[r] == from_c:
                        members.append(r)
                var pick = members[rng.next_int(len(members))]
                tables.move(codes, pick, old_c, from_c, centroids, membership)

        var new_cost = _labels_and_cost(codes, centroids, n, k, d, labels)
        converged = moves == 0 or new_cost >= cost
        epoch_costs.append(Float64(new_cost))
        cost = new_cost

    return _KModesRun(centroids^, labels^, cost, n_iter, epoch_costs^)


def _unique_rows(codes: List[Int], n: Int, d: Int, limit: Int) -> List[Int]:
    """Indices of the first occurrence of each distinct row, stopping past limit.
    """
    var firsts = List[Int]()
    for i in range(n):
        var seen = False
        for u in range(len(firsts)):
            var same = True
            var a = i * d
            var b = firsts[u] * d
            for j in range(d):
                if codes[a + j] != codes[b + j]:
                    same = False
                    break
            if same:
                seen = True
                break
        if not seen:
            firsts.append(i)
            if len(firsts) > limit:
                break
    return firsts^
