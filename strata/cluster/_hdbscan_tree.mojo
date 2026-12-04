from std.math import inf, isinf, isnan, max, min, nan
from ..core.matrix import Matrix
from ._density import _distance


struct _SingleLinkage(Movable):
    """Single-linkage dendrogram in SciPy format.

    Merge t joins nodes left[t] and right[t] at distance value[t] into node
    n + t, which holds size[t] samples. Nodes below n are samples.
    """

    var left: List[Int]
    var right: List[Int]
    var value: List[Float64]
    var size: List[Int]

    def __init__(out self, n_merges: Int):
        self.left = List[Int](length=n_merges, fill=0)
        self.right = List[Int](length=n_merges, fill=0)
        self.value = List[Float64](length=n_merges, fill=0.0)
        self.size = List[Int](length=n_merges, fill=0)


struct _CondensedTree(Movable):
    """Condensed cluster tree as parent/child edges.

    Clusters are numbered from n (the root) upward and samples are 0..n-1.
    Each edge records the lambda (1 / distance) at which the child left the
    parent and the child's size.
    """

    var parent: List[Int]
    var child: List[Int]
    var lam: List[Float64]
    var size: List[Int]

    def __init__(out self):
        self.parent = List[Int]()
        self.child = List[Int]()
        self.lam = List[Float64]()
        self.size = List[Int]()

    def add(mut self, parent: Int, child: Int, lam: Float64, size: Int):
        self.parent.append(parent)
        self.child.append(child)
        self.lam.append(lam)
        self.size.append(size)

    def n_clusters(self, n: Int) -> Int:
        """Number of cluster nodes, root included."""
        var top = n
        for r in range(len(self.parent)):
            top = max(top, self.parent[r])
        return top - n + 1


def _mutual_reachability_mst[
    dtype: DType
](
    X: Matrix[dtype],
    core: List[Float64],
    metric_id: Int,
    p: Float64,
    alpha: Float64,
    mut edge_a: List[Int],
    mut edge_b: List[Int],
    mut edge_w: List[Float64],
) raises:
    """Prim's minimum spanning tree over mutual reachability distances.

    $$
    d_{mreach}(a, b) = \\max\\left(c(a), c(b), d(a, b) / \\alpha\\right)
    $$

    Distances are computed on the fly, so memory stays $O(N)$. Edge order and
    tie-breaking follow scikit-learn's mst_from_data_matrix. Distances that
    overflow (or are NaN) count as infinite; when only such edges remain, the
    first sample outside the tree joins it with an infinite weight.
    """
    var n = X.rows
    edge_a = List[Int](length=n - 1, fill=0)
    edge_b = List[Int](length=n - 1, fill=0)
    edge_w = List[Float64](length=n - 1, fill=0.0)
    var in_tree = List[Bool](length=n, fill=False)
    var min_reach = List[Float64](length=n, fill=inf[DType.float64]())
    var sources = List[Int](length=n, fill=0)
    var current = 0
    for i in range(n - 1):
        in_tree[current] = True
        var current_core = core[current]
        var best = inf[DType.float64]()
        var best_source = current
        var best_node = -1
        for j in range(n):
            if in_tree[j]:
                continue
            if best_node == -1:
                best_node = j
            var reach_j = min_reach[j]
            var d = _distance(X, current, X, j, metric_id, p) / alpha
            var mreach = max(max(current_core, core[j]), d)
            if isnan(mreach):
                mreach = inf[DType.float64]()
            if mreach < reach_j:
                min_reach[j] = mreach
                sources[j] = current
                if mreach < best:
                    best = mreach
                    best_source = current
                    best_node = j
            elif reach_j < best:
                best = reach_j
                best_source = sources[j]
                best_node = j
        edge_a[i] = best_source
        edge_b[i] = best_node
        edge_w[i] = best
        current = best_node


def _find_root(mut parent: List[Int], x: Int) -> Int:
    var root = x
    while parent[root] != -1:
        root = parent[root]
    var cur = x
    while cur != root:
        var nxt = parent[cur]
        parent[cur] = root
        cur = nxt
    return root


def _single_linkage(
    edge_a: List[Int], edge_b: List[Int], edge_w: List[Float64]
) -> _SingleLinkage:
    """Merge MST edges in increasing weight (stable on ties) into a dendrogram.
    """
    var m = len(edge_w)
    var n = m + 1
    var order = List[Int](capacity=m)
    for i in range(m):
        order.append(i)

    @parameter
    def _lighter(x: Int, y: Int) -> Bool:
        if edge_w[x] == edge_w[y]:
            return x < y
        return edge_w[x] < edge_w[y]

    sort[_lighter](order)

    var parent = List[Int](length=2 * n - 1, fill=-1)
    var node_size = List[Int](length=2 * n - 1, fill=1)
    var tree = _SingleLinkage(m)
    for t in range(m):
        var e = order[t]
        var ra = _find_root(parent, edge_a[e])
        var rb = _find_root(parent, edge_b[e])
        var merged = n + t
        tree.left[t] = ra
        tree.right[t] = rb
        tree.value[t] = edge_w[e]
        tree.size[t] = node_size[ra] + node_size[rb]
        node_size[merged] = tree.size[t]
        parent[ra] = merged
        parent[rb] = merged
    return tree^


def _bfs_hierarchy(tree: _SingleLinkage, root: Int, n: Int) -> List[Int]:
    """Nodes under root in breadth-first order (left child before right)."""
    var result = List[Int]()
    var queue = List[Int]()
    queue.append(root)
    while len(queue) > 0:
        var next_queue = List[Int]()
        for q in range(len(queue)):
            var node = queue[q]
            result.append(node)
            if node >= n:
                next_queue.append(tree.left[node - n])
                next_queue.append(tree.right[node - n])
        queue = next_queue^
    return result^


def _condense_tree(
    tree: _SingleLinkage, n: Int, min_cluster_size: Int
) -> _CondensedTree:
    """Collapse the dendrogram so every split leaves clusters of min_cluster_size.

    Walking down from the root, a split where both sides have at least
    min_cluster_size samples creates two new clusters. Otherwise the smaller
    side's samples fall out of the current cluster at that lambda and the
    larger side keeps the current cluster's label.
    """
    var root = 2 * (n - 1)
    var next_label = n + 1
    var node_list = _bfs_hierarchy(tree, root, n)
    var relabel = List[Int](length=root + 1, fill=0)
    relabel[root] = n
    var ignore = List[Bool](length=root + 1, fill=False)
    var condensed = _CondensedTree()

    for k in range(len(node_list)):
        var node = node_list[k]
        if ignore[node] or node < n:
            continue
        var left = tree.left[node - n]
        var right = tree.right[node - n]
        var distance = tree.value[node - n]
        var lam = 1.0 / distance if distance > 0.0 else inf[DType.float64]()
        var left_count = tree.size[left - n] if left >= n else 1
        var right_count = tree.size[right - n] if right >= n else 1
        var keep_left = left_count >= min_cluster_size
        var keep_right = right_count >= min_cluster_size

        if keep_left and keep_right:
            relabel[left] = next_label
            next_label += 1
            condensed.add(relabel[node], relabel[left], lam, left_count)
            relabel[right] = next_label
            next_label += 1
            condensed.add(relabel[node], relabel[right], lam, right_count)
            continue

        if keep_left:
            relabel[left] = relabel[node]
        if keep_right:
            relabel[right] = relabel[node]
        if not keep_left:
            var subtree = _bfs_hierarchy(tree, left, n)
            for s in range(len(subtree)):
                var sub = subtree[s]
                if sub < n:
                    condensed.add(relabel[node], sub, lam, 1)
                ignore[sub] = True
        if not keep_right:
            var subtree = _bfs_hierarchy(tree, right, n)
            for s in range(len(subtree)):
                var sub = subtree[s]
                if sub < n:
                    condensed.add(relabel[node], sub, lam, 1)
                ignore[sub] = True
    return condensed^


def _compute_stability(condensed: _CondensedTree, n: Int) -> List[Float64]:
    """Excess of mass of each cluster, indexed by cluster id - n.

    $$
    S(C) = \\sum_{x \\in C} \\left(\\lambda_x - \\lambda_{birth}(C)\\right)
    $$
    """
    var rows = len(condensed.parent)
    var largest = n
    for r in range(rows):
        largest = max(largest, condensed.child[r])
    var births = List[Float64](length=largest + 1, fill=nan[DType.float64]())
    for r in range(rows):
        births[condensed.child[r]] = condensed.lam[r]
    births[n] = 0.0

    var stability = List[Float64](length=condensed.n_clusters(n), fill=0.0)
    for r in range(rows):
        var parent = condensed.parent[r]
        stability[parent - n] += (condensed.lam[r] - births[parent]) * Float64(
            condensed.size[r]
        )
    return stability^


struct _ClusterTree:
    """Cluster-to-cluster edges of a condensed tree, indexed by id - n."""

    var n: Int
    var n_nodes: Int
    var children: List[List[Int]]
    var parent: List[Int]
    var birth: List[Float64]
    var size: List[Int]
    var n_edges: Int

    def __init__(out self, condensed: _CondensedTree, n: Int):
        self.n = n
        self.n_nodes = condensed.n_clusters(n)
        self.children = List[List[Int]](capacity=self.n_nodes)
        for _ in range(self.n_nodes):
            self.children.append(List[Int]())
        self.parent = List[Int](length=self.n_nodes, fill=-1)
        self.birth = List[Float64](length=self.n_nodes, fill=0.0)
        self.size = List[Int](length=self.n_nodes, fill=0)
        self.n_edges = 0
        for r in range(len(condensed.parent)):
            if condensed.size[r] <= 1:
                continue
            var c = condensed.child[r] - n
            var p = condensed.parent[r] - n
            self.children[p].append(c)
            self.parent[c] = p
            self.birth[c] = condensed.lam[r]
            self.size[c] = condensed.size[r]
            self.n_edges += 1

    def descendants(self, c: Int) -> List[Int]:
        """Clusters strictly below c, breadth first."""
        var out = List[Int]()
        var queue = self.children[c].copy()
        while len(queue) > 0:
            var next_queue = List[Int]()
            for q in range(len(queue)):
                out.append(queue[q])
                for k in range(len(self.children[queue[q]])):
                    next_queue.append(self.children[queue[q]][k])
            queue = next_queue^
        return out^


def _traverse_upwards(
    tree: _ClusterTree, epsilon: Float64, leaf: Int, allow_single_cluster: Bool
) -> Int:
    """Climb from leaf to the first ancestor born above distance epsilon."""
    var node = leaf
    while True:
        var parent = tree.parent[node]
        if parent == 0:
            return parent if allow_single_cluster else node
        if 1.0 / tree.birth[parent] > epsilon:
            return parent
        node = parent


def _epsilon_search(
    tree: _ClusterTree,
    candidates: List[Bool],
    epsilon: Float64,
    allow_single_cluster: Bool,
) -> List[Bool]:
    """Merge candidate clusters born below distance epsilon into an ancestor."""
    var selected = List[Bool](length=tree.n_nodes, fill=False)
    var processed = List[Bool](length=tree.n_nodes, fill=False)
    for c in range(tree.n_nodes):
        if not candidates[c]:
            continue
        if 1.0 / tree.birth[c] < epsilon:
            if not processed[c]:
                var target = _traverse_upwards(
                    tree, epsilon, c, allow_single_cluster
                )
                selected[target] = True
                var below = tree.descendants(target)
                for k in range(len(below)):
                    processed[below[k]] = True
        else:
            selected[c] = True
    return selected^


def _select_clusters(
    condensed: _CondensedTree,
    var stability: List[Float64],
    n: Int,
    method: String,
    allow_single_cluster: Bool,
    epsilon: Float64,
    max_cluster_size: Int,
) -> List[Bool]:
    """Choose flat clusters by excess of mass ('eom') or as leaves ('leaf').

    Returns:
        List[Bool]: Whether each cluster (indexed by id - n) is selected.
    """
    var tree = _ClusterTree(condensed, n)
    var k = tree.n_nodes
    var lowest = 0 if allow_single_cluster else 1
    var eligible = List[Bool](length=k, fill=False)
    for c in range(lowest, k):
        eligible[c] = True
    if allow_single_cluster:
        var root_size = 0
        for t in range(len(tree.children[0])):
            root_size += tree.size[tree.children[0][t]]
        tree.size[0] = root_size
    var size_limit = max_cluster_size if max_cluster_size > 0 else n + 1

    var is_cluster = eligible.copy()
    if method == "eom":
        for c in range(k - 1, lowest - 1, -1):
            var subtree_stability: Float64 = 0.0
            for t in range(len(tree.children[c])):
                subtree_stability += stability[tree.children[c][t]]
            if subtree_stability > stability[c] or tree.size[c] > size_limit:
                is_cluster[c] = False
                stability[c] = subtree_stability
            else:
                var below = tree.descendants(c)
                for t in range(len(below)):
                    is_cluster[below[t]] = False

        # A selected root has no selected descendants left to merge.
        if epsilon != 0.0 and tree.n_edges > 0 and not is_cluster[0]:
            var chosen = _epsilon_search(
                tree, is_cluster, epsilon, allow_single_cluster
            )
            for c in range(k):
                is_cluster[c] = eligible[c] and chosen[c]
    else:
        var leaves = List[Bool](length=k, fill=False)
        if tree.n_edges > 0:
            for c in range(1, k):
                leaves[c] = len(tree.children[c]) == 0
        var chosen = leaves.copy()
        if epsilon != 0.0:
            chosen = _epsilon_search(
                tree, leaves, epsilon, allow_single_cluster
            )
        for c in range(k):
            is_cluster[c] = eligible[c] and chosen[c]
    return is_cluster^


def _label_and_score(
    condensed: _CondensedTree,
    selected: List[Bool],
    n: Int,
    allow_single_cluster: Bool,
    epsilon: Float64,
    mut labels: List[Int],
    mut probabilities: List[Float64],
):
    """Label samples by their nearest selected ancestor and score membership.

    A sample's probability is the lambda at which it left its cluster's tree,
    capped at and divided by the largest lambda among the cluster's direct
    children. When the root is the only cluster, samples that left the root
    before the threshold lambda stay noise.
    """
    var rows = len(condensed.parent)
    var k = len(selected)
    var label_of = List[Int](length=k, fill=-1)
    var n_selected = 0
    for c in range(k):
        if selected[c]:
            label_of[c] = n_selected
            n_selected += 1

    var deaths = List[Float64](length=k, fill=0.0)
    var root_max_lambda: Float64 = 0.0
    var rep = List[Int](length=n + k, fill=n)
    var point_lambda = List[Float64](length=n, fill=0.0)
    for r in range(rows):
        var parent = condensed.parent[r]
        var child = condensed.child[r]
        var lam = condensed.lam[r]
        deaths[parent - n] = max(deaths[parent - n], lam)
        if parent == n:
            root_max_lambda = max(root_max_lambda, lam)
        if child >= n and selected[child - n]:
            rep[child] = child
        else:
            rep[child] = rep[parent]
        if child < n:
            point_lambda[child] = lam

    var single_root = allow_single_cluster and n_selected == 1 and selected[0]
    var threshold = 1.0 / epsilon if epsilon != 0.0 else root_max_lambda

    labels = List[Int](length=n, fill=-1)
    probabilities = List[Float64](length=n, fill=0.0)
    for i in range(n):
        var cluster = rep[i] - n
        if cluster == 0 and not (single_root and point_lambda[i] >= threshold):
            continue
        labels[i] = label_of[cluster]
        var max_lambda = deaths[cluster]
        if max_lambda == 0.0 or isinf(point_lambda[i]):
            probabilities[i] = 1.0
        else:
            probabilities[i] = min(point_lambda[i], max_lambda) / max_lambda
