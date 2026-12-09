from std.math import isnan, isinf
from ..base.estimator import Clusterer
from ..core.matrix import Matrix
from ..utils.validation import check_array, check_is_fitted
from ..exceptions.errors import (
    DataConversionError,
    DimensionMismatchError,
    InvalidParameterError,
)
from ..io.serializer import (
    BufferWriter,
    BufferReader,
    Serializable,
    write_header,
    check_header,
)
from ._kmodes import (
    _EncodedFeatures,
    _AssignResult,
    encode_features,
    encode_features_with_categories,
    decode_centroids,
    _normalize_kmodes_init,
    _compute_hamming_distances,
    _assign_nearest_and_cost,
    _init_centroids_random_kmodes,
    _init_centroids_huang,
    _init_centroids_cao,
    _update_modes_and_reseed_empty,
)


struct KModes[compute_dtype: DType = DType.float64](
    Clusterer, Copyable, Movable, Serializable
):
    """K-Modes clustering for categorical data using Hamming dissimilarity.

    Partitions $N$ categorical observations into $K$ clusters by minimizing the
    sum of within-cluster Hamming dissimilarities against cluster modes
    $\\mu_c$:

    $$
    \\arg\\min_{C} \\sum_{i=1}^{N} \\min_{c \\in \\{1, \\dots, K\\}} d_H(x_i, \\mu_c), \\quad
    d_H(x, \\mu) = \\sum_{j=1}^{D} \\mathbb{I}(x_j \\neq \\mu_j)
    $$

    Features are losslessly encoded into contiguous ``Int64`` category codes
    paired with per-feature sorted lookup tables so centroids are updated by
    exact discrete mode selection and decoded without floating-point or integer
    casting precision loss. Supports both floating-point and integer dtypes for
    ``compute_dtype``.

    Parameters:
        compute_dtype: Storage dtype for category tables and decoded centroids.
            Default DType.float64.

    Args:
        n_clusters: Number of clusters to form ($K > 0$). Default 8.
        init: Centroid initialization method (``'cao'``, ``'huang'``, or
            ``'random'``). Default ``'cao'``.
        n_init: Number of random restarts when ``init`` is ``'huang'`` or
            ``'random'`` (``'cao'`` is deterministic and runs once). Default 10.
        max_iter: Maximum number of mode-update iterations per run. Default 100.
        random_state: PRNG seed for ``'huang'`` and ``'random'`` initializations.
            Default 42.

    Attributes:
        cluster_centroids_: Decoded cluster mode centroids of shape $(K, D)$.
        labels_: Cluster assignment indices for each training sample of length $N$.
        cost_: Sum of Hamming dissimilarities of training samples to their
            assigned cluster mode.
        n_iter_: Number of iterations executed in the best run.
        n_features_in_: Number of features seen during fit.
        categories_: Sorted unique category values observed per feature.
        is_fitted: Boolean flag indicating whether the estimator has been fitted.

    Raises:
        InvalidParameterError: If hyperparameters are invalid or data contains
            NaN/Inf.
        DataConversionError: If input values cannot be losslessly represented in
            ``compute_dtype``.
        DimensionMismatchError: If feature dimensions do not match or input is
            empty.
        NotFittedError: If inference methods are called before fitting.

    Examples:
        ```mojo
        from strata.cluster import KModes
        from strata.core import Matrix

        var km = KModes[DType.int64](n_clusters=3, init="cao")
        km.fit(X_cat)
        var labels = km.predict(X_test)
        var dists = km.transform(X_test)
        ```
    """

    var n_clusters: Int
    var init: String
    var n_init: Int
    var max_iter: Int
    var random_state: Int

    var is_fitted: Bool
    var cluster_centroids_: Matrix[Self.compute_dtype]
    var labels_: List[Int]
    var cost_: Float64
    var n_iter_: Int
    var n_features_in_: Int
    var categories_: List[List[Scalar[Self.compute_dtype]]]
    var _cluster_centroids_enc_: Matrix[DType.int64]

    def __init__(
        out self,
        n_clusters: Int = 8,
        init: String = "cao",
        n_init: Int = 10,
        max_iter: Int = 100,
        random_state: Int = 42,
    ) raises:
        """Initialize the KModes clustering estimator.

        Args:
            n_clusters: Number of clusters to form ($K > 0$). Default 8.
            init: Initialization strategy ('cao', 'huang', or 'random').
                Default 'cao'.
            n_init: Number of runs with different seeds for stochastic inits.
                Default 10.
            max_iter: Maximum number of iterations per run. Default 100.
            random_state: PRNG seed for deterministic stochastic runs. Default 42.

        Raises:
            InvalidParameterError: If hyperparameters are out of valid bounds.
        """
        comptime assert Self.compute_dtype.is_numeric(), (
            "KModes compute_dtype must be a numeric type (integer or"
            " floating-point)"
        )
        if n_clusters <= 0:
            raise InvalidParameterError.error(
                "n_clusters",
                "n_clusters=" + String(n_clusters) + " must be > 0",
            )
        _ = _normalize_kmodes_init(init)
        if n_init <= 0:
            raise InvalidParameterError.error(
                "n_init", "n_init=" + String(n_init) + " must be > 0"
            )
        if max_iter <= 0:
            raise InvalidParameterError.error(
                "max_iter", "max_iter=" + String(max_iter) + " must be > 0"
            )

        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state

        self.is_fitted = False
        self.cluster_centroids_ = Matrix[Self.compute_dtype](0, 0, 0)
        self.labels_ = List[Int]()
        self.cost_ = 0.0
        self.n_iter_ = 0
        self.n_features_in_ = 0
        self.categories_ = List[List[Scalar[Self.compute_dtype]]]()
        self._cluster_centroids_enc_ = Matrix[DType.int64](0, 0, 0)

    def __init__(out self, *, copy: Self):
        """Deep-copy an existing KModes instance."""
        self.n_clusters = copy.n_clusters
        self.init = copy.init
        self.n_init = copy.n_init
        self.max_iter = copy.max_iter
        self.random_state = copy.random_state

        self.is_fitted = copy.is_fitted
        self.cluster_centroids_ = copy.cluster_centroids_.copy()
        self.labels_ = copy.labels_.copy()
        self.cost_ = copy.cost_
        self.n_iter_ = copy.n_iter_
        self.n_features_in_ = copy.n_features_in_

        var cats = List[List[Scalar[Self.compute_dtype]]](
            capacity=len(copy.categories_)
        )
        for j in range(len(copy.categories_)):
            cats.append(copy.categories_[j].copy())
        self.categories_ = cats^

        self._cluster_centroids_enc_ = copy._cluster_centroids_enc_.copy()

    def __init__(out self, *, deinit move: Self):
        """Move an existing KModes instance."""
        self.n_clusters = move.n_clusters
        self.init = move.init^
        self.n_init = move.n_init
        self.max_iter = move.max_iter
        self.random_state = move.random_state

        self.is_fitted = move.is_fitted
        self.cluster_centroids_ = move.cluster_centroids_^
        self.labels_ = move.labels_^
        self.cost_ = move.cost_
        self.n_iter_ = move.n_iter_
        self.n_features_in_ = move.n_features_in_
        self.categories_ = move.categories_^
        self._cluster_centroids_enc_ = move._cluster_centroids_enc_^

    def copy(self) -> Self:
        """Return a deep copy of the KModes instance."""
        return Self(copy=self)

    def fit[in_dtype: DType](mut self, X: Matrix[in_dtype]) raises:
        """Fit KModes clustering on categorical matrix X.

        Args:
            X: Input categorical matrix of shape $(N, D)$.

        Raises:
            InvalidParameterError: If hyperparameters are invalid, n_clusters > N,
                or X contains NaN/infinity.
            DataConversionError: If X contains values that cannot be losslessly
                represented in `compute_dtype`.
            DimensionMismatchError: If X is empty.
        """
        if self.n_clusters <= 0:
            raise InvalidParameterError.error(
                "n_clusters",
                "n_clusters=" + String(self.n_clusters) + " must be > 0",
            )
        var norm_init = _normalize_kmodes_init(self.init)
        if self.n_init <= 0:
            raise InvalidParameterError.error(
                "n_init", "n_init=" + String(self.n_init) + " must be > 0"
            )
        if self.max_iter <= 0:
            raise InvalidParameterError.error(
                "max_iter", "max_iter=" + String(self.max_iter) + " must be > 0"
            )

        check_array[in_dtype](X)
        var n = X.rows
        var d = X.cols
        var k = self.n_clusters

        if k > n:
            raise InvalidParameterError.error(
                "n_clusters",
                "n_clusters ("
                + String(k)
                + ") cannot exceed n_samples ("
                + String(n)
                + ")",
            )

        var encoded = encode_features[in_dtype, Self.compute_dtype](X)

        var n_categories = List[Int](capacity=d)
        var max_cat = 1
        for j in range(d):
            var n_cat_j = len(encoded.categories[j])
            n_categories.append(n_cat_j)
            if n_cat_j > max_cat:
                max_cat = n_cat_j

        var labels = List[Int](capacity=n)
        var best_labels = List[Int](capacity=n)
        var min_dists = List[Int](capacity=n)
        var cluster_samples = List[Int](capacity=n)
        for _ in range(n):
            labels.append(-1)
            best_labels.append(0)
            min_dists.append(0)
            cluster_samples.append(0)

        var counts_scratch = List[Int](capacity=max_cat)
        for _ in range(max_cat):
            counts_scratch.append(0)

        var cluster_counts = List[Int](capacity=k)
        for _ in range(k):
            cluster_counts.append(0)

        var cluster_offsets = List[Int](capacity=k + 1)
        for _ in range(k + 1):
            cluster_offsets.append(0)

        var effective_n_init = 1 if norm_init == "cao" else self.n_init
        var best_cost = 0
        var best_centroids_enc = Matrix[DType.int64](k, d, 0)
        var best_n_iter = 0

        for run in range(effective_n_init):
            var run_seed = self.random_state + run * 31

            var current_centroids: Matrix[DType.int64]
            if norm_init == "cao":
                current_centroids = _init_centroids_cao(
                    encoded.X_enc, n_categories, k
                )
            elif norm_init == "huang":
                current_centroids = _init_centroids_huang(
                    encoded.X_enc, k, run_seed
                )
            else:
                current_centroids = _init_centroids_random_kmodes(
                    encoded.X_enc, k, run_seed
                )

            for i in range(n):
                labels[i] = -1
                min_dists[i] = 0

            var iter_count = 0
            for iter_idx in range(self.max_iter):
                iter_count = iter_idx + 1
                var assign_res = _assign_nearest_and_cost(
                    encoded.X_enc,
                    current_centroids,
                    labels,
                    min_dists,
                    preserve_ties=(iter_idx > 0),
                )
                if iter_idx > 0 and assign_res.moves == 0:
                    break

                var mode_changed = _update_modes_and_reseed_empty(
                    encoded.X_enc,
                    current_centroids,
                    labels,
                    min_dists,
                    max_cat,
                    counts_scratch,
                    cluster_counts,
                    cluster_offsets,
                    cluster_samples,
                )
                if not mode_changed:
                    break

            var final_res = _assign_nearest_and_cost(
                encoded.X_enc,
                current_centroids,
                labels,
                min_dists,
                preserve_ties=False,
            )

            if run == 0 or final_res.cost < best_cost:
                best_cost = final_res.cost
                best_centroids_enc = current_centroids.copy()
                for i in range(n):
                    best_labels[i] = labels[i]
                best_n_iter = iter_count

        var best_centroids_decoded = decode_centroids[Self.compute_dtype](
            best_centroids_enc, encoded.categories
        )
        var fitted_categories = List[List[Scalar[Self.compute_dtype]]](
            capacity=d
        )
        for j in range(d):
            fitted_categories.append(encoded.categories[j].copy())

        # Commit atomically for strong exception safety
        self.cluster_centroids_ = best_centroids_decoded^
        self._cluster_centroids_enc_ = best_centroids_enc^
        self.labels_ = best_labels^
        self.cost_ = Float64(best_cost)
        self.n_iter_ = best_n_iter
        self.n_features_in_ = d
        self.categories_ = fitted_categories^
        self.is_fitted = True

    def encode[
        in_dtype: DType
    ](self, X: Matrix[in_dtype]) raises -> Matrix[DType.int64]:
        """Encode categorical matrix X into integer codes using fitted categories.

        Unseen categories are encoded as ``-1``.

        Args:
            X: Input categorical matrix of shape $(N, D)$.

        Returns:
            Matrix[DType.int64]: Integer-encoded feature matrix of shape $(N, D)$.

        Raises:
            NotFittedError: If the estimator is not fitted.
            DataConversionError: If values in X cannot be losslessly converted
                to `compute_dtype`.
            DimensionMismatchError: If X is empty or `X.cols != n_features_in_`.
            InvalidParameterError: If X contains NaN or infinity.
        """
        check_is_fitted("KModes", self.is_fitted)
        return encode_features_with_categories[in_dtype, Self.compute_dtype](
            X, self.categories_
        )

    def decode(
        self, encoded: Matrix[DType.int64]
    ) raises -> Matrix[Self.compute_dtype]:
        """Decode integer-encoded feature or centroid rows back to original categories.

        Args:
            encoded: Encoded matrix of shape $(M, D)$ with non-negative codes.

        Returns:
            Matrix[Self.compute_dtype]: Decoded categorical matrix of shape $(M, D)$.

        Raises:
            NotFittedError: If the estimator is not fitted.
            DimensionMismatchError: If `encoded.cols != n_features_in_`.
            InvalidParameterError: If any code is negative or out of bounds for
                its feature's category table.
        """
        check_is_fitted("KModes", self.is_fitted)
        return decode_centroids[Self.compute_dtype](encoded, self.categories_)

    def predict[in_dtype: DType](self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Predict closest cluster index for each sample in X.

        Args:
            X: Input categorical matrix of shape $(N, D)$.

        Returns:
            List[Int]: Cluster label for each sample of length $N$.

        Raises:
            NotFittedError: If the estimator is not fitted.
            DimensionMismatchError: If X is empty or `X.cols != n_features_in_`.
            DataConversionError: If X cannot be losslessly converted.
            InvalidParameterError: If X contains NaN or infinity.
        """
        check_is_fitted("KModes", self.is_fitted)
        var X_enc = encode_features_with_categories[
            in_dtype, Self.compute_dtype
        ](X, self.categories_)
        var labels = List[Int](capacity=X.rows)
        var min_dists = List[Int](capacity=X.rows)
        for _ in range(X.rows):
            labels.append(-1)
            min_dists.append(0)
        _ = _assign_nearest_and_cost(
            X_enc,
            self._cluster_centroids_enc_,
            labels,
            min_dists,
            preserve_ties=False,
        )
        return labels^

    def fit_predict[
        in_dtype: DType
    ](mut self, X: Matrix[in_dtype]) raises -> List[Int]:
        """Fit KModes on X and return cluster assignments.

        Args:
            X: Input categorical matrix of shape $(N, D)$.

        Returns:
            List[Int]: Cluster labels for X of length $N$.

        Raises:
            InvalidParameterError: If hyperparameters are invalid or X has
                NaN/Inf.
            DataConversionError: If X cannot be losslessly converted.
            DimensionMismatchError: If X is empty.
        """
        self.fit[in_dtype](X)
        return self.labels_.copy()

    def transform[
        in_dtype: DType
    ](self, X: Matrix[in_dtype]) raises -> Matrix[DType.float64]:
        """Transform X to a cluster-dissimilarity matrix of Hamming distances.

        Args:
            X: Input categorical matrix of shape $(N, D)$.

        Returns:
            Matrix[DType.float64]: Hamming distance matrix of shape $(N, K)$.

        Raises:
            NotFittedError: If the estimator is not fitted.
            DimensionMismatchError: If X is empty or `X.cols != n_features_in_`.
            DataConversionError: If X cannot be losslessly converted.
            InvalidParameterError: If X contains NaN or infinity.
        """
        check_is_fitted("KModes", self.is_fitted)
        var X_enc = encode_features_with_categories[
            in_dtype, Self.compute_dtype
        ](X, self.categories_)
        return _compute_hamming_distances(X_enc, self._cluster_centroids_enc_)

    def fit_transform[
        in_dtype: DType
    ](mut self, X: Matrix[in_dtype]) raises -> Matrix[DType.float64]:
        """Fit KModes on X and return the Hamming dissimilarity matrix.

        Args:
            X: Input categorical matrix of shape $(N, D)$.

        Returns:
            Matrix[DType.float64]: Hamming distance matrix of shape $(N, K)$.

        Raises:
            InvalidParameterError: If hyperparameters are invalid or X has
                NaN/Inf.
            DataConversionError: If X cannot be losslessly converted.
            DimensionMismatchError: If X is empty.
        """
        self.fit[in_dtype](X)
        return self.transform[in_dtype](X)

    def score[in_dtype: DType](self, X: Matrix[in_dtype]) raises -> Float64:
        """Compute opposite of total Hamming clustering cost on X.

        Args:
            X: Input categorical matrix of shape $(N, D)$.

        Returns:
            Float64: Negated total Hamming dissimilarity ``-cost``.

        Raises:
            NotFittedError: If the estimator is not fitted.
            DimensionMismatchError: If X is empty or `X.cols != n_features_in_`.
            DataConversionError: If X cannot be losslessly converted.
            InvalidParameterError: If X contains NaN or infinity.
        """
        check_is_fitted("KModes", self.is_fitted)
        var X_enc = encode_features_with_categories[
            in_dtype, Self.compute_dtype
        ](X, self.categories_)
        var labels = List[Int](capacity=X.rows)
        var min_dists = List[Int](capacity=X.rows)
        for _ in range(X.rows):
            labels.append(-1)
            min_dists.append(0)
        var res = _assign_nearest_and_cost(
            X_enc,
            self._cluster_centroids_enc_,
            labels,
            min_dists,
            preserve_ties=False,
        )
        return -Float64(res.cost)

    def serialize(self, mut writer: BufferWriter):
        """Serialize KModes hyperparameters and fitted state into BufferWriter.
        """
        write_header(writer, "KModes")
        writer.write_bool(self.is_fitted)
        writer.write_int(self.n_clusters)
        writer.write_string(self.init)
        writer.write_int(self.n_init)
        writer.write_int(self.max_iter)
        writer.write_int(self.random_state)
        writer.write_int(self.n_features_in_)
        writer.write_int(self.n_iter_)
        writer.write_float64(self.cost_)
        writer.write_int_list(self.labels_)
        writer.write_matrix[Self.compute_dtype](self.cluster_centroids_)
        writer.write_matrix[DType.int64](self._cluster_centroids_enc_)
        writer.write_int(len(self.categories_))
        for j in range(len(self.categories_)):
            var cat_mat = Matrix[Self.compute_dtype](
                1, len(self.categories_[j]), self.categories_[j].copy()
            )
            writer.write_matrix[Self.compute_dtype](cat_mat)

    @staticmethod
    def deserialize(mut reader: BufferReader) raises -> Self:
        """Deserialize KModes from BufferReader."""
        check_header(reader, "KModes")
        var is_fitted = reader.read_bool()
        var n_clusters = reader.read_int()
        var init = reader.read_string()
        var n_init = reader.read_int()
        var max_iter = reader.read_int()
        var random_state = reader.read_int()
        var n_features_in_ = reader.read_int()
        var n_iter_ = reader.read_int()
        var cost_ = reader.read_float64()

        if n_clusters <= 0 or n_init <= 0 or max_iter <= 0:
            raise DataConversionError.error(
                "Invalid serialized KModes: non-positive hyperparameter"
            )
        _ = _normalize_kmodes_init(init)
        if (
            n_features_in_ < 0
            or n_iter_ < 0
            or isnan(cost_)
            or isinf(cost_)
            or cost_ < 0.0
        ):
            raise DataConversionError.error(
                "Invalid serialized KModes: corrupt metadata fields"
            )

        var labels_ = reader.read_int_list()
        var cluster_centroids_ = reader.read_matrix[Self.compute_dtype]()
        var centroids_enc_ = reader.read_matrix[DType.int64]()
        var n_cats_cols = reader.read_int()
        if n_cats_cols < 0:
            raise DataConversionError.error(
                "Invalid serialized KModes: negative categories count"
            )

        var categories_ = List[List[Scalar[Self.compute_dtype]]](
            capacity=n_cats_cols
        )
        for _ in range(n_cats_cols):
            var cat_mat = reader.read_matrix[Self.compute_dtype]()
            if cat_mat.rows != 1 or cat_mat.cols < 1:
                raise DataConversionError.error(
                    "Invalid serialized KModes: malformed feature category"
                    " table"
                )
            var col_cats = cat_mat.data.copy()
            for idx in range(len(col_cats)):
                comptime if Self.compute_dtype.is_floating_point():
                    if isnan(col_cats[idx]) or isinf(col_cats[idx]):
                        raise DataConversionError.error(
                            "Invalid serialized KModes: non-finite category"
                        )
                if idx > 0 and col_cats[idx] <= col_cats[idx - 1]:
                    raise DataConversionError.error(
                        "Invalid serialized KModes: categories must be strictly"
                        " sorted and unique"
                    )
            categories_.append(col_cats^)

        if is_fitted:
            if (
                n_features_in_ < 1
                or n_iter_ < 1
                or n_cats_cols != n_features_in_
                or len(labels_) < n_clusters
                or cluster_centroids_.rows != n_clusters
                or cluster_centroids_.cols != n_features_in_
                or centroids_enc_.rows != n_clusters
                or centroids_enc_.cols != n_features_in_
            ):
                raise DataConversionError.error(
                    "Invalid serialized KModes: inconsistent fitted dimensions"
                )
            for i in range(len(labels_)):
                if labels_[i] < 0 or labels_[i] >= n_clusters:
                    raise DataConversionError.error(
                        "Invalid serialized KModes: label out of range"
                    )
            var check_decoded = decode_centroids[Self.compute_dtype](
                centroids_enc_, categories_
            )
            for c in range(n_clusters):
                for j in range(n_features_in_):
                    if check_decoded[c, j] != cluster_centroids_[c, j]:
                        raise DataConversionError.error(
                            "Invalid serialized KModes: encoded/decoded"
                            " centroids mismatch"
                        )
        else:
            if (
                n_features_in_ != 0
                or n_iter_ != 0
                or cost_ != 0.0
                or len(labels_) != 0
                or cluster_centroids_.rows != 0
                or cluster_centroids_.cols != 0
                or centroids_enc_.rows != 0
                or centroids_enc_.cols != 0
                or n_cats_cols != 0
            ):
                raise DataConversionError.error(
                    "Invalid serialized KModes: unfitted model has non-empty"
                    " state"
                )

        var model = Self(
            n_clusters=n_clusters,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            random_state=random_state,
        )
        model.is_fitted = is_fitted
        model.n_features_in_ = n_features_in_
        model.n_iter_ = n_iter_
        model.cost_ = cost_
        model.labels_ = labels_^
        model.cluster_centroids_ = cluster_centroids_^
        model._cluster_centroids_enc_ = centroids_enc_^
        model.categories_ = categories_^
        return model^
