from std.math import isnan, nan, inf
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from strata import Dataset, KModes, Matrix, dumps, loads
from strata.base.estimator import fit as fit_ds, predict as predict_ds
from strata.cluster._kmodes import (
    _init_centroids_cao,
    decode_centroids,
    encode_features,
    encode_features_with_categories,
)
from strata.io.serializer import BufferWriter, write_header


def test_kmodes_encode_decode_and_negative_zero() raises:
    # Negative, non-contiguous, fractional categories, plus -0.0 and +0.0 equivalence
    var X = Matrix[DType.float64](4, 2, 0.0)
    X[0, 0] = 10.5
    X[0, 1] = -0.0
    X[1, 0] = -3.25
    X[1, 1] = 0.0
    X[2, 0] = 10.5
    X[2, 1] = 7.5
    X[3, 0] = -3.25
    X[3, 1] = 7.5

    var encoded = encode_features[DType.float64, DType.float64](X)
    assert_equal(len(encoded.categories), 2)
    assert_equal(len(encoded.categories[0]), 2)
    assert_equal(encoded.categories[0][0], -3.25)
    assert_equal(encoded.categories[0][1], 10.5)
    # -0.0 and +0.0 must map to the exact same unique category code
    assert_equal(len(encoded.categories[1]), 2)
    assert_equal(encoded.categories[1][0], 0.0)
    assert_equal(encoded.categories[1][1], 7.5)
    assert_equal(encoded.X_enc[0, 1], encoded.X_enc[1, 1])

    var decoded = decode_centroids[DType.float64](
        encoded.X_enc, encoded.categories
    )
    for i in range(4):
        for j in range(2):
            assert_equal(decoded[i, j], X[i, j])

    # Unseen category must encode as -1
    var X_unseen = Matrix[DType.float64](1, 2, 0.0)
    X_unseen[0, 0] = 999.0
    X_unseen[0, 1] = 0.0
    var enc_unseen = encode_features_with_categories[
        DType.float64, DType.float64
    ](X_unseen, encoded.categories)
    assert_equal(enc_unseen[0, 0], Int64(-1))
    assert_equal(enc_unseen[0, 1], Int64(0))

    # Decoding negative or out-of-range code must raise
    var bad_codes = Matrix[DType.int64](1, 2, 0)
    bad_codes[0, 0] = -1
    with assert_raises():
        _ = decode_centroids[DType.float64](bad_codes, encoded.categories)
    bad_codes[0, 0] = 2
    with assert_raises():
        _ = decode_centroids[DType.float64](bad_codes, encoded.categories)

    # Dimension mismatch in encode/decode helpers must raise
    var bad_dim = Matrix[DType.float64](1, 3, 0.0)
    with assert_raises():
        _ = encode_features_with_categories[DType.float64, DType.float64](
            bad_dim, encoded.categories
        )
    var bad_enc_dim = Matrix[DType.int64](1, 3, 0)
    with assert_raises():
        _ = decode_centroids[DType.float64](bad_enc_dim, encoded.categories)


def test_kmodes_lossless_precision_boundaries() raises:
    # 2^53 and 2^53 + 1 collapse identically in Float64, so Int64 must keep them exact
    # while KModes[DType.float64] must reject the lossy cast cleanly.
    var p53 = Int64(9007199254740992)
    var p53_plus1 = Int64(9007199254740993)

    var X_i64 = Matrix[DType.int64](6, 2, 0)
    X_i64[0, 0] = p53
    X_i64[0, 1] = 1
    X_i64[1, 0] = p53
    X_i64[1, 1] = 1
    X_i64[2, 0] = p53
    X_i64[2, 1] = 1
    X_i64[3, 0] = p53_plus1
    X_i64[3, 1] = 2
    X_i64[4, 0] = p53_plus1
    X_i64[4, 1] = 2
    X_i64[5, 0] = p53_plus1
    X_i64[5, 1] = 2

    var km_i64 = KModes[DType.int64](n_clusters=2, init="cao")
    km_i64.fit(X_i64)
    assert_almost_equal(km_i64.cost_, 0.0, atol=1e-12)
    assert_true(km_i64.labels_[0] != km_i64.labels_[3])
    assert_equal(km_i64.labels_[0], km_i64.labels_[1])
    assert_equal(km_i64.labels_[1], km_i64.labels_[2])
    assert_equal(km_i64.labels_[3], km_i64.labels_[4])
    assert_equal(km_i64.labels_[4], km_i64.labels_[5])
    assert_equal(km_i64.cluster_centroids_[km_i64.labels_[0], 0], p53)
    assert_equal(km_i64.cluster_centroids_[km_i64.labels_[3], 0], p53_plus1)

    # Public encode/decode methods must round-trip exact Int64 values
    var X_enc = km_i64.encode(X_i64)
    var X_dec = km_i64.decode(X_enc)
    for i in range(6):
        for j in range(2):
            assert_equal(X_dec[i, j], X_i64[i, j])

    # Float64 cannot distinguish 2^53 + 1 without precision loss
    var km_f64 = KModes[DType.float64](n_clusters=2, init="cao")
    with assert_raises():
        km_f64.fit(X_i64)

    # Int64.MAX also overflows / loses precision when cast to Float64
    var X_i64_max = Matrix[DType.int64](2, 1, Scalar[DType.int64].MAX)
    X_i64_max[1, 0] = 0
    with assert_raises():
        km_f64.fit(X_i64_max)

    # 2^24 and 2^24 + 1 collapse in Float32, but stay lossless in Int32 and Float64
    var p24 = Int32(16777216)
    var p24_plus1 = Int32(16777217)
    var X_i32 = Matrix[DType.int32](4, 1, 0)
    X_i32[0, 0] = p24
    X_i32[1, 0] = p24
    X_i32[2, 0] = p24_plus1
    X_i32[3, 0] = p24_plus1

    var km_i32 = KModes[DType.int32](n_clusters=2, init="cao")
    km_i32.fit(X_i32)
    assert_almost_equal(km_i32.cost_, 0.0, atol=1e-12)
    assert_true(km_i32.labels_[0] != km_i32.labels_[2])

    km_f64.fit(X_i32)
    assert_almost_equal(km_f64.cost_, 0.0, atol=1e-12)
    assert_almost_equal(
        km_f64.cluster_centroids_[km_f64.labels_[2], 0],
        Float64(p24_plus1),
        atol=0.0,
    )

    var km_f32 = KModes[DType.float32](n_clusters=2, init="cao")
    with assert_raises():
        km_f32.fit(X_i32)

    # Fractional floats rejected by integer KModes, integer-valued floats accepted
    var X_frac = Matrix[DType.float64](4, 1, 0.0)
    X_frac[0, 0] = 1.0
    X_frac[1, 0] = 1.5
    X_frac[2, 0] = 2.0
    X_frac[3, 0] = 2.0
    with assert_raises():
        km_i64.fit(X_frac)

    var X_int_float = Matrix[DType.float64](4, 1, 0.0)
    X_int_float[0, 0] = 10.0
    X_int_float[1, 0] = 10.0
    X_int_float[2, 0] = -20.0
    X_int_float[3, 0] = -20.0
    km_i64.fit(X_int_float)
    assert_equal(km_i64.cluster_centroids_[km_i64.labels_[0], 0], Int64(10))
    assert_equal(km_i64.cluster_centroids_[km_i64.labels_[2], 0], Int64(-20))

    # Signed/unsigned range checks
    var km_u8 = KModes[DType.uint8](n_clusters=2, init="cao")
    var X_neg = Matrix[DType.int32](2, 1, 0)
    X_neg[0, 0] = -1
    X_neg[1, 0] = 2
    with assert_raises():
        km_u8.fit(X_neg)

    var X_over_u8 = Matrix[DType.int32](2, 1, 0)
    X_over_u8[0, 0] = 300
    X_over_u8[1, 0] = 1
    with assert_raises():
        km_u8.fit(X_over_u8)


def test_kmodes_cao_exact_selection_formula() raises:
    # Hand-verified Cao initialization (N=6, D=3, K=3):
    # Rows 0..2: (0,0,0) -> sum_freq = 4+3+3 = 10 -> dens = 10/18
    # Row 3:     (0,1,1) -> sum_freq = 4+2+2 =  8 -> dens =  8/18
    # Row 4:     (1,1,1) -> sum_freq = 1+2+2 =  5 -> dens =  5/18
    # Row 5:     (2,2,2) -> sum_freq = 1+1+1 =  3 -> dens =  3/18
    # Centroid 0 = Row 0 (max dens = 10/18)
    # Centroid 1 = Row 3 (dens*dist = (8/18)*2 = 16/18 > (5/18)*3 = 15/18 > 9/18)
    # Centroid 2 = Row 5 (min_dist(Row 4)=1 -> 5/18; min_dist(Row 5)=3 -> 9/18)
    var X_enc = Matrix[DType.int64](6, 3, 0)
    X_enc[3, 1] = 1
    X_enc[3, 2] = 1
    X_enc[4, 0] = 1
    X_enc[4, 1] = 1
    X_enc[4, 2] = 1
    X_enc[5, 0] = 2
    X_enc[5, 1] = 2
    X_enc[5, 2] = 2

    var n_cats: List[Int] = [3, 3, 3]
    var c_cao = _init_centroids_cao(X_enc, n_cats, 3)

    # Centroid 0 == (0, 0, 0)
    assert_equal(c_cao[0, 0], Int64(0))
    assert_equal(c_cao[0, 1], Int64(0))
    assert_equal(c_cao[0, 2], Int64(0))
    # Centroid 1 == (0, 1, 1)
    assert_equal(c_cao[1, 0], Int64(0))
    assert_equal(c_cao[1, 1], Int64(1))
    assert_equal(c_cao[1, 2], Int64(1))
    # Centroid 2 == (2, 2, 2)
    assert_equal(c_cao[2, 0], Int64(2))
    assert_equal(c_cao[2, 1], Int64(2))
    assert_equal(c_cao[2, 2], Int64(2))


def test_kmodes_all_inits_well_separated_and_case_insensitive() raises:
    # 9 samples forming 3 well-separated categorical clusters across 4 features
    var X = Matrix[DType.int32](9, 4, 0)
    for i in range(3):
        X[i, 0] = 10
        X[i, 1] = 20
        X[i, 2] = 30
        X[i, 3] = 40

        X[i + 3, 0] = 11
        X[i + 3, 1] = 21
        X[i + 3, 2] = 31
        X[i + 3, 3] = 41

        X[i + 6, 0] = 12
        X[i + 6, 1] = 22
        X[i + 6, 2] = 32
        X[i + 6, 3] = 42

    var inits: List[String] = [
        "cao",
        "huang",
        "random",
        "Cao",
        "Huang",
        "Random",
    ]
    for idx in range(len(inits)):
        var km = KModes[DType.int32](
            n_clusters=3, init=inits[idx], n_init=10, random_state=42
        )
        var labels = km.fit_predict(X)
        assert_true(km.is_fitted)
        assert_equal(km.n_features_in_, 4)
        assert_almost_equal(km.cost_, 0.0, atol=1e-12)
        assert_almost_equal(km.score(X), 0.0, atol=1e-12)

        assert_equal(labels[0], labels[1])
        assert_equal(labels[1], labels[2])
        assert_equal(labels[3], labels[4])
        assert_equal(labels[4], labels[5])
        assert_equal(labels[6], labels[7])
        assert_equal(labels[7], labels[8])
        assert_true(labels[0] != labels[3])
        assert_true(labels[0] != labels[6])
        assert_true(labels[3] != labels[6])

        var c_a = labels[0]
        assert_equal(km.cluster_centroids_[c_a, 0], Int32(10))
        assert_equal(km.cluster_centroids_[c_a, 3], Int32(40))


def test_kmodes_noisy_modes_cost_transform_and_unseen() raises:
    # 2 clusters of 5 samples each across 3 features, with 1 single-feature flip
    # per cluster -> unique exact modes (1,2,3) and (4,5,6), exact total cost = 2.0.
    var X = Matrix[DType.float64](10, 3, 0.0)
    for i in range(5):
        X[i, 0] = 1.0
        X[i, 1] = 2.0
        X[i, 2] = 3.0
    X[4, 2] = 9.0  # +1 mismatch in cluster A

    for i in range(5, 10):
        X[i, 0] = 4.0
        X[i, 1] = 5.0
        X[i, 2] = 6.0
    X[9, 0] = 8.0  # +1 mismatch in cluster B

    var km = KModes[DType.float64](n_clusters=2, init="cao")
    km.fit(X)

    assert_almost_equal(km.cost_, 2.0, atol=1e-12)
    assert_almost_equal(km.score(X), -2.0, atol=1e-12)

    var pred_labels = km.predict(X)
    for i in range(10):
        assert_equal(pred_labels[i], km.labels_[i])

    var c0 = km.labels_[0]
    var c1 = km.labels_[5]
    assert_true(c0 != c1)
    assert_almost_equal(km.cluster_centroids_[c0, 0], 1.0, atol=1e-12)
    assert_almost_equal(km.cluster_centroids_[c0, 1], 2.0, atol=1e-12)
    assert_almost_equal(km.cluster_centroids_[c0, 2], 3.0, atol=1e-12)
    assert_almost_equal(km.cluster_centroids_[c1, 0], 4.0, atol=1e-12)
    assert_almost_equal(km.cluster_centroids_[c1, 1], 5.0, atol=1e-12)
    assert_almost_equal(km.cluster_centroids_[c1, 2], 6.0, atol=1e-12)

    var dists = km.transform(X)
    assert_equal(dists.rows, 10)
    assert_equal(dists.cols, 2)
    assert_almost_equal(dists[0, c0], 0.0, atol=1e-12)
    assert_almost_equal(dists[0, c1], 3.0, atol=1e-12)
    assert_almost_equal(dists[4, c0], 1.0, atol=1e-12)
    assert_almost_equal(dists[4, c1], 3.0, atol=1e-12)

    # Unseen category on feature 0 + unseen on feature 1 + match on feature 2 (=3.0)
    # -> distance 2 to c0, distance 3 to c1; and all-unseen -> distance 3 to all clusters.
    var X_unseen = Matrix[DType.float64](2, 3, 99.0)
    X_unseen[0, 2] = 3.0
    var d_unseen = km.transform(X_unseen)
    assert_almost_equal(d_unseen[0, c0], 2.0, atol=1e-12)
    assert_almost_equal(d_unseen[0, c1], 3.0, atol=1e-12)
    assert_almost_equal(d_unseen[1, c0], 3.0, atol=1e-12)
    assert_almost_equal(d_unseen[1, c1], 3.0, atol=1e-12)
    assert_equal(km.predict(X_unseen)[0], c0)
    assert_almost_equal(km.score(X_unseen), -5.0, atol=1e-12)


def test_kmodes_determinism_by_init() raises:
    var X = Matrix[DType.int32](10, 4, 0)
    for i in range(10):
        for j in range(4):
            X[i, j] = Int32((i + j) % 4)

    # Cao is deterministic regardless of random_state
    var cao1 = KModes[DType.int32](n_clusters=3, init="cao", random_state=1)
    var cao2 = KModes[DType.int32](n_clusters=3, init="cao", random_state=999)
    cao1.fit(X)
    cao2.fit(X)
    assert_almost_equal(cao1.cost_, cao2.cost_, atol=1e-12)
    for c in range(3):
        for j in range(4):
            assert_equal(
                cao1.cluster_centroids_[c, j], cao2.cluster_centroids_[c, j]
            )

    # Huang and random are deterministic for identical seeds
    var huang1 = KModes[DType.int32](
        n_clusters=3, init="huang", n_init=3, random_state=77
    )
    var huang2 = KModes[DType.int32](
        n_clusters=3, init="huang", n_init=3, random_state=77
    )
    huang1.fit(X)
    huang2.fit(X)
    assert_almost_equal(huang1.cost_, huang2.cost_, atol=1e-12)
    for c in range(3):
        for j in range(4):
            assert_equal(
                huang1.cluster_centroids_[c, j], huang2.cluster_centroids_[c, j]
            )

    var rnd1 = KModes[DType.int32](
        n_clusters=3, init="random", n_init=3, random_state=77
    )
    var rnd2 = KModes[DType.int32](
        n_clusters=3, init="random", n_init=3, random_state=77
    )
    rnd1.fit(X)
    rnd2.fit(X)
    assert_almost_equal(rnd1.cost_, rnd2.cost_, atol=1e-12)
    for c in range(3):
        for j in range(4):
            assert_equal(
                rnd1.cluster_centroids_[c, j], rnd2.cluster_centroids_[c, j]
            )


def test_kmodes_boundary_and_degenerate_inputs() raises:
    # 1. N=1, D=1, K=1
    var X_one = Matrix[DType.float64](1, 1, 7.0)
    var km1 = KModes[DType.float64](n_clusters=1, init="cao")
    km1.fit(X_one)
    assert_almost_equal(km1.cost_, 0.0, atol=1e-12)
    assert_equal(km1.labels_[0], 0)
    assert_almost_equal(km1.cluster_centroids_[0, 0], 7.0, atol=1e-12)

    # 2. K == N distinct rows -> exact 0 cost under all 3 initializers
    var X_kn = Matrix[DType.int32](4, 3, 0)
    for i in range(4):
        X_kn[i, 0] = Int32(i)
        X_kn[i, 1] = Int32(i * 2)
        X_kn[i, 2] = Int32(i + 10)
    for init_name in ["cao", "huang", "random"]:
        var km_kn = KModes[DType.int32](
            n_clusters=4, init=init_name, n_init=2, random_state=42
        )
        km_kn.fit(X_kn)
        assert_almost_equal(km_kn.cost_, 0.0, atol=1e-12)

    # 3. Fewer unique rows than K (duplicate patterns & all-identical rows)
    var X_ident = Matrix[DType.int32](8, 3, 5)
    for init_name in ["cao", "huang", "random"]:
        var km_id = KModes[DType.int32](
            n_clusters=3, init=init_name, n_init=2, random_state=42
        )
        km_id.fit(X_ident)
        assert_almost_equal(km_id.cost_, 0.0, atol=1e-12)
        for c in range(3):
            for j in range(3):
                assert_equal(km_id.cluster_centroids_[c, j], Int32(5))

    var X_two_uniq = Matrix[DType.int32](6, 3, 0)
    for i in range(3, 6):
        X_two_uniq[i, 0] = 1
        X_two_uniq[i, 1] = 1
        X_two_uniq[i, 2] = 1
    for init_name in ["cao", "huang", "random"]:
        var km_reseed = KModes[DType.int32](
            n_clusters=4, init=init_name, n_init=2, max_iter=20, random_state=7
        )
        km_reseed.fit(X_two_uniq)
        assert_almost_equal(km_reseed.cost_, 0.0, atol=1e-12)

    # 4. max_iter == 1
    var km_one_iter = KModes[DType.int32](
        n_clusters=2, init="random", n_init=1, max_iter=1, random_state=42
    )
    km_one_iter.fit(X_kn)
    assert_equal(km_one_iter.n_iter_, 1)

    # 5. Higher dimensions D=19 (SIMD width=4 + 3-element scalar tail) & Bool input
    var X_high = Matrix[DType.bool](6, 19, False)
    for i in range(3, 6):
        for j in range(19):
            X_high[i, j] = True
    var km_high = KModes[DType.uint8](n_clusters=2, init="cao")
    var high_labels = km_high.fit_predict(X_high)
    assert_almost_equal(km_high.cost_, 0.0, atol=1e-12)
    assert_true(high_labels[0] != high_labels[3])
    var high_dists = km_high.fit_transform(X_high)
    assert_almost_equal(high_dists[0, high_labels[3]], 19.0, atol=1e-12)


def test_kmodes_dataset_copy_refit_and_serialization() raises:
    var X1 = Matrix[DType.float32](6, 3, 0.0)
    for i in range(3):
        X1[i, 0] = 1.5
        X1[i, 1] = 2.5
        X1[i, 2] = 3.5
        X1[i + 3, 0] = -1.5
        X1[i + 3, 1] = -2.5
        X1[i + 3, 2] = -3.5

    var y_dummy: List[Scalar[DType.int32]] = [0, 0, 0, 1, 1, 1]
    var ds = Dataset[DType.float32, DType.int32](X1.copy(), y_dummy^)

    var km1 = KModes[DType.float32](n_clusters=2, init="huang", n_init=3)
    fit_ds(km1, ds)
    var ds_preds = predict_ds(km1, ds)
    assert_equal(len(ds_preds), 6)
    assert_almost_equal(km1.cost_, 0.0, atol=1e-12)

    # Deep copy isolation across refits with different shape & categories
    var km_copy = km1.copy()
    var X2 = Matrix[DType.float32](4, 2, 10.0)
    X2[2, 0] = 20.0
    X2[3, 0] = 20.0
    km1.fit(X2)
    assert_equal(km1.n_features_in_, 2)
    assert_equal(km_copy.n_features_in_, 3)
    assert_equal(len(km_copy.labels_), 6)
    assert_equal(len(km_copy.predict(X1)), 6)

    # Fitted Float32 dumps/loads round-trip
    var blob_f32 = dumps(km_copy)
    var loaded_f32 = loads[KModes[DType.float32]](blob_f32)
    assert_true(loaded_f32.is_fitted)
    assert_equal(loaded_f32.n_features_in_, 3)
    assert_almost_equal(loaded_f32.cost_, km_copy.cost_, atol=1e-12)
    var p_orig = km_copy.predict(X1)
    var p_load = loaded_f32.predict(X1)
    for i in range(6):
        assert_equal(p_orig[i], p_load[i])

    # Fitted Int64 lossless dumps/loads round-trip
    var p53 = Int64(9007199254740993)
    var X_i64 = Matrix[DType.int64](4, 2, 0)
    X_i64[0, 0] = p53
    X_i64[1, 0] = p53
    X_i64[2, 0] = p53 - 1
    X_i64[3, 0] = p53 - 1
    var km_i64 = KModes[DType.int64](n_clusters=2, init="cao")
    km_i64.fit(X_i64)
    var loaded_i64 = loads[KModes[DType.int64]](dumps(km_i64))
    assert_equal(
        loaded_i64.cluster_centroids_[loaded_i64.labels_[0], 0],
        p53,
    )
    assert_equal(
        loaded_i64.cluster_centroids_[loaded_i64.labels_[2], 0],
        p53 - 1,
    )

    # Unfitted dumps/loads round-trip
    var unfitted = KModes[DType.float64](n_clusters=3, init="random", n_init=5)
    var loaded_unfitted = loads[KModes[DType.float64]](dumps(unfitted))
    assert_false(loaded_unfitted.is_fitted)
    assert_equal(loaded_unfitted.n_clusters, 3)
    assert_equal(loaded_unfitted.init, "random")
    assert_equal(loaded_unfitted.n_init, 5)

    # Truncated buffer rejection
    var truncated = List[UInt8](capacity=len(blob_f32) // 2)
    for i in range(len(blob_f32) // 2):
        truncated.append(blob_f32[i])
    with assert_raises():
        _ = loads[KModes[DType.float32]](truncated)

    # Corrupt header / wrong model type rejection
    var wrong_writer = BufferWriter()
    write_header(wrong_writer, "KMeans")
    with assert_raises():
        _ = loads[KModes[DType.float32]](wrong_writer.get_bytes())

    # Corrupted centroid mismatch in valid-header buffer rejected
    var corrupt_blob = dumps(km_i64)
    # Flip last byte of serialized categories / payload -> must fail validation or EOF
    var last_idx = len(corrupt_blob) - 1
    corrupt_blob[last_idx] = corrupt_blob[last_idx] ^ UInt8(0x01)
    with assert_raises():
        _ = loads[KModes[DType.int64]](corrupt_blob)


def test_kmodes_errors_and_strong_exception_safety() raises:
    # Invalid constructor hyperparameters
    with assert_raises():
        _ = KModes[DType.float64](n_clusters=0)
    with assert_raises():
        _ = KModes[DType.float64](init="k-means++")
    with assert_raises():
        _ = KModes[DType.float64](n_init=0)
    with assert_raises():
        _ = KModes[DType.float64](max_iter=0)

    var X = Matrix[DType.float64](4, 2, 0.0)
    X[2, 0] = 1.0
    X[3, 0] = 1.0

    # Unfitted calls raise NotFittedError
    var km = KModes[DType.float64](n_clusters=2, init="cao")
    with assert_raises():
        _ = km.predict(X)
    with assert_raises():
        _ = km.transform(X)
    with assert_raises():
        _ = km.score(X)
    with assert_raises():
        _ = km.encode(X)
    var enc_dummy = Matrix[DType.int64](1, 2, 0)
    with assert_raises():
        _ = km.decode(enc_dummy)

    # n_clusters > n_samples, empty matrix, NaN, +Inf, -Inf
    var km_too_many = KModes[DType.float64](n_clusters=10)
    with assert_raises():
        km_too_many.fit(X)
    var X_empty = Matrix[DType.float64](0, 2, 0.0)
    with assert_raises():
        km.fit(X_empty)
    var X_nan = X.copy()
    X_nan[1, 1] = nan[DType.float64]()
    with assert_raises():
        km.fit(X_nan)
    var X_pinf = X.copy()
    X_pinf[0, 0] = inf[DType.float64]()
    with assert_raises():
        km.fit(X_pinf)
    var X_ninf = X.copy()
    X_ninf[0, 0] = -inf[DType.float64]()
    with assert_raises():
        km.fit(X_ninf)

    # Fit validly, then verify predict/transform/score/encode rejections and
    # strong exception safety on failing second fit (both bad data & mutated params)
    km.fit(X)
    var c0 = km.labels_[0]
    var c1 = km.labels_[2]
    assert_true(c0 != c1)

    var X_wrong_cols = Matrix[DType.float64](2, 3, 0.0)
    with assert_raises():
        _ = km.predict(X_wrong_cols)
    with assert_raises():
        _ = km.transform(X_wrong_cols)
    with assert_raises():
        _ = km.score(X_wrong_cols)
    with assert_raises():
        _ = km.encode(X_wrong_cols)

    # Failing second fit with NaN must leave fitted state completely intact
    with assert_raises():
        km.fit(X_nan)
    assert_true(km.is_fitted)
    assert_equal(km.n_features_in_, 2)
    assert_almost_equal(km.cost_, 0.0, atol=1e-12)
    var intact_preds = km.predict(X)
    assert_equal(intact_preds[0], c0)
    assert_equal(intact_preds[2], c1)

    # Mutated invalid hyperparameter on second fit must fail without corrupting state
    km.init = "invalid_algo"
    with assert_raises():
        km.fit(X)
    km.init = "cao"
    assert_true(km.is_fitted)
    assert_equal(km.predict(X)[2], c1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
