from std.math import isnan, isinf
from ..exceptions.errors import InvalidParameterError


def validate_bagging_params(
    n_estimators: Int,
    max_samples: Float64,
    max_features: Float64,
    bootstrap: Bool,
    oob_score: Bool,
) raises:
    """Validates the hyperparameters shared by the bagging estimators."""
    if n_estimators < 1:
        raise InvalidParameterError.error(
            "n_estimators",
            "n_estimators must be >= 1, got " + String(n_estimators),
        )
    if (
        isnan(max_samples)
        or isinf(max_samples)
        or max_samples <= 0.0
        or max_samples > 1.0
    ):
        raise InvalidParameterError.error(
            "max_samples",
            "max_samples must be a finite value in (0.0, 1.0], got "
            + String(max_samples),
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
    if oob_score and not bootstrap:
        raise InvalidParameterError.error(
            "oob_score", "oob_score=True requires bootstrap=True"
        )


def resolve_draw_counts(
    n_samples: Int, n_features: Int, max_samples: Float64, max_features: Float64
) raises -> Tuple[Int, Int]:
    """Returns (rows drawn per member, columns drawn per member).

    Rows use truncation `Int(max_samples * N)` and must be at least 1; columns
    are clamped to at least 1.
    """
    var n_draw = Int(max_samples * Float64(n_samples))
    if n_draw < 1:
        raise InvalidParameterError.error(
            "max_samples",
            "max_samples="
            + String(max_samples)
            + " draws "
            + String(n_draw)
            + " samples from "
            + String(n_samples)
            + "; at least 1 sample is required",
        )
    if n_draw > n_samples:
        n_draw = n_samples
    var n_feat = Int(max_features * Float64(n_features))
    if n_feat < 1:
        n_feat = 1
    if n_feat > n_features:
        n_feat = n_features
    return (n_draw, n_feat)
