from std.math import nan, inf
from std.testing import (
    TestSuite,
    assert_raises,
)

from strata.ensemble import IsolationForest

comptime F64 = DType.float64
comptime IF = IsolationForest[F64]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_errors_invalid_constructor_params() raises:
    var bad_counts: List[Int] = [0, -1]
    for k in range(2):
        with assert_raises(contains="InvalidParameterError"):
            _ = IF(n_estimators=bad_counts[k])
    with assert_raises(contains="InvalidParameterError"):
        _ = IF(max_samples=-1)

    var bad_ratio: List[Float64] = [-0.1, 1.5, nan[F64](), inf[F64]()]
    for k in range(len(bad_ratio)):
        with assert_raises(contains="InvalidParameterError"):
            _ = IF(max_samples_ratio=bad_ratio[k])

    # Both max_samples forms at once are ambiguous.
    with assert_raises(contains="InvalidParameterError"):
        _ = IF(max_samples=10, max_samples_ratio=0.5)

    var bad_cont: List[Float64] = [
        -0.1,
        0.5000001,
        1.0,
        nan[F64](),
        inf[F64](),
    ]
    for k in range(len(bad_cont)):
        with assert_raises(contains="InvalidParameterError"):
            _ = IF(contamination=bad_cont[k])

    var bad_feat: List[Float64] = [0.0, -0.5, 1.5, nan[F64](), inf[F64]()]
    for k in range(len(bad_feat)):
        with assert_raises(contains="InvalidParameterError"):
            _ = IF(max_features=bad_feat[k])

    # Boundary values are accepted.
    _ = IF(contamination=0.5, max_features=1.0, max_samples_ratio=1.0)
    _ = IF(contamination=1e-9, max_features=1e-9, max_samples=1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
