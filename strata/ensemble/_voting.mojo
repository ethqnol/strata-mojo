from std.math import isinf, isnan
from ..core import Matrix
from ..exceptions import (
    DataConversionError,
    DimensionMismatchError,
    InvalidParameterError,
)
from ..io import BufferReader, Serializable
from ..utils import check_array, check_is_fitted


def normalized_weights(
    weights: List[Float64], count: Int
) raises -> List[Float64]:
    if count == 0 or len(weights) != count:
        raise InvalidParameterError.error(
            "weights", "provide one weight per member of a nonempty tuple"
        )
    var largest: Float64 = 0
    for w in weights:
        if isnan(w) or isinf(w) or w < 0:
            raise InvalidParameterError.error(
                "weights", "weights must be finite and nonnegative"
            )
        largest = max(largest, w)
    if largest == 0:
        raise InvalidParameterError.error(
            "weights", "at least one weight must be positive"
        )
    var result = weights.copy()
    var total: Float64 = 0
    for i in range(count):
        result[i] /= largest
        total += result[i]
    for i in range(count):
        result[i] /= total
    return result^


def check_predict[
    dtype: DType
](name: String, fitted: Bool, features: Int, X: Matrix[dtype]) raises:
    check_is_fitted(name, fitted)
    check_array(X)
    if X.cols != features:
        raise DimensionMismatchError.error(
            String(features), String(X.cols), name
        )


def encode_targets[
    dtype: DType
](y: List[Scalar[dtype]]) raises -> Tuple[List[Int], List[Int64]]:
    # Validate before converting: float-to-int overflow can be undefined.
    var labels = List[Int](capacity=len(y))
    for value in y:
        comptime if dtype.is_floating_point():
            var x = Float64(value)
            if (
                isnan(x)
                or isinf(x)
                or x < -9223372036854775808.0
                or x >= 9223372036854775808.0
            ):
                raise InvalidParameterError.error(
                    "y", "label outside Int range"
                )
            if Float64(Int(x)) != x:
                raise InvalidParameterError.error(
                    "y", "labels must be integral"
                )
        elif dtype == DType.uint64:
            if UInt64(value) > 0x7FFFFFFFFFFFFFFF:
                raise InvalidParameterError.error(
                    "y", "label outside Int range"
                )
        labels.append(Int(value))
    sort(labels)
    var classes = List[Int]()
    var ranks = Dict[Int, Int]()
    for label in labels:
        if label not in ranks:
            ranks[label] = len(classes)
            classes.append(label)
    var encoded = List[Int64](capacity=len(y))
    for value in y:
        encoded.append(Int64(ranks[Int(value)]))
    return (classes^, encoded^)


struct MemberReader[*Members: Copyable & Deinitable]:
    comptime Slot[
        T: Copyable & Deinitable
    ]: Defaultable & Deinitable = Optional[T]

    @staticmethod
    def read(mut reader: BufferReader) raises -> Tuple[*Self.Members]:
        comptime Slots = Self.Members.Map[Self.Slot[_]]()
        var slots = Tuple[*Slots]()
        comptime for i in range(len(Self.Members)):
            comptime T = Self.Members[i]
            comptime assert conforms_to(T, Serializable)
            rebind[Optional[T]](slots[i]) = Optional[T](T.deserialize(reader))

        def take[i: Int]() {imm slots} -> Self.Members[i]:
            return rebind[Optional[Self.Members[i]]](slots[i]).value().copy()

        return Tuple[*Self.Members](init_with=take)


def read_count(mut reader: BufferReader) raises -> Int:
    var count = reader.read_int()
    if count < 0 or count > (len(reader.buffer) - reader.cursor) // 8:
        raise DataConversionError.error("invalid voting array length")
    return count
