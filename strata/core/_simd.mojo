from std.sys.info import simd_width_of


@always_inline
def _simd_width_of[dtype: DType]() -> Int:
    """Return a safe compile-time SIMD width for `dtype`.

    Caps `DType.bfloat16` at width 1 because LLVM widens multi-lane bf16
    vectors (`v4bf16`/`v8bf16`/`v16bf16`) into `X86ISD::VBROADCAST` over
    `X86ISD::CVTNEPS2BF16`, hitting an upstream SelectionDAG crash on x86-64
    CPUs with AVX-NE-CONVERT (e.g., Intel Arrow Lake / Lunar Lake). All other
    dtypes return the full native `simd_width_of[dtype]()`.
    """
    comptime if dtype == DType.bfloat16:
        return 1
    return simd_width_of[dtype]()
