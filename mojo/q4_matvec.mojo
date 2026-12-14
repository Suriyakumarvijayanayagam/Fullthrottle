# FullThrottle Mojo experiment: 4-bit dequantize + matrix-vector product.
#
# Token generation on a Mac is memory-bandwidth bound: for every token, every weight
# is read once and used in one multiply-add with the activation vector x. This kernel
# is that hot path, in MLX's 4-bit affine format:
#   - 8 weights packed per UInt32, lowest nibble first
#   - one scale s and bias b per group of 64 weights:  w = s * q + b,  q in [0, 15]
#
# Trick: sum_c (s*q_c + b) * x_c = s * sum_c q_c*x_c + b * sum_c x_c.
# sum_c x_c per group is computed ONCE per call and shared by every row, so the inner
# loop is only "unpack nibbles, multiply by x, add".

from std.memory import alloc
from std.time import perf_counter_ns
from std.sys import simd_width_of

comptime GROUP = 64
comptime PACK = 8  # 4-bit values per UInt32


def lcg(mut state: UInt64) -> UInt64:
    state = state * 6364136223846793005 + 1442695040888963407
    return state >> 33


def matvec_naive(packed: Pointer[UInt32, ...], scales: Pointer[Float32, ...],
                 biases: Pointer[Float32, ...], x: Pointer[Float32, ...],
                 y: MutPointer[Float64, ...], rows: Int, cols: Int):
    """Reference: dequantize every weight, accumulate in Float64."""
    var words = cols // PACK
    var groups = cols // GROUP
    for r in range(rows):
        var acc: Float64 = 0
        for c in range(cols):
            var word = packed.unsafe_offset(r * words + c // PACK)[]
            var q = (word >> UInt32(4 * (c % PACK))) & 0xF
            var g = r * groups + c // GROUP
            var w = Float64(scales.unsafe_offset(g)[]) * Float64(q) + Float64(biases.unsafe_offset(g)[])
            acc += w * Float64(x.unsafe_offset(c)[])
        y.unsafe_offset(r)[] = acc


def matvec_fast(packed: Pointer[UInt32, ...], scales: Pointer[Float32, ...],
                biases: Pointer[Float32, ...], x: Pointer[Float32, ...],
                xsum: Pointer[Float32, ...], y: MutPointer[Float32, ...],
                rows: Int, cols: Int):
    """SIMD: one UInt32 -> 8 nibbles -> 8 floats, fused with x; bias via group sums of x."""
    var words = cols // PACK
    var groups = cols // GROUP
    var shifts = SIMD[DType.uint32, 8](0, 4, 8, 12, 16, 20, 24, 28)
    for r in range(rows):
        var row = packed.unsafe_offset(r * words)
        var acc: Float32 = 0
        for g in range(groups):
            var dot = SIMD[DType.float32, 8](0)
            var base = g * (GROUP // PACK)
            comptime for k in range(GROUP // PACK):  # 8 words per group, unrolled
                var word = SIMD[DType.uint32, 8](row.unsafe_offset(base + k)[])
                var q = ((word >> shifts) & 0xF).cast[DType.float32]()
                dot += q * x.unsafe_load[width=8]((base + k) * PACK)
            var gi = r * groups + g
            acc += scales.unsafe_offset(gi)[] * dot.reduce_add() + biases.unsafe_offset(gi)[] * xsum.unsafe_offset(g)[]
        y.unsafe_offset(r)[] = acc


def permute_x(x: Pointer[Float32, ...], xp: MutPointer[Float32, ...], cols: Int):
    """Permute: xp[g*64 + j*8 + k] = x[g*64 + k*8 + j]: nibble j of word k lines up with lane k."""
    for g in range(cols // GROUP):
        for k in range(8):
            for j in range(8):
                xp.unsafe_offset(g * GROUP + j * 8 + k)[] = x.unsafe_offset(g * GROUP + k * 8 + j)[]


def matvec_fast2(packed: Pointer[UInt32, ...], scales: Pointer[Float32, ...],
                 biases: Pointer[Float32, ...], xp: Pointer[Float32, ...],
                 xsum: Pointer[Float32, ...], y: MutPointer[Float32, ...],
                 rows: Int, cols: Int):
    """One vector load of 8 words per group; nibble j of all 8 words at once."""
    var words = cols // PACK
    var groups = cols // GROUP
    for r in range(rows):
        var row = packed.unsafe_offset(r * words)
        var acc: Float32 = 0
        for g in range(groups):
            var w = row.unsafe_load[width=8](g * 8)
            var dot = SIMD[DType.float32, 8](0)
            comptime for j in range(8):
                var q = ((w >> UInt32(4 * j)) & 0xF).cast[DType.float32]()
                dot += q * xp.unsafe_load[width=8](g * GROUP + j * 8)
            var gi = r * groups + g
            acc += scales.unsafe_offset(gi)[] * dot.reduce_add() + biases.unsafe_offset(gi)[] * xsum.unsafe_offset(g)[]
        y.unsafe_offset(r)[] = acc


def group_sums(x: Pointer[Float32, ...], xsum: MutPointer[Float32, ...], cols: Int):
    for g in range(cols // GROUP):
        var s = SIMD[DType.float32, 8](0)
        for k in range(GROUP // 8):
            s += x.unsafe_load[width=8](g * GROUP + k * 8)
        xsum.unsafe_offset(g)[] = s.reduce_add()


def main() raises:
    # One feed-forward projection of a ~4B model (Qwen3-4B: hidden 2560, intermediate 9728)
    var rows = 9728
    var cols = 2560
    var words = rows * cols // PACK
    var ngroups = rows * cols // GROUP

    var packed_a = alloc[UInt32]({count = words}).into_managed()
    var scales_a = alloc[Float32]({count = ngroups}).into_managed()
    var biases_a = alloc[Float32]({count = ngroups}).into_managed()
    var x_a = alloc[Float32]({count = cols}).into_managed()
    var xsum_a = alloc[Float32]({count = cols // GROUP}).into_managed()
    var y_a = alloc[Float32]({count = rows}).into_managed()
    var yref_a = alloc[Float64]({count = rows}).into_managed()
    var xp_a = alloc[Float32]({count = cols}).into_managed()
    var y2_a = alloc[Float32]({count = rows}).into_managed()
    var packed = packed_a.unsafe_ptr()
    var scales = scales_a.unsafe_ptr()
    var biases = biases_a.unsafe_ptr()
    var x = x_a.unsafe_ptr()
    var xsum = xsum_a.unsafe_ptr()
    var y = y_a.unsafe_ptr()
    var yref = yref_a.unsafe_ptr()
    var xp = xp_a.unsafe_ptr()
    var y2 = y2_a.unsafe_ptr()

    var st: UInt64 = 42
    for i in range(words):
        packed.unsafe_offset(i)[] = UInt32(lcg(st) & 0xFFFFFFFF)
    for i in range(ngroups):
        scales.unsafe_offset(i)[] = Float32(Int(lcg(st) % 1000) + 1) * 1e-5
        biases.unsafe_offset(i)[] = Float32(Int(lcg(st) % 1000) - 500) * 1e-5
    for i in range(cols):
        x.unsafe_offset(i)[] = Float32(Int(lcg(st) % 2000) - 1000) * 1e-3

    # correctness
    matvec_naive(packed, scales, biases, x, yref, rows, cols)
    group_sums(x, xsum, cols)
    matvec_fast(packed, scales, biases, x, xsum, y, rows, cols)
    permute_x(x, xp, cols)
    matvec_fast2(packed, scales, biases, xp, xsum, y2, rows, cols)
    var max_err: Float64 = 0
    var max_ref: Float64 = 0
    for r in range(rows):
        var e = max(abs(Float64(y.unsafe_offset(r)[]) - yref.unsafe_offset(r)[]),
                    abs(Float64(y2.unsafe_offset(r)[]) - yref.unsafe_offset(r)[]))
        if e > max_err:
            max_err = e
        if abs(yref.unsafe_offset(r)[]) > max_ref:
            max_ref = abs(yref.unsafe_offset(r)[])
    print("max abs error:", max_err, " (largest output:", max_ref, ")")
    if max_err > 1e-3 * max_ref:
        raise Error("fast kernel disagrees with reference")

    # timing
    var bytes = Float64(words * 4 + ngroups * 8 + cols * 4 + rows * 4)
    var reps = 30
    var t0 = perf_counter_ns()
    for _ in range(3):
        matvec_naive(packed, scales, biases, x, yref, rows, cols)
    var naive_s = Float64(perf_counter_ns() - t0) / 1e9 / 3
    t0 = perf_counter_ns()
    for _ in range(reps):
        group_sums(x, xsum, cols)
        matvec_fast(packed, scales, biases, x, xsum, y, rows, cols)
    var fast_s = Float64(perf_counter_ns() - t0) / 1e9 / Float64(reps)

    t0 = perf_counter_ns()
    for _ in range(reps):
        group_sums(x, xsum, cols)
        permute_x(x, xp, cols)
        matvec_fast2(packed, scales, biases, xp, xsum, y2, rows, cols)
    var fast2_s = Float64(perf_counter_ns() - t0) / 1e9 / Float64(reps)

    print("matrix:", rows, "x", cols, " weights:", bytes / 1e6, "MB per pass")
    print("naive : ", naive_s * 1e3, "ms ", bytes / naive_s / 1e9, "GB/s")
    print("fast  : ", fast_s * 1e3, "ms ", bytes / fast_s / 1e9, "GB/s ", naive_s / fast_s, "x faster")
    print("fast2 : ", fast2_s * 1e3, "ms ", bytes / fast2_s / 1e9, "GB/s ", naive_s / fast2_s, "x faster")
    # a ~4B model at 4 bits is ~2.3 GB of weights read per token
    print("=> single-core bound for a 2.3 GB model:", bytes / fast2_s / 2.3e9, "tokens/s")
