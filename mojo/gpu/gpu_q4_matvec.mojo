# FullThrottle Mojo experiment, part 2: the 4-bit matrix-vector kernel on the Apple GPU.
#
# Same format and math as q4_matvec.mojo (MLX 4-bit affine: 8 nibbles per UInt32, scale
# and bias per group of 64). One SIMD group (32 threads) per row, 8 rows per threadgroup:
# adjacent threads read adjacent words, so reads coalesce; a SIMD-group sum finishes
# each row. Every output is checked against a Float64 CPU reference before timing.

from std.math import ceildiv
from std.sys import has_accelerator
from std.time import perf_counter_ns
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp

comptime GROUP = 64
comptime PACK = 8
comptime SIMD_W = 32           # threads per Apple SIMD group
comptime ROWS_PER_BLOCK = 8
comptime TPB = ROWS_PER_BLOCK * SIMD_W


def q4_matvec_gpu(
    y: Pointer[Float32, MutAnyOrigin],
    packed: Pointer[UInt32, ImmutAnyOrigin],
    scales: Pointer[Float32, ImmutAnyOrigin],
    biases: Pointer[Float32, ImmutAnyOrigin],
    x: Pointer[Float32, ImmutAnyOrigin],
    rows_in: Int32,
    cols_in: Int32,
):
    # Metal kernel arguments must be fixed-width (no Int/UInt)
    var rows = Int(rows_in)
    var cols = Int(cols_in)
    var lane = Int(thread_idx.x) % SIMD_W
    var row = Int(block_idx.x) * ROWS_PER_BLOCK + Int(thread_idx.x) // SIMD_W
    if row >= rows:
        return  # whole SIMD group leaves together: row is the same for all 32 lanes
    var words = cols // PACK
    var groups = cols // GROUP
    var shifts = SIMD[DType.uint32, 8](0, 4, 8, 12, 16, 20, 24, 28)
    var acc: Float32 = 0
    for w in range(lane, words, SIMD_W):
        var word = SIMD[DType.uint32, 8](packed.unsafe_offset(row * words + w)[])
        var q = ((word >> shifts) & 0xF).cast[DType.float32]()
        var xv = x.unsafe_load[width=8](w * PACK)
        var gi = row * groups + w // PACK
        acc += scales.unsafe_offset(gi)[] * (q * xv).reduce_add() + biases.unsafe_offset(gi)[] * xv.reduce_add()
    acc = warp.sum(acc)
    if lane == 0:
        y.unsafe_offset(row)[] = acc


def lcg(mut state: UInt64) -> UInt64:
    state = state * 6364136223846793005 + 1442695040888963407
    return state >> 33


def main() raises:
    comptime if not has_accelerator():
        print("No compatible GPU found")
    else:
        var rows = 9728
        var cols = 2560
        var words = rows * cols // PACK
        var ngroups = rows * cols // GROUP
        var ctx = DeviceContext()

        var h_packed = ctx.enqueue_create_host_buffer[DType.uint32](words)
        var h_scales = ctx.enqueue_create_host_buffer[DType.float32](ngroups)
        var h_biases = ctx.enqueue_create_host_buffer[DType.float32](ngroups)
        var h_x = ctx.enqueue_create_host_buffer[DType.float32](cols)
        var h_y = ctx.enqueue_create_host_buffer[DType.float32](rows)
        ctx.synchronize()

        # same data as q4_matvec.mojo (seed 42)
        var st: UInt64 = 42
        for i in range(words):
            h_packed[i] = UInt32(lcg(st) & 0xFFFFFFFF)
        for i in range(ngroups):
            h_scales[i] = Float32(Int(lcg(st) % 1000) + 1) * 1e-5
            h_biases[i] = Float32(Int(lcg(st) % 1000) - 500) * 1e-5
        for i in range(cols):
            h_x[i] = Float32(Int(lcg(st) % 2000) - 1000) * 1e-3

        var d_packed = ctx.enqueue_create_buffer[DType.uint32](words)
        var d_scales = ctx.enqueue_create_buffer[DType.float32](ngroups)
        var d_biases = ctx.enqueue_create_buffer[DType.float32](ngroups)
        var d_x = ctx.enqueue_create_buffer[DType.float32](cols)
        var d_y = ctx.enqueue_create_buffer[DType.float32](rows)
        ctx.enqueue_copy(dst_buf=d_packed, src_buf=h_packed)
        ctx.enqueue_copy(dst_buf=d_scales, src_buf=h_scales)
        ctx.enqueue_copy(dst_buf=d_biases, src_buf=h_biases)
        ctx.enqueue_copy(dst_buf=d_x, src_buf=h_x)

        var blocks = ceildiv(rows, ROWS_PER_BLOCK)
        ctx.enqueue_function[q4_matvec_gpu](
            d_y, d_packed, d_scales, d_biases, d_x, Int32(rows), Int32(cols),
            grid_dim=blocks, block_dim=TPB)
        ctx.enqueue_copy(dst_buf=h_y, src_buf=d_y)
        ctx.synchronize()

        # correctness: Float64 reference on the CPU, every row
        var max_err: Float64 = 0
        var max_ref: Float64 = 0
        for r in range(rows):
            var ref_acc: Float64 = 0
            for c in range(cols):
                var word = h_packed[r * (cols // PACK) + c // PACK]
                var q = (word >> UInt32(4 * (c % PACK))) & 0xF
                var g = r * (cols // GROUP) + c // GROUP
                ref_acc += (Float64(h_scales[g]) * Float64(q) + Float64(h_biases[g])) * Float64(h_x[c])
            max_err = max(max_err, abs(Float64(h_y[r]) - ref_acc))
            max_ref = max(max_ref, abs(ref_acc))
        print("max abs error:", max_err, " (largest output:", max_ref, ")")
        if max_err > 1e-3 * max_ref:
            raise Error("GPU kernel disagrees with reference")

        # timing: 200 back-to-back passes
        var reps = 200
        var t0 = perf_counter_ns()
        for _ in range(reps):
            ctx.enqueue_function[q4_matvec_gpu](
                d_y, d_packed, d_scales, d_biases, d_x, Int32(rows), Int32(cols),
                grid_dim=blocks, block_dim=TPB)
        ctx.synchronize()
        var s = Float64(perf_counter_ns() - t0) / 1e9 / Float64(reps)
        var bytes = Float64(words * 4 + ngroups * 8 + cols * 4 + rows * 4)
        print("matrix:", rows, "x", cols, " bytes per pass:", bytes / 1e6, "MB")
        print("gpu   : ", s * 1e3, "ms ", bytes / s / 1e9, "GB/s")
        print("=> bound for a 2.3 GB model:", bytes / s / 2.3e9, "tokens/s")
