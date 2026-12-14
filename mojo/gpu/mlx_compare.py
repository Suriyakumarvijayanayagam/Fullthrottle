"""Same matrix-vector product with MLX's own 4-bit kernel, for comparison with
gpu_q4_matvec.mojo. Also measures the GPU's practical read bandwidth (the ceiling).

Run with the Python that has mlx installed:  python mlx_compare.py
"""
import time

import mlx.core as mx

ROWS, COLS, REPS = 9728, 2560, 200


def timed(make, reps=REPS):
    mx.eval(make())  # warm up / compile
    t0 = time.perf_counter()
    outs = [make() for _ in range(reps)]  # queued, then run back to back
    mx.eval(outs)
    return (time.perf_counter() - t0) / reps


w = mx.random.normal((ROWS, COLS)).astype(mx.float16)
wq, scales, biases = mx.quantize(w, group_size=64, bits=4)
x = mx.random.normal((1, COLS)).astype(mx.float16)
mx.eval(wq, scales, biases, x)

s = timed(lambda: mx.quantized_matmul(x, wq, scales, biases, transpose=True,
                                      group_size=64, bits=4))
nbytes = wq.nbytes + scales.nbytes + biases.nbytes + x.nbytes + ROWS * 2
print(f"mlx quantized_matmul: {s * 1e3:.3f} ms  {nbytes / s / 1e9:.2f} GB/s  "
      f"({nbytes / 1e6:.2f} MB per pass; fp16 scales and biases)")

big = mx.ones((64 * 1024 * 1024 // 4,), dtype=mx.float32)  # 64 MB
mx.eval(big)
s2 = timed(lambda: big.sum(), reps=50)
print(f"read-bandwidth ceiling (sum of 64 MB): {big.nbytes / s2 / 1e9:.2f} GB/s")
