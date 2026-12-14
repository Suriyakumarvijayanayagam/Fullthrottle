# FullThrottle × Mojo: 4-bit matrix-vector kernel

Token generation on a Mac is limited by memory bandwidth: for every token, every weight is
read once and used in one multiply-add. `q4_matvec.mojo` is that hot path, in MLX's 4-bit
format (8 weights per `UInt32`, a scale and bias per group of 64, `w = s·q + b`).

## Results (Mojo 1.2.0, one CPU core, 9,728 × 2,560 matrix ≈ one FFN projection of a 4B model)

| Kernel | MacBook Air M1 | Cloud x86 core | What changed |
|---|---|---|---|
| Naive (dequantize every weight) | 32.2 ms · 0.49 GB/s | ~40 ms · 0.4 GB/s | — |
| `fast` | 2.61 ms · 5.99 GB/s (12.4×) | ~3.5 ms · 4.5 GB/s (~12×) | SIMD unpack, bias via group sums of x |
| `fast2` | **2.17 ms · 7.21 GB/s (14.9×)** | ~2.4 ms · 6.4 GB/s (~16.5×) | x pre-permuted so 8 words unpack as one vector |

Both fast kernels match a Float64 reference on both machines (max error 1.1e-6 on outputs of
size ~4.4). On the M1, `fast2` alone would bound a 2.3 GB model at about 3.1 tokens/s.

**Key trick:** `Σ(s·q + b)·x = s·Σq·x + b·Σx`. `Σx` per group is computed once per token
and shared by every row, so the inner loop never applies the bias.

## Where this stands, honestly

- This is a **single-core CPU** kernel: about 3.1 tokens/s for a whole 2.3 GB model on the
  M1. MLX on the M1 GPU does about 16–19 tokens/s. It does not beat MLX yet.
- `parallelize` is no longer in standalone Mojo's `std` (Mojo 1.2 moved it to the MAX
  package), so multi-core needs `pip install modular` on top.
- Apple-GPU support in Mojo is new (M1 support arrived in 2026). A Metal-backed Mojo GPU
  version of this kernel is the real experiment.

## Run it on the Mac

```bash
python3.12 -m venv ~/mojoenv && ~/mojoenv/bin/pip install mojo
~/mojoenv/bin/mojo run q4_matvec.mojo
```

## Next steps

1. Multi-core version (MAX `parallelize` over row blocks) to reach memory bandwidth on CPU.
2. Apple-GPU version (Mojo GPU kernels on Metal), compared against MLX's `quantized_matmul`
   on the same matrix.
3. If it wins: a full decode step (all projections of one layer) and an MLX comparison
   in tokens/s.
