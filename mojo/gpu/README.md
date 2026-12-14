# FullThrottle × Mojo on the Apple GPU

Can a hand-written Mojo kernel match Apple's own MLX on the step that dominates token
generation: the 4-bit matrix-vector product?

| File | What it does |
|---|---|
| `vector_addition.mojo` | Modular's official GPU example (unchanged). Step 1: proves Mojo GPU code runs on this Mac at all. |
| `gpu_q4_matvec.mojo` | Our 4-bit kernel on the GPU. Checks every output against a Float64 CPU reference, then times 200 passes. |
| `mlx_compare.py` | The same shape with MLX's `quantized_matmul`, plus the GPU's practical read-bandwidth ceiling. |

## Kernel design

- MLX 4-bit format: 8 nibbles per `UInt32`, a scale and bias per group of 64 (`w = s·q + b`).
- One Apple SIMD group (32 threads) per row, 8 rows per threadgroup (256 threads).
- Adjacent threads read adjacent words, so global reads coalesce.
- A SIMD-group sum (`simd_shuffle_xor` in the generated Metal code) finishes each row.

What we verified before it reached a Mac: it compiles for `apple-m1` through to Metal IR
(only Apple's `xcrun metallib` packaging step needs a Mac). The IR shows the SIMD-group
reduction, an 8-wide unpack (`air.convert.f.v8f32.u.v8i32`) and 8-wide loads of `x`.
It has not run on a GPU yet.

## Run on the Mac

```bash
xcrun -f metallib                   # must print a path; Mojo needs Apple's Metal toolchain
python3.12 -m venv ~/modenv && ~/modenv/bin/pip install modular   # mojo + max (GPU API)
~/modenv/bin/mojo run vector_addition.mojo      # step 1: GPU works?
~/modenv/bin/mojo run gpu_q4_matvec.mojo        # step 2: correct? how fast?
~/projects/fullthrottle/.venv/bin/python -m pip install mlx   # if mlx is missing
~/projects/fullthrottle/.venv/bin/python mlx_compare.py       # step 3: MLX on the same shape
```

## How to read the result

Compare **GB/s**, not milliseconds: our kernel stores scales and biases as Float32
(8 bytes per group) while MLX uses Float16 (4 bytes), so it reads about 11% more data.
The ceiling line from `mlx_compare.py` shows how close each kernel gets to the hardware.
