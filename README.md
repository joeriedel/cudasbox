# cudasbox

A sandbox for writing and validating custom CUDA kernels against
library-based ground truth implementations (cuBLAS, Thrust, ...).

Every kernel runs two implementations of the same computation, checks that
the custom implementation's output matches the ground truth within
tolerance, and reports timing for both.

## Build

Builds happen inside the CUDA container defined in
`~/projects/podman/cuda`, which mounts `~/projects` at `/workspace`:

```sh
~/projects/podman/cuda/runpod.sh
# inside the container:
cd cudasbox
make
```

`ARCH` defaults to `native` (nvcc auto-detects the GPU present at build
time). Override with e.g. `make ARCH=sm_90` for cross-compiling.

## Run

```sh
./cudasbox -l                  # list available kernels
./cudasbox -k vecadd           # run ground truth + custom, verify, print timing
./cudasbox -k matmul -t0       # ground-truth only, silent except final runtime
./cudasbox -k matmul -t1       # custom only, silent except final runtime
```

`-t0`/`-t1` run a single implementation with no extra output, for use under
a profiler:

```sh
ncu ./cudasbox -k matmul -t1
ncu --set full ./cudasbox -k vecadd -t0
```

## Adding a kernel

Drop a new `.cu` file in `src/kernels/`, implement the `Kernel` interface
from `include/kernel.hpp` (`setup`, `run_ground_truth`, `run_custom`,
`verify`, `teardown`), and register it at file scope:

```cpp
REGISTER_KERNEL(MyKernel, "my_kernel")
```

The Makefile picks up any `.cu` file under `src/` automatically.

## Available kernels

- `vecadd` - elementwise add. Ground truth: `thrust::transform`.
- `saxpy` - `y = a*x + y`. Ground truth: `cublasSaxpy`.
- `matmul` - 1024x1024 matrix multiply. Ground truth: `cublasSgemm`
  (pedantic math mode, so it's a true fp32 reference).
- `scan` - inclusive prefix sum. Ground truth: `thrust::inclusive_scan`.
  Custom `scan_kernel()` in `src/kernels/scan.cu` is an unimplemented stub -
  fill it in; `verify()` will FAIL until it's correct.
# cudasbox
