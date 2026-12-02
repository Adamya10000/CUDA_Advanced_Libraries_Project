# Project title

**GPU-Accelerated Sobel Edge Detection with PyCUDA: CPU vs GPU on the USC-SIPI Miscellaneous Set**

# Repository

https://github.com/Adamya10000/CUDA_Advanced_Libraries_Project

# Proof of execution artifacts

* `results/execution_times.csv`: CPU time, GPU time and speedup for each of the 39 images
* `output/*_edges_gpu.png`: 39 edge maps produced by the CUDA kernel
* `output/*_edges_cpu.png`: 39 edge maps produced by the CPU (SciPy) reference, for comparison

# Code project description

This project runs Sobel edge detection on the 39 images of the USC-SIPI Miscellaneous set and compares a CPU
implementation with a GPU implementation. The set has 14 images at 256×256, 22 at 512×512 and 3 at 1024×1024.
The GPU path is Python with PyCUDA. A hand-written CUDA kernel (`src/sobel_kernel.cu`) is compiled at runtime
with `SourceModule` and launched with one thread per pixel in 32×8 blocks. Each thread computes the horizontal
and vertical 3×3 gradients and writes their magnitude. The CPU reference applies the same two kernels with SciPy
convolution. For every image the program saves both edge maps and records the CPU time, the GPU time and the
speedup in `results/execution_times.csv`.

**Approach.** I wrote the CPU version first, so I had a reference to check the GPU output against. Then I moved
the stencil into a CUDA kernel. Every output pixel depends only on its 3×3 neighbourhood, so it maps directly
to one thread per pixel. I also wrote a shared-memory tiled variant of the kernel, which loads each block's tile
with a one-pixel halo, for comparison.

**Issues.**
* I developed on Windows, where PyCUDA needs the MSVC compiler (`cl.exe`) on the PATH to compile kernels.
  I added a helper that finds Visual Studio's compiler using `vswhere` and adds it to the PATH automatically.
* My CUDA version rejected the newer MSVC by default, so the kernel compiles with `-allow-unsupported-compiler`.
* If CUDA isn't available, the program falls back to CPU-only mode instead of crashing.

**Results.** All 39 images were processed. The GPU path took 157 ms in total, against 990 ms on the CPU.

* The first image shows a misleading 192x speedup, because SciPy loads on the first CPU call. Leaving that warm-up
  out, the mean speedup is 3.6x, and the total is 603 ms on the CPU against 155 ms on the GPU (3.9x).
* The speedup grows with image size: mostly 1.1–1.5x at 256×256, 2.8–5.3x at 512×512 and 6.8–10.7x at 1024×1024.
* The GPU timing includes memory allocation and host↔device copies. On small images those fixed costs dominate.
  On larger images the parallel kernel wins clearly.
* The CPU and GPU edge maps look alike. The CPU normalises to the image's own maximum, while the GPU uses a fixed
  scale, so their brightness differs slightly.

**Lessons and next steps.**
* Warm-up and transfer costs have to be measured separately, or the speedup numbers mislead.
* GPUs pay off as the amount of work per launch grows.
* Next steps:
  * time the kernel alone with CUDA events
  * reuse device buffers and batch several images per launch
  * benchmark the shared-memory variant
  * compare against library implementations such as NPP or OpenCV CUDA
