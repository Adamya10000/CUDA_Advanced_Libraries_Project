# GPU Accelerated Image Edge Detection using PyCUDA

## Project Description

This project implements **Sobel edge detection** on images using GPU-accelerated CUDA kernels with PyCUDA. It applies custom CUDA kernels for parallel edge detection and compares CPU vs GPU performance. Each GPU thread processes one pixel, demonstrating the power of GPU parallelism for image processing tasks.

## Dataset Explanation

This project uses images from the **USC SIPI Image Database (Miscellaneous category)** - high-quality test images commonly used in image processing research:
These diverse images provide varied edge characteristics for robust edge detection testing.

## Quickstart

```bash
git clone https://github.com/Adamya10000/CUDA_Advanced_Libraries_Project.git
cd CUDA_Advanced_Libraries_Project
```



Install dependencies:
```bash
pip install -r requirements.txt
```

Run the pipeline:
```bash
bash run.sh
```

Or run directly:
```bash
python3 src/edge_detection.py
```

## How to Run

### Full Pipeline
```bash
bash run.sh
```

### Direct Python Command
```bash
python3 src/edge_detection.py
```

### To Process Single Image
```python
from edge_detection import EdgeDetector
detector = EdgeDetector()
cpu_time, gpu_time = detector.process_image('misc/boat.512.tiff')
print(f"Speedup: {cpu_time/gpu_time:.2f}x")
```

## CLI Commands

**Run full pipeline:**
```bash
bash run.sh
python3 src/edge_detection.py
```

**Check GPU availability:**
```bash
python3 -c "import pycuda; print('GPU available')"
nvidia-smi
```

**View results:**
```bash
cat results/execution_times.csv
python3 -c "import pandas as pd; print(pd.read_csv('results/execution_times.csv'))"
```

**List output images:**
```bash
ls -lh output/
find output -name "*.png" | wc -l
```

**Process with custom paths:**
```bash
python3 << 'EOF'
from edge_detection import EdgeDetector
detector = EdgeDetector()
detector.process_batch(image_dir='misc', output_dir='output', results_dir='results')
EOF
```

**Build with CMake:**
```bash
mkdir build && cd build
cmake -G "Visual Studio 18 2026" -A x64 -T "cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1" -DCUDA_ARCH=75 ..
make
```

If CMake reports `No CUDA toolset found`, make sure Visual Studio Build Tools (C++ workload) and CUDA Visual Studio integration are installed, then configure with the `-T "cuda=..."` option shown above.



## Results

The pipeline processed 39 USC-SIPI Miscellaneous images (14 at 256×256, 22 at 512×512 and 3 at 1024×1024) and wrote a CPU and a GPU edge map for each one, 78 images in `output/`. The timings for every image are in [results/execution_times.csv](results/execution_times.csv).

* The GPU path took 157 ms in total, against 990 ms on the CPU.
* The first image (4.1.01) shows a 192x speedup. That is CPU warm-up: SciPy loads on the first call. Leaving it out, the mean speedup is **3.6x**, and the total is 603 ms on the CPU against 155 ms on the GPU (3.9x).
* The speedup grows with image size: mostly 1.1–1.5x at 256×256, 2.8–5.3x at 512×512 and 6.8–10.7x at 1024×1024. The GPU time includes allocation and host↔device copies, so these fixed costs dominate on small images.

| Image | CPU (SciPy) | GPU (CUDA kernel) |
|---|---|---|
| 7.2.01 | ![](output/7.2.01_edges_cpu.png) | ![](output/7.2.01_edges_gpu.png) |

## Expected Outputs

**Edge Images** (in `output/`):
- `{image_name}_edges_cpu.png` - CPU-based edge detection
- `{image_name}_edges_gpu.png` - GPU-based edge detection

If CUDA compilation fails, the script continues in CPU-only mode and only writes `_edges_cpu.png`.

**Performance Metrics** (in `results/execution_times.csv`):
```
image,cpu_time_ms,gpu_time_ms,speedup
boat.512.tiff,245.32,18.45,13.30
house.tiff,156.78,12.34,12.71
```

## Sobel Edge Detection

The Sobel operator uses two 3×3 kernels:

**Gx (horizontal gradient):**
```
[-1  0  +1]
[-2  0  +2]
[-1  0  +1]
```

**Gy (vertical gradient):**
```
[-1  -2  -1]
[ 0   0   0]
[+1  +2  +1]
```

**Edge Magnitude:** `G = sqrt(Gx² + Gy²)`

## GPU Acceleration

- **Parallelism**: Each thread processes one pixel
- **Block Size**: 32×8 threads per block (optimized)
- **Memory**: Global-memory reads for the pipeline kernel; a shared-memory tiled variant is included in `src/sobel_kernel.cu`
- **Speedup**: about 3.6x on average, and up to 10.7x on 1024×1024 images (see Results)
- **Kernels**: Both basic and shared-memory optimized versions included

## Installation

**Requirements:**
- Python 3.8+
- NVIDIA GPU with CUDA Compute Capability 3.0+
- CUDA Toolkit 11.0+

**Install:**
```bash
pip install -r requirements.txt
```

## Dependencies

- PyCUDA - GPU programming
- NumPy - Numerical computing
- OpenCV - Image I/O
- SciPy - Scientific computing
- Pandas - CSV handling

## References

- Sobel Operator: https://en.wikipedia.org/wiki/Sobel_operator
- PyCUDA: https://documen.tician.de/pycuda/
- USC SIPI: http://sipi.usc.edu/database/
- CUDA Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/

---
