import os
import shutil
import sys

import numpy as np

print("Python:", sys.version)
print("Python executable:", sys.executable)
print("NumPy:", np.__version__)

cuda_path = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
print("CUDA_PATH:", cuda_path or "<not set>")
print("nvcc found:", bool(shutil.which("nvcc")))

torch_available = False
try:
    import torch

    print("PyTorch:", torch.__version__)
    print("PyTorch CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        torch_available = True
        print("PyTorch GPU device count:", torch.cuda.device_count())
        print("PyTorch GPU device:", torch.cuda.get_device_name(0))
    else:
        print("PyTorch GPU device: not available")
except Exception as e:
    print("PyTorch check failed:", e)

try:
    import numba
    from numba import cuda as numba_cuda

    print("Numba:", numba.__version__)
    print("Numba CUDA available:", numba_cuda.is_available())
except Exception as e:
    print("Numba: not installed or unavailable:", e)

try:
    import cupy as cp

    print("CuPy:", cp.__version__)
    print("CuPy CUDA available:", cp.cuda.is_available())
except Exception as e:
    print("CuPy: not installed or unavailable:", e)

if torch_available:
    print("CUDA environment looks ready for GPU work.")
else:
    print("CUDA is not available in this interpreter. Use the conda environment with PyTorch GPU support.")
