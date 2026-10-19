"""Modal image, GPU and compile settings shared by every modal_<module>.py (toolchain validated by smoke_test/, see CLAUDE.md "工具链")."""
import subprocess
from pathlib import Path

import modal

# Real checkpoints are cached across runs in a Modal Volume mounted at HF_HOME.
HF_HOME = "/root/hf_cache"
hf_cache = modal.Volume.from_name("week7-hf-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:13.4.3-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.14.1", "safetensors==0.8.0", "sqlalchemy>=2.0", "numpy", "transformers==5.20.1")
    .env({"HF_HOME": HF_HOME})
    .add_local_python_source("modal_common")
    .add_local_dir(Path(__file__).parent, "/root/week7", ignore=["**/__pycache__", "**/*.so", "docs", ".venv", "__debug__", ".DS_Store"])
)
GPU = "A10"
TIMEOUT = 3600
NVCC = ["nvcc", "--enable-tile", "-std=c++20", "-arch=sm_80", "-shared", "-Xcompiler", "-fPIC"]


def compile_module(module):
    """Compile qwen3_<module>.cu inside the Modal container; returns the path of the shared library."""
    lib = f"/tmp/libqwen3_{module}.so"
    subprocess.run(NVCC + [f"qwen3_{module}.cu", "-o", lib], cwd="/root/week7", check=True)
    return lib


def run_script(args):
    """Run python with args (script and its arguments) in the uploaded folder; returns its exit status."""
    result = subprocess.run(["python"] + args, cwd="/root/week7")
    return result.returncode


def compile_and_run(module):
    """Compile qwen3_<module>.cu and run run_<module>.py against <module>_test.db inside the Modal container.
    Returns the exit status of run_<module>.py (0 iff all cases pass)."""
    lib = compile_module(module)
    return run_script([f"run_{module}.py", f"{module}_test.db", lib])
