"""Compile qwen3_mlp.cu and run run_mlp.py against mlp_test.db on a Modal GPU.

Run from week7_qwen3_4B_cuTile/ after `python generate_mlp_test.py mlp_test.db`:
    modal run modal_mlp.py
"""
import subprocess
from pathlib import Path

import modal

# Toolchain validated by smoke_test/ (see CLAUDE.md "工具链").
image = (
    modal.Image.from_registry("nvidia/cuda:13.4.3-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.14.1", "safetensors==0.8.0", "sqlalchemy>=2.0", "numpy")
    .add_local_dir(Path(__file__).parent, "/root/week7", ignore=["**/__pycache__", "**/*.so", "docs"])
)
app = modal.App("week7-qwen3-mlp", image=image)
NVCC = ["nvcc", "--enable-tile", "-std=c++20", "-arch=sm_80", "-shared", "-Xcompiler", "-fPIC"]


@app.function(gpu="A10", timeout=1200)
def run():
    subprocess.run(NVCC + ["qwen3_mlp.cu", "-o", "/tmp/libqwen3_mlp.so"], cwd="/root/week7", check=True)
    subprocess.run(["python", "run_mlp.py", "mlp_test.db", "/tmp/libqwen3_mlp.so"], cwd="/root/week7", check=True)


@app.local_entrypoint()
def main():
    run.remote()
