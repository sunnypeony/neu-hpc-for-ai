"""Toolchain smoke test on Modal: compile vector_add.cu into a shared library and run it on a GPU.

Run from week7_qwen3_4B_cuTile/:  modal run smoke_test/modal_vector_add.py
"""
import subprocess
from pathlib import Path

import modal

image = (
    modal.Image.from_registry("nvidia/cuda:13.4.3-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.14.1", "numpy")
    .add_local_dir(Path(__file__).parent, "/root/smoke_test")
)
app = modal.App("week7-smoke-test", image=image)


@app.function(gpu="A10", timeout=600)
def smoke_test():
    subprocess.run(["nvidia-smi"], check=True)
    subprocess.run(["nvcc", "--version"], check=True)
    subprocess.run(["nvcc", "--enable-tile", "-std=c++20", "-arch=sm_80", "-shared", "-Xcompiler", "-fPIC",
                    "/root/smoke_test/vector_add.cu", "-o", "/tmp/libvector_add.so"], check=True)
    subprocess.run(["python", "/root/smoke_test/run_vector_add.py", "/tmp/libvector_add.so"], check=True)


@app.local_entrypoint()
def main():
    smoke_test.remote()
