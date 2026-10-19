"""Compile qwen3_model.cu and run benchmark.py (Qwen/Qwen3-4B, this implementation against HF) on a Modal A100-80GB.
Only this script uses the A100-80GB; every other modal_<x>.py uses modal_common.GPU.

Run from week7_qwen3_4B_cuTile/:
    modal run modal_benchmark.py
"""
import modal

from modal_common import HF_HOME, TIMEOUT, compile_module, hf_cache, image, run_script

app = modal.App("week7-qwen3-benchmark", image=image)


@app.function(gpu="A100-80GB", timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def run():
    lib = compile_module("model")
    return run_script(["benchmark.py", lib])


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
