"""Compile modules/qwen3_model.cu and run benchmark/benchmark.py (Qwen/Qwen3-4B, this implementation against HF) on a
Modal GPU (modal_common.GPU, H100: the sm_90 binaries do not run on the A100-80GB that week_04_05 used).

Run from week_07/:
    modal run -m modal_jobs.modal_benchmark
"""
import modal

from modal_jobs.modal_common import GPU, HF_HOME, TIMEOUT, compile_module, hf_cache, image, run_script

app = modal.App("week07-qwen3-benchmark", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def run():
    lib = compile_module("model")
    return run_script(["benchmark.benchmark", lib])


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
