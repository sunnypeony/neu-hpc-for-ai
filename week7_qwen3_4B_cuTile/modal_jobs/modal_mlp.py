"""Compile modules/qwen3_mlp.cu and run tests/run_mlp.py against build/mlp_test.db on a Modal GPU.

Run from week7_qwen3_4B_cuTile/ after `python -m tests.generate_mlp_test build/mlp_test.db`:
    modal run -m modal_jobs.modal_mlp
"""
import modal

from modal_jobs.modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("week7-qwen3-mlp", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("mlp")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
