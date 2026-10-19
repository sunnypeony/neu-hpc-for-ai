"""Compile modules/qwen3_model.cu and run tests/run_model.py against build/model_test.db on a Modal GPU.

Run from week7_qwen3_4B_cuTile/ after `python -m tests.generate_model_test build/model_test.db`:
    modal run -m modal_jobs.modal_model
"""
import modal

from modal_jobs.modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("week7-qwen3-model", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("model")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
