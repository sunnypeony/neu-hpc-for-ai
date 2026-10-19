"""Compile qwen3_model.cu and run run_model.py against model_test.db on a Modal GPU.

Run from week7_qwen3_4B_cuTile/ after `python generate_model_test.py model_test.db`:
    modal run modal_model.py
"""
import modal

from modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("week7-qwen3-model", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("model")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
