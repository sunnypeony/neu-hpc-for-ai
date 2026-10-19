"""Compile qwen3_rmsnorm.cu and run run_rmsnorm.py against rmsnorm_test.db on a Modal GPU.

Run from week7_qwen3_4B_cuTile/ after `python generate_rmsnorm_test.py rmsnorm_test.db`:
    modal run modal_rmsnorm.py
"""
import modal

from modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("week7-qwen3-rmsnorm", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("rmsnorm")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
