"""Compile modules/qwen3_rope.cu and run tests/run_rope.py against build/rope_test.db on a Modal GPU.

Run from week7_qwen3_4B_cuTile/ after `python -m tests.generate_rope_test build/rope_test.db`:
    modal run -m modal_jobs.modal_rope
"""
import modal

from modal_jobs.modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("week7-qwen3-rope", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("rope")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
