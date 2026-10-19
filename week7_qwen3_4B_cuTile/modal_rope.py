"""Compile qwen3_rope.cu and run run_rope.py against rope_test.db on a Modal GPU.

Run from week7_qwen3_4B_cuTile/ after `python generate_rope_test.py rope_test.db`:
    modal run modal_rope.py
"""
import modal

from modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("week7-qwen3-rope", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("rope")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
