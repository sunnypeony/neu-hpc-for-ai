"""Compile qwen3_attention.cu and run run_attention.py against attention_test.db on a Modal GPU.

Run from week7_qwen3_4B_cuTile/ after `python generate_attention_test.py attention_test.db`:
    modal run modal_attention.py
"""
import modal

from modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("week7-qwen3-attention", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("attention")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
