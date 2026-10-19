"""Compile modules/qwen3_attention.cu and run tests/run_attention.py against build/attention_test.db on a Modal GPU.

Run from week7_qwen3_4B_cuTile/ after `python -m tests.generate_attention_test build/attention_test.db`:
    modal run -m modal_jobs.modal_attention
"""
import modal

from modal_jobs.modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("week7-qwen3-attention", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("attention")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
