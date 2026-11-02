"""Generate build/kv_attention_test.db, compile modules/qwen3_kv_attention.cu and run tests/run_kv_attention.py against it on a Modal GPU.

Run from week_07/ (the database is generated in the container):
    modal run -m modal_jobs.modal_kv_attention
"""
import modal

from modal_jobs.modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("week07-qwen3-kv-attention", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("kv_attention")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
