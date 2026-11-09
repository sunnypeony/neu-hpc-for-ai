"""Generate build/mlp_test.db, compile modules/qwen3_mlp.cu and run tests/run_mlp.py against it on a Modal GPU.

Run from final/ (the database is generated in the container):
    modal run -m modal_jobs.modal_mlp
"""
import modal

from modal_jobs.modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("final-qwen3-mlp", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("mlp")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
