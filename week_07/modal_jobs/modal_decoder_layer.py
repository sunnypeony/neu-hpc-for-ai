"""Generate build/decoder_layer_test.db, compile modules/qwen3_decoder_layer.cu and run tests/run_decoder_layer.py against it on a Modal GPU.

Run from week_07/ (the database is generated in the container):
    modal run -m modal_jobs.modal_decoder_layer
"""
import modal

from modal_jobs.modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("week07-qwen3-decoder-layer", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("decoder_layer")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
