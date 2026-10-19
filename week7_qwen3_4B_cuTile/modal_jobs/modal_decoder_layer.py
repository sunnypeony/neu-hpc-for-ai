"""Compile qwen3_decoder_layer.cu and run run_decoder_layer.py against decoder_layer_test.db on a Modal GPU.

Run from week7_qwen3_4B_cuTile/ after `python generate_decoder_layer_test.py decoder_layer_test.db`:
    modal run modal_decoder_layer.py
"""
import modal

from modal_common import GPU, TIMEOUT, compile_and_run, image

app = modal.App("week7-qwen3-decoder-layer", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT)
def run():
    return compile_and_run("decoder_layer")


@app.local_entrypoint()
def main():
    raise SystemExit(run.remote())
