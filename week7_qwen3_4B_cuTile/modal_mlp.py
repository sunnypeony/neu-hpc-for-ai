"""Compile qwen3_mlp.cu and run run_mlp.py against mlp_test.db on a Modal GPU.

Run from week7_qwen3_4B_cuTile/ after `python generate_mlp_test.py mlp_test.db`:
    modal run modal_mlp.py
"""
import modal

from modal_common import GPU, compile_and_run, image

app = modal.App("week7-qwen3-mlp", image=image)


@app.function(gpu=GPU, timeout=1200)
def run():
    compile_and_run("mlp")


@app.local_entrypoint()
def main():
    run.remote()
