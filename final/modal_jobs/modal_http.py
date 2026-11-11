"""Compile modules/qwen3_model.cu, start server/http_server.py (--max-batch-size 4, --log-steps) on a Modal H200 and run
server/test_http.py against it on localhost in the same container (test H; exit status is the result).

Run from final/:
    modal run -m modal_jobs.modal_http --model Qwen/Qwen3-0.6B --mode paged [--num-kv-blocks 2]
"""
import subprocess

import modal

from modal_jobs.aiperf_common import wait_ready
from modal_jobs.modal_common import (GPU, HF_HOME, TIMEOUT, WORKDIR, compile_module, hf_cache, image, run_script,
                                     server_command)

app = modal.App("final-qwen3-http", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model, mode, num_kv_blocks):
    lib = compile_module("model")
    server = subprocess.Popen(server_command(lib, model, mode, log_steps=True, num_kv_blocks=num_kv_blocks), cwd=WORKDIR)
    wait_ready(server)
    # The pool size lets the test expect HTTP 400 for requests that need more blocks than the whole pool.
    status = run_script(["server.test_http", model, str(num_kv_blocks)])
    server.terminate()
    server.wait()
    return status


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B", mode: str = "baseline", num_kv_blocks: int = 0):
    raise SystemExit(run.remote(model, mode, num_kv_blocks))
