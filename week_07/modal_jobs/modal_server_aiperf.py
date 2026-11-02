"""Compile modules/qwen3_model.cu, start server/http_server.py on a Modal H100 and run `aiperf profile` against it on
localhost in the same container (the same workload as modal_vllm_aiperf.py); the AIPerf output files are copied back to
build/aiperf/ours-<mode>-<model>/ (not committed).

Run from week_07/:
    modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-0.6B --mode baseline [--log-steps]
"""
import subprocess

import modal

from modal_jobs.aiperf_common import AIPERF, aiperf_command, artifacts, save, wait_ready
from modal_jobs.modal_common import GPU, HF_HOME, TIMEOUT, WORKDIR, compile_module, hf_cache, image, server_command

app = modal.App("week07-server-aiperf", image=image)


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model, mode, log_steps):
    lib = compile_module("model")
    subprocess.run([AIPERF, "--version"])
    print(" ".join(server_command(lib, model, mode, log_steps)), flush=True)
    server = subprocess.Popen(server_command(lib, model, mode, log_steps), cwd=WORKDIR)
    wait_ready(server)
    print(" ".join(aiperf_command(model)), flush=True)
    status = subprocess.run(aiperf_command(model)).returncode
    server.terminate()
    server.wait()
    return status, artifacts()


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B", mode: str = "baseline", log_steps: bool = False):
    status, files = run.remote(model, mode, log_steps)
    save(files, f"ours-{mode}-{model.split('/')[-1]}")
    raise SystemExit(status)
