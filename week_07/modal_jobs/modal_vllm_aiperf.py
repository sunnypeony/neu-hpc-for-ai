"""Start `vllm serve` on a Modal H100 and run `aiperf profile` against it on localhost in the same container; the AIPerf
output files are copied back to build/aiperf/vllm-<model>/ (not committed).

vLLM has its own image (not modal_common.image); AIPerf is in a separate venv of it (aiperf_common). Both versions are pinned.

Run from week_07/:
    modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-0.6B
"""
import subprocess

import modal

from modal_jobs.aiperf_common import AIPERF, INSTALL_AIPERF, PORT, aiperf_command, artifacts, save, wait_ready
from modal_jobs.modal_common import GPU, HF_HOME, TIMEOUT, hf_cache

VLLM_VERSION = "0.32.0"

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:13.4.3-devel-ubuntu24.04", add_python="3.12")
    .pip_install("uv")
    .run_commands(f"uv pip install --system vllm=={VLLM_VERSION}", INSTALL_AIPERF)
    .env({"HF_HOME": HF_HOME})
)

app = modal.App("week07-vllm-aiperf", image=vllm_image)


def vllm_command(model):
    return ["vllm", "serve", model, "--port", str(PORT), "--dtype", "bfloat16", "--max-model-len", "4096", "--seed", "0"]


@app.function(gpu=GPU, timeout=TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model):
    subprocess.run(["vllm", "--version"])
    subprocess.run([AIPERF, "--version"])
    print(" ".join(vllm_command(model)), flush=True)
    server = subprocess.Popen(vllm_command(model))
    wait_ready(server)
    hf_cache.commit()
    print(" ".join(aiperf_command(model)), flush=True)
    status = subprocess.run(aiperf_command(model)).returncode
    server.terminate()
    server.wait()
    return status, artifacts()


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B"):
    status, files = run.remote(model)
    save(files, f"vllm-{model.split('/')[-1]}")
    raise SystemExit(status)
