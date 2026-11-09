"""Start `vllm serve` on a Modal H100 and run `aiperf profile` against it on localhost in the same container, for every
configuration of a workload (aiperf_common.WORKLOADS, the same as modal_server_aiperf.py); the AIPerf output files and
vLLM's log of each configuration are copied back to build/aiperf/vllm-<model>/<workload>/<configuration>/ (not committed).

vLLM has its own image (not modal_common.image); AIPerf is in a separate venv of it (aiperf_common). Both versions are
pinned. From Stage 5 vLLM runs with --no-enable-prefix-caching (AIPerf's synthetic prompts share prefixes).

Run from week_07/:
    modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-0.6B                                  # smoke workload
    modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-4B --workload-name W2 [--only c8] [--repeat 3] [--rates ...]
"""
import subprocess

import modal

from modal_jobs.aiperf_common import (AIPERF, INSTALL_AIPERF, PORT, SERVER_LOG, WORKLOAD_TIMEOUT, run_configs, save,
                                      wait_ready, workload)
from modal_jobs.modal_common import GPU, HF_HOME, hf_cache

VLLM_VERSION = "0.32.0"

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:13.4.3-devel-ubuntu24.04", add_python="3.12")
    .pip_install("uv")
    .run_commands(f"uv pip install --system vllm=={VLLM_VERSION}", INSTALL_AIPERF)
    .env({"HF_HOME": HF_HOME})
)

app = modal.App("week07-vllm-aiperf", image=vllm_image)


def vllm_command(model):
    return ["vllm", "serve", model, "--port", str(PORT), "--dtype", "bfloat16", "--max-model-len", "4096", "--seed", "0",
            "--no-enable-prefix-caching"]


@app.function(gpu=GPU, timeout=WORKLOAD_TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model, configs):
    subprocess.run(["vllm", "--version"])
    subprocess.run([AIPERF, "--version"])
    print(" ".join(vllm_command(model)), flush=True)
    with open(SERVER_LOG, "w") as log:
        server = subprocess.Popen(vllm_command(model), stdout=log, stderr=subprocess.STDOUT)
        wait_ready(server)
        hf_cache.commit()
        results = run_configs(model, configs)
        server.terminate()
        server.wait()
    return results


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B", workload_name: str = "smoke", only: str = "", requests: int = 0, repeat: int = 1,
         rates: str = ""):
    configs = workload(workload_name, rates, only, requests, repeat)
    results = run.remote(model, configs)
    raise SystemExit(save(results, f"vllm-{model.split('/')[-1]}/{workload_name}"))
