"""Start `vllm serve` on a Modal H200 and run `aiperf profile` against it on localhost in the same container, for every
configuration of a workload (aiperf_common.WORKLOADS, the same as modal_server_aiperf.py); the AIPerf output files and
vLLM's log of each configuration are copied back to build/aiperf/vllm-<model>/<workload>/<configuration>/ (not committed).

vLLM has its own image (not modal_common.image); AIPerf is in a separate venv of it (aiperf_common). Both versions are
pinned. From week_07 Stage 5 vLLM runs with --no-enable-prefix-caching (AIPerf's synthetic prompts share prefixes).
--yarn applies YaRN (factor 4.0625, original_max_position_embeddings 32768) through --hf-overrides "rope_parameters", as in
vLLM 0.32.0's docs/features/context_extension.md; --allow-long-max-model-len sets VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 (vLLM
refuses a --max-model-len above the length it derives from the model config otherwise).

Run from final/:
    modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-0.6B                                  # smoke workload
    modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-4B --workload-name W2 [--only c8] [--repeat 3] [--rates ...]
    modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-4B --workload-name long128k --yarn --max-model-len 131328 \
        [--allow-long-max-model-len]                                                     # weekly long-context measurement
    modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-30B-A3B --workload-name W1,W2,W3,W4,W5 [--gpus 2]
    modal run -m modal_jobs.modal_vllm_aiperf --model Qwen/Qwen3-4B --workload-name single   # one sequence, 3072 in / 1024 out

--workload-name takes several workloads separated by commas, run one after another against the same vLLM server (their
configuration names must differ). --gpus K > 1 runs vLLM on gpu="H200:K" with data parallelism K and expert parallelism
(--data-parallel-size K --enable-expert-parallel, TP 1: vLLM 0.32.0 docs/serving/expert_parallel_deployment.md "Single Node
Deployment"; all-to-all backend left at its default); results go to build/aiperf/vllm-dp<K>ep-<model>/<workload>/.
"""
import json
import os
import subprocess

import modal

from modal_jobs.aiperf_common import (AIPERF, INSTALL_AIPERF, PORT, SERVER_LOG, WORKLOAD_TIMEOUT, run_configs, save,
                                      wait_ready, workload)
from modal_jobs.modal_common import GPU, HF_HOME, hf_cache

VLLM_VERSION = "0.32.0"
# YaRN of the weekly long-context measurement (CLAUDE.md); rope_theta of Qwen3 is part of rope_parameters.
YARN = {"rope_parameters": {"rope_type": "yarn", "factor": 4.0625, "original_max_position_embeddings": 32768, "rope_theta": 1000000}}

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:13.4.3-devel-ubuntu24.04", add_python="3.12")
    .pip_install("uv")
    .run_commands(f"uv pip install --system vllm=={VLLM_VERSION}", INSTALL_AIPERF)
    .env({"HF_HOME": HF_HOME})
)

app = modal.App("final-vllm-aiperf", image=vllm_image)


def vllm_command(model, max_model_len, yarn, gpus):
    return (["vllm", "serve", model, "--port", str(PORT), "--dtype", "bfloat16", "--max-model-len", str(max_model_len),
             "--seed", "0", "--no-enable-prefix-caching"] + (["--hf-overrides", json.dumps(YARN)] if yarn else [])
            + (["--data-parallel-size", str(gpus), "--enable-expert-parallel"] if gpus > 1 else []))


@app.function(gpu=GPU, timeout=WORKLOAD_TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model, configs, max_model_len, yarn, allow_long, gpus):
    subprocess.run(["vllm", "--version"])
    subprocess.run([AIPERF, "--version"])
    command = vllm_command(model, max_model_len, yarn, gpus)
    env = os.environ | ({"VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1"} if allow_long else {})
    print(" ".join(command), flush=True)
    with open(SERVER_LOG, "w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            wait_ready(server)
        finally:
            # vLLM's startup log (configuration, max_model_len, RoPE scaling, or why it exited).
            print(open(SERVER_LOG).read(), flush=True)
        hf_cache.commit()
        results = run_configs(model, configs)
        server.terminate()
        server.wait()
    return results


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B", workload_name: str = "smoke", only: str = "", requests: int = 0, repeat: int = 1,
         rates: str = "", max_model_len: int = 4096, yarn: bool = False, allow_long_max_model_len: bool = False, gpus: int = 1):
    names = workload_name.split(",")
    configs = {name: workload(name, rates, only, requests, repeat) for name in names}
    results = run.with_options(gpu=f"H200:{gpus}").remote(model, sum(configs.values(), []), max_model_len, yarn,
                                                          allow_long_max_model_len, gpus)
    server = f"vllm-dp{gpus}ep" if gpus > 1 else "vllm"
    statuses = [save({c["name"]: results[c["name"]] for c in configs[name]}, f"{server}-{model.split('/')[-1]}/{name}")
                for name in names if configs[name]]
    raise SystemExit(max(statuses))
