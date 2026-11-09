"""Compile modules/qwen3_model.cu, start server/http_server.py on a Modal H100 and run `aiperf profile` against it on
localhost in the same container, for every configuration of a workload (aiperf_common.WORKLOADS, the same as
modal_vllm_aiperf.py); the AIPerf output files and the server's step log of each configuration are copied back to
build/aiperf/ours-<mode>-<model>/<workload>/<configuration>/ (not committed).

Run from week_07/:
    modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-0.6B --mode baseline [--log-steps]       # smoke workload
    modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-4B --mode full --log-steps --workload-name W2 \\
        --max-batch-size 32 --num-kv-blocks 6000 [--only c8] [--requests 16] [--repeat 3] [--rates 0.5,1,2 for W6]
"""
import subprocess

import modal

from modal_jobs.aiperf_common import AIPERF, CONCURRENCY, SERVER_LOG, WORKLOAD_TIMEOUT, run_configs, save, wait_ready, workload
from modal_jobs.modal_common import GPU, HF_HOME, WORKDIR, compile_module, hf_cache, image, server_command

app = modal.App("week07-server-aiperf", image=image)


@app.function(gpu=GPU, timeout=WORKLOAD_TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model, mode, log_steps, max_batch_size, num_kv_blocks, configs):
    lib = compile_module("model")
    subprocess.run([AIPERF, "--version"])
    command = server_command(lib, model, mode, log_steps, num_kv_blocks, max_batch_size)
    print(" ".join(command), flush=True)
    with open(SERVER_LOG, "w") as log:
        server = subprocess.Popen(command, cwd=WORKDIR, stdout=log, stderr=subprocess.STDOUT)
        wait_ready(server)
        results = run_configs(model, configs)
        server.terminate()
        server.wait()
    return results


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B", mode: str = "baseline", log_steps: bool = False, workload_name: str = "smoke",
         max_batch_size: int = CONCURRENCY, num_kv_blocks: int = 0, only: str = "", requests: int = 0, repeat: int = 1,
         rates: str = ""):
    configs = workload(workload_name, rates, only, requests, repeat)
    results = run.remote(model, mode, log_steps, max_batch_size, num_kv_blocks, configs)
    raise SystemExit(save(results, f"ours-{mode}-{model.split('/')[-1]}/{workload_name}"))
