"""Compile modules/qwen3_model.cu, start server/http_server.py on a Modal H200 and run `aiperf profile` against it on
localhost in the same container, for every configuration of a workload (aiperf_common.WORKLOADS, the same as
modal_vllm_aiperf.py); the AIPerf output files and the server's step log of each configuration are copied back to
build/aiperf/ours-<mode>-<model>/<workload>/<configuration>/ (not committed).

Run from final/:
    modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-0.6B --mode baseline [--log-steps]       # smoke workload
    modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-4B --mode full --log-steps --workload-name W2 \\
        --max-batch-size 32 --num-kv-blocks 6000 [--only c8] [--requests 16] [--repeat 3] [--rates 0.5,1,2 for W6]
    modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-4B --mode full --log-steps --workload-name long128k \
        --max-batch-size 1 --num-kv-blocks 2100 --rope-scaling '<json>'                  # weekly long-context measurement
    modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-4B --mode full --workload-name single --max-batch-size 32 \
        --num-kv-blocks 6400                                         # one sequence, 3072 in / 1024 out (prints the TTFT / ITL table)
    modal run -m modal_jobs.modal_server_aiperf --model Qwen/Qwen3-4B --mode full --log-steps --workload-name sweep \
        --max-batch-size 1 --num-kv-blocks 2100 [--timeout 14400]                         # TTFT scaling sweep
"""
import os
import subprocess
import sys
import threading

import modal

from modal_jobs.aiperf_common import (AIPERF, CONCURRENCY, LONG_TIMEOUTS, SERVER_LOG, WORKLOAD_TIMEOUT, run_configs, save,
                                      wait_ready, workload)
from modal_jobs.modal_common import GPU, HF_HOME, WORKDIR, compile_module, hf_cache, image, server_command

app = modal.App("final-server-aiperf", image=image)


def tee(lines, log):
    for line in lines:
        sys.stdout.write(line)
        sys.stdout.flush()
        log.write(line)
        log.flush()


@app.function(gpu=GPU, timeout=WORKLOAD_TIMEOUT, volumes={HF_HOME: hf_cache})
def run(model, mode, log_steps, max_batch_size, num_kv_blocks, configs, rope_scaling):
    lib = compile_module("model")
    subprocess.run([AIPERF, "--version"])
    command = server_command(lib, model, mode, log_steps, num_kv_blocks, max_batch_size, rope_scaling)
    print(" ".join(command), flush=True)
    with open(SERVER_LOG, "w") as log:
        # The server's output goes to SERVER_LOG (cut per configuration by run_configs) and, line by line as it is
        # written, to this container's stdout, so it reaches the local `modal run` output even if the function times out.
        server = subprocess.Popen(command, cwd=WORKDIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  env=os.environ | {"PYTHONUNBUFFERED": "1"})
        threading.Thread(target=tee, args=(server.stdout, log), daemon=True).start()
        wait_ready(server)
        results = run_configs(model, configs)
        server.terminate()
        server.wait()
    return results


@app.local_entrypoint()
def main(model: str = "Qwen/Qwen3-0.6B", mode: str = "baseline", log_steps: bool = False, workload_name: str = "smoke",
         max_batch_size: int = CONCURRENCY, num_kv_blocks: int = 0, only: str = "", requests: int = 0, repeat: int = 1,
         rates: str = "", warmup: int = -1, timeout: int = 0, rope_scaling: str = ""):
    configs = workload(workload_name, rates, only, requests, repeat, warmup)
    # timeout: the Modal timeout of this run in seconds (at most 24 hours); 0: 1 hour for the long-context workloads
    # (LONG_TIMEOUTS), WORKLOAD_TIMEOUT for the others.
    timeout = timeout or LONG_TIMEOUTS.get(workload_name, WORKLOAD_TIMEOUT)
    results = run.with_options(timeout=timeout).remote(model, mode, log_steps, max_batch_size, num_kv_blocks, configs,
                                                       rope_scaling)
    # The results of a run with rope scaling go to ours-<mode>-yarn-<model>.
    name = f"ours-{mode}{'-yarn' if rope_scaling else ''}-{model.split('/')[-1]}"
    raise SystemExit(save(results, f"{name}/{workload_name}"))
