"""Start the data-parallel server (server/dp_launch.py: load balancer, K API servers, coordinator, K engine cores) on K Modal
H200 in one container and run test H (server/test_http.py) or an AIPerf workload (aiperf_common, as
modal_server_aiperf.py) against the load balancer's port; the launcher's output (every process's lines, prefixed with
its name) goes to this container's stdout and to SERVER_LOG.

Run from final/:
    modal run -m modal_jobs.modal_dp_server --k 2 --model Qwen/Qwen3-4B --test                  # test H; exit status is the result
    modal run -m modal_jobs.modal_dp_server --k 2 --model Qwen/Qwen3-4B --workload-name W2 --max-batch-size 32 \\
        --num-kv-blocks 6400 [--only c32] [--requests 64]    # AIPerf; results in build/aiperf/ours-dp<K>-<model>/<workload>/
    modal run -m modal_jobs.modal_dp_server --k 2 --model Qwen/Qwen3-30B-A3B --workload-name W1,W2,W6 --rates 1,2,2.5,3 \
        --max-batch-size 32 --num-kv-blocks 1088     # several workloads in one server start (configuration names must differ)
"""
import os
import re
import subprocess
import threading

import modal

from modal_jobs.aiperf_common import SERVER_LOG, WORKLOAD_TIMEOUT, run_configs, save, wait_ready, workload
from modal_jobs.modal_common import HF_HOME, WORKDIR, compile_module, hf_cache, image, run_script
from modal_jobs.modal_server_aiperf import tee

app = modal.App("final-dp-server", image=image)


def requests_per_engine():
    """Requests each engine core received, from its log lines ("[engine<e>] request ...", printed with --log-steps)."""
    counts = {}
    for match in re.finditer(r"^\[(engine\d+)\] request ", open(SERVER_LOG).read(), re.MULTILINE):
        counts[match[1]] = counts.get(match[1], 0) + 1
    return counts


@app.function(gpu="H200", timeout=WORKLOAD_TIMEOUT, volumes={HF_HOME: hf_cache})
def run(k, model, test, max_batch_size, num_kv_blocks, configs):
    lib = compile_module("model")
    command = ["python", "-m", "server.dp_launch", lib, model, "--dp", str(k), "--max-batch-size", str(max_batch_size),
               "--num-kv-blocks", str(num_kv_blocks), "--log-steps"]
    print(" ".join(command), flush=True)
    with open(SERVER_LOG, "w") as log:
        server = subprocess.Popen(command, cwd=WORKDIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  env=os.environ | {"PYTHONUNBUFFERED": "1"})
        threading.Thread(target=tee, args=(server.stdout, log), daemon=True).start()
        wait_ready(server)
        # Test H with pool size 0: the server's pool is large enough for every request of the test.
        results = run_script(["server.test_http", model, "0"]) if test else run_configs(model, configs)
        print(f"requests per engine core: {requests_per_engine()}", flush=True)
        server.terminate()
        server.wait()
    return results


@app.local_entrypoint()
def main(k: int = 1, model: str = "Qwen/Qwen3-0.6B", test: bool = False, workload_name: str = "smoke",
         max_batch_size: int = 4, num_kv_blocks: int = 256, only: str = "", requests: int = 0, repeat: int = 1, rates: str = ""):
    names = workload_name.split(",")
    configs = {} if test else {name: workload(name, rates, only, requests, repeat) for name in names}
    results = run.with_options(gpu=f"H200:{k}").remote(k, model, test, max_batch_size, num_kv_blocks, sum(configs.values(), []))
    if test:
        raise SystemExit(results)
    statuses = [save({c["name"]: results[c["name"]] for c in configs[name]}, f"ours-dp{k}-{model.split('/')[-1]}/{name}")
                for name in names if configs[name]]
    raise SystemExit(max(statuses))
