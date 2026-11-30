"""Data-parallel server, the vLLM V1 process architecture on one node (docs/assignment/ figure 2) with TP = 1, DP = K:
2K + 2 processes, started and supervised by this launcher:
  - the HTTP load balancer on --port (server/dp_load_balancer.py), round-robin over the API servers;
  - K API servers on --port + 1 .. --port + K (server/dp_api_server.py);
  - one DP coordinator (server/dp_coordinator.py), collecting the engine cores' loads and publishing them to the API servers
    (and, for an MoE model with K > 1, distributing the NCCL id and starting the waves of the expert-parallel engine cores);
  - K engine cores (server/dp_engine_core.py), engine core e on GPU e (CUDA_VISIBLE_DEVICES=e), each with the model and
    the full mode's scheduler.
API servers and engine cores are connected by ZMQ in a full mesh, and both to the coordinator (server/dp_ipc.py). The
launcher waits until the load balancer's /health answers 200 and prints "ready"; on SIGTERM / SIGINT, or when any
process exits, it stops every process. Every line a process prints is printed with its name: [engine0], [api1], ...

Usage (from final/):
    python -m server.dp_launch build/libqwen3_model.so Qwen/Qwen3-4B --dp 2 --port 8000 --max-batch-size 32
        --num-kv-blocks 6400 [--log-steps] [--rope-scaling '<json>']
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

from server.server import checkpoint_dir


def prefix(name, lines):
    for line in lines:
        sys.stdout.write(f"[{name}] {line}")
        sys.stdout.flush()


def start(name, args, gpu=""):
    """Start python -m args with its output prefixed by name; gpu is its CUDA_VISIBLE_DEVICES ("" for no GPU)."""
    process = subprocess.Popen(["python", "-m"] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               env=os.environ | {"PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": gpu})
    threading.Thread(target=prefix, args=(name, process.stdout), daemon=True).start()
    return process


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/health") as response:
            return response.status == 200
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lib")
    parser.add_argument("model")
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--num-kv-blocks", type=int, default=256)
    parser.add_argument("--log-steps", action="store_true")
    parser.add_argument("--rope-scaling", default="")
    args = parser.parse_args()
    k = args.dp
    directory = tempfile.mkdtemp(prefix="dp-")
    engine_flags = ["--max-batch-size", str(args.max_batch_size), "--num-kv-blocks", str(args.num_kv_blocks)]
    engine_flags += (["--log-steps"] if args.log_steps else []) + (["--rope-scaling", args.rope_scaling] if args.rope_scaling else [])
    api_ports = [args.port + 1 + a for a in range(k)]
    # An MoE model over K > 1 GPUs: expert-parallel engine cores in lock step, waves through the coordinator (final Stage 9).
    moe = bool(json.loads((checkpoint_dir(args.model) / "config.json").read_text()).get("num_experts"))
    waves = ["--waves"] if moe and k > 1 else []
    processes = [start("coordinator", ["server.dp_coordinator", directory, str(k)] + waves)]
    processes += [start(f"engine{e}", ["server.dp_engine_core", directory, str(k), str(e), args.lib, args.model] + engine_flags,
                        gpu=str(e)) for e in range(k)]
    processes += [start(f"api{a}", ["server.dp_api_server", directory, str(k), str(a), args.model, "--port", str(api_ports[a]),
                                    "--num-kv-blocks", str(args.num_kv_blocks)]) for a in range(k)]
    processes += [start("lb", ["server.dp_load_balancer", "--port", str(args.port), "--api-ports", ",".join(map(str, api_ports))])]
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    status = 1
    try:
        while not healthy(args.port):
            if any(p.poll() is not None for p in processes):
                raise SystemExit("a process exited before the server was ready")
            time.sleep(2)
        print(f"ready: {len(processes)} processes (load balancer, {k} API servers, coordinator, {k} engine cores) on port "
              f"{args.port}", flush=True)
        while all(p.poll() is None for p in processes):
            time.sleep(1)
        print("a process exited; stopping", flush=True)
    except (SystemExit, KeyboardInterrupt) as stop:
        status = stop.code if isinstance(stop, SystemExit) else 0
    finally:
        for p in reversed(processes):
            p.terminate()
        for p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
    sys.exit(status)


if __name__ == "__main__":
    main()
