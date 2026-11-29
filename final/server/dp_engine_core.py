"""Engine core of the data-parallel server: one process per GPU (dp_launch.py selects the GPU with CUDA_VISIBLE_DEVICES
before CUDA starts), running the model (server.Server, TP = 1: no separate GPU worker process) and the full mode's
continuous batching (server.Scheduler). It receives requests (API server, request id, prompt token ids, max_tokens,
ignore_eos) from every API server, runs Scheduler iterations, and sends every token to the API server of its request as
soon as the Scheduler emits it, as a (request id, token, finish_reason) event (a new request's first token right after its
prefill, before the decode step of the same iteration); it reports its load (waiting + running sequences) to
the coordinator whenever it changes (load 0 once the model is loaded: the ready signal).

Usage (started by server/dp_launch.py): python -m server.dp_engine_core <ipc directory> <K> <index> <lib> <model>
    --max-batch-size 32 --num-kv-blocks 256 [--log-steps] [--rope-scaling '<json>']
"""
import argparse
import json

import zmq

from server.dp_ipc import socket
from server.server import Scheduler, Sequence, Server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("k", type=int)
    parser.add_argument("index", type=int)
    parser.add_argument("lib")
    parser.add_argument("model")
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--num-kv-blocks", type=int, default=256)
    parser.add_argument("--log-steps", action="store_true")
    parser.add_argument("--rope-scaling", type=json.loads, default=None)
    args = parser.parse_args()
    server = Server(args.lib, args.model, args.log_steps, args.num_kv_blocks, args.rope_scaling)
    requests = socket(zmq.PULL, args.directory, f"engine{args.index}", bind=True)
    outputs = [socket(zmq.PUSH, args.directory, f"api{a}") for a in range(args.k)]
    reports = socket(zmq.PUSH, args.directory, "loads")
    scheduler = Scheduler(server, args.max_batch_size)
    reported = None

    def add(message):
        api, request_id, prompt_ids, max_tokens, ignore_eos = message
        if args.log_steps:
            print(f"request {request_id} from api server {api}, {len(prompt_ids)} prompt tokens", flush=True)

        def emit(token, finish_reason):
            outputs[api].send_pyobj((request_id, token, finish_reason))

        scheduler.add(Sequence(prompt_ids, max_tokens, ignore_eos, emit))

    def report():
        nonlocal reported
        load = len(scheduler.waiting) + len(scheduler.running)
        if load != reported:
            reports.send_pyobj((args.index, load))
            reported = load

    while True:
        report()
        if scheduler.idle():
            server.end_iterations()
            add(requests.recv_pyobj())
        while requests.poll(0):
            add(requests.recv_pyobj())
        report()
        scheduler.step()


if __name__ == "__main__":
    main()
