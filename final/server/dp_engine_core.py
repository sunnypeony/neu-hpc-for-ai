"""Engine core of the data-parallel server: one process per GPU (dp_launch.py selects the GPU with CUDA_VISIBLE_DEVICES
before CUDA starts), running the model (server.Server, TP = 1: no separate GPU worker process) and the full mode's
continuous batching (server.Scheduler). It receives requests (API server, request id, prompt token ids, max_tokens,
ignore_eos) from every API server, runs Scheduler iterations, and sends every token to the API server of its request as
soon as the Scheduler emits it, as a (request id, token, finish_reason) event (a new request's first token right after its
prefill, before the decode step of the same iteration); it reports its load (waiting + running sequences) to
the coordinator whenever it changes (load 0 once the model is loaded: the ready signal).
An MoE model (Qwen3-30B-A3B) over K > 1 GPUs (final Stage 9): the engine cores are the data- and expert-parallel ranks.
Engine core e holds every non-expert weight and the experts [model_lib.ep_first_expert(e), ep_first_expert(e + 1)) (contiguous
ranges whose sizes differ by at most one; K = 1 to 8, final Stage 15); the MoE layers exchange tokens
with NCCL (kernels/moe_ep.cuh), so the ranks run the same forwards in lock step, in waves started by the coordinator
(server/dp_coordinator.py --waves). Every iteration of a wave is the same sequence on every rank:
  1. take the requests that arrived; admission (Scheduler.admit);
  2. an NCCL max all-reduce of (has work, prefill tokens, decode tokens), so all ranks learn the same three numbers;
     has work 0 on every rank ends the wave (rank 0 tells the coordinator);
  3. prefill forward if any rank prefills: this rank's admitted sequences, or an empty forward (only the MoE exchanges,
     model_lib.moe_idle) when it has none; the exchange buffers are sized from the largest token count;
  4. the same for the decode forward.
A rank never enters a collective the others skip: both forwards are skipped only when the all-reduced count is 0. Dense
models (and K = 1) keep the independent loop with no waves.

Usage (started by server/dp_launch.py): python -m server.dp_engine_core <ipc directory> <K> <index> <lib> <model>
    --max-batch-size 32 --num-kv-blocks 256 [--log-steps] [--rope-scaling '<json>']
"""
import argparse
import json
import time

import zmq

from server import model_lib
from server.dp_ipc import socket
from server.server import Scheduler, Sequence, Server, checkpoint_dir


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
    requests = socket(zmq.PULL, args.directory, f"engine{args.index}", bind=True)
    outputs = [socket(zmq.PUSH, args.directory, f"api{a}") for a in range(args.k)]
    reports = socket(zmq.PUSH, args.directory, "loads")
    config = json.loads((checkpoint_dir(args.model) / "config.json").read_text())
    ep = None
    if config.get("num_experts") and args.k > 1:
        # Expert parallelism: rank 0 creates the NCCL id, the coordinator publishes it, every rank joins.
        waves = socket(zmq.SUB, args.directory, "waves")
        waves.setsockopt(zmq.SUBSCRIBE, b"")
        lib = model_lib.load(args.lib)
        if args.index == 0:
            reports.send_pyobj(("nccl_id", model_lib.ep_unique_id(lib)))
        while True:
            message = waves.recv_pyobj()
            if message[0] == "nccl_id":
                break
        ep = model_lib.Ep(model_lib.ep_init(lib, message[1], args.k, args.index), args.k, args.index)
        print(f"NCCL rank {args.index} of {args.k}", flush=True)
    server = Server(args.lib, args.model, args.log_steps, args.num_kv_blocks, args.rope_scaling, ep)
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

    if ep is None:
        while True:
            report()
            if scheduler.idle():
                server.end_iterations()
                add(requests.recv_pyobj())
            while requests.poll(0):
                add(requests.recv_pyobj())
            report()
            scheduler.step()

    def forward(kind, tokens, run):
        """One forward of the wave: run() when this rank has tokens of its own, else the empty forward."""
        ep.tokens = tokens
        if run:
            run()
        else:
            began = time.perf_counter()
            model_lib.moe_idle(server.lib, server.config, server.weights, ep)
            if args.log_steps:
                print(f"step idle {kind} (exchanges only, up to {tokens} tokens per rank) time "
                      f"{(time.perf_counter() - began) * 1e3:.2f} ms", flush=True)

    poller = zmq.Poller()
    poller.register(requests, zmq.POLLIN)
    poller.register(waves, zmq.POLLIN)
    finished_wave = 0
    while True:
        report()
        wave = None
        for s, _ in poller.poll():
            message = s.recv_pyobj()
            if s is requests:
                add(message)
                report()
            elif message[0] == "start" and message[1] > finished_wave:
                wave = message[1]
        if wave is None:
            continue
        if args.log_steps:
            print(f"wave {wave} starts", flush=True)
        while True:
            while requests.poll(0):
                add(requests.recv_pyobj())
            server.begin_iteration()
            admitted = scheduler.admit()
            width = max((len(seq.prompt_ids) for seq in admitted), default=0)
            local = [int(bool(admitted or scheduler.running or scheduler.waiting)), len(admitted) * width,
                     len(scheduler.running) + len(admitted)]
            has_work, prefill_tokens, decode_tokens = model_lib.ep_allreduce_max(server.lib, ep, local)
            if not has_work:
                break
            if prefill_tokens:
                forward("prefill", prefill_tokens, (lambda: scheduler.prefill(admitted)) if admitted else None)
            if decode_tokens:
                forward("decode", decode_tokens, scheduler.decode if scheduler.running else None)
            report()
        finished_wave = wave
        server.end_iterations()
        if args.log_steps:
            print(f"wave {wave} ends", flush=True)
        if args.index == 0:
            reports.send_pyobj(("done", wave))


if __name__ == "__main__":
    main()
