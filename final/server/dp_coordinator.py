"""DP coordinator of the data-parallel server: collects the load (waiting + running requests) that every engine core
reports when it changes, and publishes the list of all loads to the API servers at every report and at least once a
second (so that an API server that subscribes late still gets it). Nothing is published until every engine core has
reported once (its model is loaded).

With --waves (an MoE model over K > 1 GPUs, final Stage 9; the engine cores are expert-parallel ranks that must run their
forwards in lock step), it also runs vLLM's wave synchronization on the "waves" PUB socket:
  - NCCL setup: rank 0's engine core sends ("nccl_id", id); the coordinator publishes it every second until every engine
    core has reported (they create their communicator with it before loading the model);
  - waves: when no wave is running and some engine core reports a load > 0 (it received a request while idle), the
    coordinator starts wave n + 1: it publishes ("start", n + 1). Every engine core iterates in lock step from then on;
    each iteration starts with an all-reduce of a has-work flag, so all ranks learn at the same iteration that no rank has
    work and leave the wave together; rank 0 then sends ("done", n). On "done", if a load reported since is > 0 (a request
    that arrived while the wave ended), the coordinator starts the next wave at once. An engine core joins only waves
    newer than its last finished one, so a "start" received late is ignored.

Usage (started by server/dp_launch.py): python -m server.dp_coordinator <ipc directory> <K> [--waves]
"""
import sys

import zmq

from server.dp_ipc import socket


def main():
    directory = sys.argv[1]
    k = int(sys.argv[2])
    waves = "--waves" in sys.argv[3:]
    reports = socket(zmq.PULL, directory, "loads", bind=True)
    published = socket(zmq.PUB, directory, "published", bind=True)
    wave_socket = socket(zmq.PUB, directory, "waves", bind=True) if waves else None
    loads = [None] * k
    nccl_id = None
    wave = 0
    running = False
    while True:
        if reports.poll(1000):
            message = reports.recv_pyobj()
            if message[0] == "nccl_id":
                nccl_id = message[1]
            elif message[0] == "done":
                if message[1] == wave:
                    running = False
                    print(f"wave {wave} done", flush=True)
            else:
                engine, load = message
                if loads[engine] is None:
                    print(f"engine core {engine} ready", flush=True)
                loads[engine] = load
            if waves and not running and None not in loads and any(loads):
                wave += 1
                running = True
                print(f"wave {wave} starts (loads {loads})", flush=True)
                wave_socket.send_pyobj(("start", wave))
        if waves and nccl_id is not None and None in loads:
            wave_socket.send_pyobj(("nccl_id", nccl_id))
        if None not in loads:
            published.send_pyobj(loads)


if __name__ == "__main__":
    main()
