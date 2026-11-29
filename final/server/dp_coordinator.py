"""DP coordinator of the data-parallel server: collects the load (waiting + running requests) that every engine core
reports when it changes, and publishes the list of all loads to the API servers at every report and at least once a
second (so that an API server that subscribes late still gets it). Nothing is published until every engine core has
reported once (its model is loaded). The MoE wave synchronization of vLLM's coordinator is not here (final Stage 9).

Usage (started by server/dp_launch.py): python -m server.dp_coordinator <ipc directory> <K>
"""
import sys

import zmq

from server.dp_ipc import socket


def main():
    directory = sys.argv[1]
    k = int(sys.argv[2])
    reports = socket(zmq.PULL, directory, "loads", bind=True)
    published = socket(zmq.PUB, directory, "published", bind=True)
    loads = [None] * k
    while True:
        if reports.poll(1000):
            engine, load = reports.recv_pyobj()
            if loads[engine] is None:
                print(f"engine core {engine} ready", flush=True)
            loads[engine] = load
        if None not in loads:
            published.send_pyobj(loads)


if __name__ == "__main__":
    main()
