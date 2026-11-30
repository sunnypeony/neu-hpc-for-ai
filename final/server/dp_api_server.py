"""API server of the data-parallel server: the OpenAI-compatible app of server/http_server.py (create_app: GET /health,
POST /v1/completions streaming or not, detokenized with its TextStream) with the engine thread replaced by ZMQ. A new
request is tokenized and sent to the engine core with the lowest load (the coordinator's latest list, plus the requests
this server has sent since; ties broken round-robin, final Stage 9); a receiver thread passes the token events of this server's requests to them and keeps the
coordinator's loads. The port opens once the coordinator has published the loads (every engine core's model is loaded).

Usage (started by server/dp_launch.py): python -m server.dp_api_server <ipc directory> <K> <index> <model> --port 8001
    [--num-kv-blocks 256]
"""
import argparse
import threading
import time
from types import SimpleNamespace

import uvicorn
import zmq
from transformers import AutoTokenizer

from server.dp_ipc import socket
from server.http_server import create_app
from server.server import checkpoint_dir


class Engines:
    """The `waiting` queue of create_app: put(request) sends the request to an engine core."""

    def __init__(self, directory, k, index, tokenizer):
        self.index = index
        self.tokenizer = tokenizer
        self.sockets = [socket(zmq.PUSH, directory, f"engine{e}") for e in range(k)]
        self.loads = None
        self.requests = {}
        self.count = 0
        self.next = index % k
        threading.Thread(target=self.receive, args=(directory,), daemon=True).start()

    def put(self, request):
        loads = self.loads
        k = len(loads)
        # The least loaded engine core; among equal loads the first at or after self.next (round-robin).
        engine = min(range(k), key=lambda e: (loads[e], (e - self.next) % k))
        self.next = (engine + 1) % k
        # Counted until the coordinator's next list includes it.
        loads[engine] += 1
        request_id = self.count
        self.count += 1
        self.requests[request_id] = request
        self.sockets[engine].send_pyobj((self.index, request_id, self.tokenizer.encode(request.prompt), request.max_tokens,
                                         request.ignore_eos))

    def receive(self, directory):
        events = socket(zmq.PULL, directory, f"api{self.index}", bind=True)
        published = socket(zmq.SUB, directory, "published")
        published.setsockopt(zmq.SUBSCRIBE, b"")
        poller = zmq.Poller()
        poller.register(events, zmq.POLLIN)
        poller.register(published, zmq.POLLIN)
        while True:
            for s, _ in poller.poll():
                if s is published:
                    self.loads = published.recv_pyobj()
                    continue
                request_id, token, finish_reason = events.recv_pyobj()
                request = self.requests[request_id]
                request.send("token", token)
                if finish_reason:
                    request.send("end", finish_reason)
                    del self.requests[request_id]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("k", type=int)
    parser.add_argument("index", type=int)
    parser.add_argument("model")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--num-kv-blocks", type=int, default=256)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir(args.model), padding_side="left")
    engines = Engines(args.directory, args.k, args.index, tokenizer)
    while engines.loads is None:
        time.sleep(0.5)
    # create_app reads only the tokenizer and the pool size (requests larger than the pool get HTTP 400).
    server = SimpleNamespace(tokenizer=tokenizer, kv_blocks=SimpleNamespace(num_blocks=args.num_kv_blocks))
    uvicorn.run(create_app(server, engines, args.model), host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
