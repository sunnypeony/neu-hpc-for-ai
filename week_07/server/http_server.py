"""OpenAI-compatible HTTP server around server.Server: GET /health and POST /v1/completions (stream or not).

Mode baseline (the week_04_05 behaviour, static batches): when the engine is idle it takes up to --max-batch-size waiting
requests, generates them with Server.generate_ids (left padding + attention mask, a full forward over the whole sequence
at every step) until every request of the batch has finished, and pushes each new token to its request after every step.
Requests that arrive while a batch runs wait for the next batch. Generation is always greedy.

Usage (from week_07/):
    python -m server.http_server build/libqwen3_model.so Qwen/Qwen3-0.6B --mode baseline --max-batch-size 4 --port 8000
"""
import argparse
import asyncio
import json
import queue
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

from server.server import Server


class Request:
    """One completion request: its inputs, and the queue (on the event loop) that receives its events from the engine:
    ("token", id) for every generated token, then ("end", finish_reason)."""

    def __init__(self, prompt, max_tokens, ignore_eos, loop):
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.ignore_eos = ignore_eos
        self.loop = loop
        self.events = asyncio.Queue()

    def send(self, *event):
        self.loop.call_soon_threadsafe(self.events.put_nowait, event)


def run_baseline(server, waiting, max_batch_size):
    """Engine thread of the baseline mode: one static batch at a time."""
    while True:
        batch = [waiting.get()]
        while len(batch) < max_batch_size and not waiting.empty():
            batch.append(waiting.get())
        input_ids, attention_mask = server.encode([r.prompt for r in batch])

        def on_step(tokens, active, finished):
            for row, request in enumerate(batch):
                if active[row]:
                    request.send("token", int(tokens[row]))
                    if finished[row]:
                        stopped = int(tokens[row]) in server.eos_token_ids and not request.ignore_eos
                        request.send("end", "stop" if stopped else "length")

        server.generate_ids(input_ids, attention_mask, [r.max_tokens for r in batch], server.eos_token_ids,
                            [r.ignore_eos for r in batch], on_step)


class TextStream:
    """Incremental decoding: the concatenation of every piece returned equals tokenizer.decode(all tokens) (special
    tokens skipped). Text that ends in an incomplete multi-byte character (U+FFFD) is held back until it is complete."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.tokens = []
        self.sent = 0

    def text(self):
        return self.tokenizer.decode(self.tokens, skip_special_tokens=True)

    def add(self, token):
        self.tokens.append(token)
        text = self.text()
        if text.endswith("�"):
            return ""
        return self.flush(text)

    def flush(self, text=None):
        text = self.text() if text is None else text
        piece = text[self.sent:]
        self.sent = len(text)
        return piece


def create_app(server, waiting, model_name):
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/completions")
    async def completions(body: dict):
        request = Request(body["prompt"], body.get("max_tokens", 16), body.get("ignore_eos", False), asyncio.get_running_loop())
        prompt_tokens = len(server.tokenizer.encode(request.prompt))
        waiting.put(request)
        completion_id = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def chunk(text, finish_reason, usage=None, token_ids=None):
            choice = {"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}
            if token_ids is not None:
                choice["token_ids"] = token_ids
            out = {"id": completion_id, "object": "text_completion", "created": created, "model": model_name,
                   "choices": [choice] if text is not None else []}
            if usage:
                out["usage"] = usage
            return out

        def usage(stream):
            n = len(stream.tokens)
            return {"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n}

        stream = TextStream(server.tokenizer)
        return_ids = body.get("return_token_ids", False)

        if not body.get("stream", False):
            while (event := await request.events.get())[0] == "token":
                stream.tokens.append(event[1])
            return JSONResponse(chunk(stream.text(), event[1], usage(stream), stream.tokens if return_ids else None))

        include_usage = (body.get("stream_options") or {}).get("include_usage", False)

        async def sse():
            while (event := await request.events.get())[0] == "token":
                piece = stream.add(event[1])
                if piece:
                    yield f"data: {json.dumps(chunk(piece, None))}\n\n"
            yield f"data: {json.dumps(chunk(stream.flush(), event[1], token_ids=stream.tokens if return_ids else None))}\n\n"
            if include_usage:
                yield f"data: {json.dumps(chunk(None, None, usage(stream)))}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lib")
    parser.add_argument("model")
    parser.add_argument("--mode", choices=["baseline"], default="baseline")
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    # The model is loaded before the port opens, so /health answers only once it is ready.
    server = Server(args.lib, args.model)
    waiting = queue.Queue()
    threading.Thread(target=run_baseline, args=(server, waiting, args.max_batch_size), daemon=True).start()
    uvicorn.run(create_app(server, waiting, args.model), host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
