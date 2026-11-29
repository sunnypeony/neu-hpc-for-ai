"""HTTP load balancer of the data-parallel server: one port in front of the K API servers. POST /v1/completions goes
round-robin to the API servers, and each response (streamed or not, status code and content type) is passed through
unchanged as it arrives; GET /health answers 200 when every API server does, 503 otherwise.

Usage (started by server/dp_launch.py): python -m server.dp_load_balancer --port 8000 --api-ports 8001,8002
"""
import argparse
import itertools

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask


def create_app(ports):
    app = FastAPI()
    client = httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=None, max_keepalive_connections=None))
    turn = itertools.cycle(ports)

    @app.get("/health")
    async def health():
        try:
            for port in ports:
                (await client.get(f"http://localhost:{port}/health")).raise_for_status()
        except httpx.HTTPError:
            return Response(status_code=503)
        return {"status": "ok"}

    @app.post("/v1/completions")
    async def completions(request: Request):
        upstream = client.build_request("POST", f"http://localhost:{next(turn)}/v1/completions", content=await request.body(),
                                        headers={"content-type": "application/json"})
        response = await client.send(upstream, stream=True)
        return StreamingResponse(response.aiter_raw(), status_code=response.status_code,
                                 media_type=response.headers.get("content-type"), background=BackgroundTask(response.aclose))

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-ports", required=True)
    args = parser.parse_args()
    uvicorn.run(create_app([int(p) for p in args.api_ports.split(",")]), host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
