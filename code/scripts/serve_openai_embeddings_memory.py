"""Serve a local SentenceTransformer via an OpenAI-compatible embeddings API.

Example:
    .venv-letta/bin/python scripts/serve_openai_embeddings.py \
        --model /raid5/zhiyangli/model/all-MiniLM-L6-v2 \
        --host 127.0.0.1 \
        --port 7999
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str | None = None
    encoding_format: str | None = None


class EmbeddingServer:
    def __init__(self, model_name_or_path: str, device: str | None = None):
        self.model_name_or_path = model_name_or_path
        self.model = SentenceTransformer(model_name_or_path, device=device)

    def encode(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=False)
        return embeddings.astype(float).tolist()


def _input_texts(value: str | list[str]) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise HTTPException(status_code=400, detail="input must be a string or list of strings")


def build_app(server: EmbeddingServer) -> FastAPI:
    app = FastAPI(title="Local OpenAI-Compatible Embeddings")
    started_at = time.time()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": server.model_name_or_path,
            "uptime_s": time.time() - started_at,
        }

    @app.post("/v1/embeddings")
    def embeddings(request: EmbeddingRequest) -> dict[str, Any]:
        texts = _input_texts(request.input)
        vectors = server.encode(texts)
        model_name = request.model or server.model_name_or_path
        return {
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "embedding": vector,
                    "index": index,
                }
                for index, vector in enumerate(vectors)
            ],
            "model": model_name,
            "usage": {
                "prompt_tokens": 0,
                "total_tokens": 0,
            },
        }

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="SentenceTransformer model name or local path.")
    parser.add_argument("--device", default=None, help="Optional torch device, e.g. cuda:0 or cpu.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", type=int, default=7999, help="Port to bind.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = EmbeddingServer(args.model, device=args.device)
    app = build_app(server)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
