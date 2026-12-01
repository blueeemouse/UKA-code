"""Serve a SentenceTransformer through an OpenAI-compatible embeddings API."""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List, Optional, Union

import numpy as np
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer


class EmbeddingRequest(BaseModel):
    input: Union[str, List[str]]
    model: Optional[str] = None
    encoding_format: Optional[str] = None


def _as_inputs(value: Union[str, List[str]]) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def create_app(model_path: str, device: Optional[str] = None) -> FastAPI:
    app = FastAPI()
    model = SentenceTransformer(model_path, device=device)
    model_id = model_path

    @app.get("/v1/models")
    def models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": model_id, "object": "model", "created": int(time.time())}],
        }

    @app.post("/v1/embeddings")
    def embeddings(request: EmbeddingRequest) -> Dict[str, Any]:
        inputs = _as_inputs(request.input)
        vectors = model.encode(inputs, normalize_embeddings=True, show_progress_bar=False)
        vectors = np.asarray(vectors, dtype=np.float32)
        vectors = np.nan_to_num(vectors, nan=0.0, posinf=0.0, neginf=0.0)
        data = [
            {"object": "embedding", "index": i, "embedding": vector.astype(float).tolist()}
            for i, vector in enumerate(vectors)
        ]
        token_count = sum(len(text.split()) for text in inputs)
        return {
            "object": "list",
            "data": data,
            "model": request.model or model_id,
            "usage": {"prompt_tokens": token_count, "total_tokens": token_count},
        }

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/raid5/zhiyangli/model/all-MiniLM-L6-v2")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args.model, device=args.device)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
