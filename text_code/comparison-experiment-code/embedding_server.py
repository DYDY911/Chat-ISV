# -*- coding: utf-8 -*-
"""Minimal OpenAI-compatible embedding endpoint for local BGE embeddings.

GraphRAG's embedding client only requires the OpenAI /v1/embeddings contract.
This server exposes the same BAAI/bge-small-en-v1.5 model used by the existing
Chat-ISV vector tier, avoiding a second embedding model in the comparison.
"""

import os
import threading

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from sentence_transformers import SentenceTransformer


MODEL_NAME = os.environ.get("BGE_MODEL_NAME", "BAAI/bge-small-en-v1.5")
PORT = int(os.environ.get("BGE_SERVER_PORT", "8765"))

app = FastAPI(title="Local BGE OpenAI-compatible embedding server")
model = SentenceTransformer(MODEL_NAME, device="cpu")
lock = threading.Lock()


class EmbeddingRequest(BaseModel):
    input: str | list[str]
    model: str | None = None
    encoding_format: str | None = None
    dimensions: int | None = None


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}],
    }


@app.post("/v1/embeddings")
def create_embeddings(request: EmbeddingRequest):
    texts = [request.input] if isinstance(request.input, str) else list(request.input)
    with lock:
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
    return {
        "object": "list",
        "model": request.model or MODEL_NAME,
        "data": [
            {
                "object": "embedding",
                "index": index,
                "embedding": vector.tolist(),
            }
            for index, vector in enumerate(vectors)
        ],
        "usage": {
            "prompt_tokens": sum(len(text.split()) for text in texts),
            "total_tokens": sum(len(text.split()) for text in texts),
        },
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
