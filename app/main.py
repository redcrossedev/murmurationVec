from fastapi import FastAPI, HTTPException
import logging
from pathlib import Path
import json
import os
from datetime import datetime
from typing import List

from .logging import setup_logging
from .models import VectorizationRequest, VectorizationMetadata
from .services.vector_service import build_vectors
from .services.utils import load_corpus_by_id, compute_vector_id

setup_logging()
logger = logging.getLogger("vectorizations")

app = FastAPI(
    title="Murmurations Vectorizor",
    version="0.1.0",
)

# --- Paths (env-driven) ---
VECTOR_STORE_DIR = Path(os.getenv("VECTOR_STORE_DIR", "/data/vectors"))
CORPUS_GENERATED_DIR = Path(os.getenv("CORPUS_GENERATED_DIR", "/data/generated"))


# ---------- STARTUP ----------

@app.on_event("startup")
def startup():
    logger.info("Starting vectorizations service")

    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Vector store directory: {VECTOR_STORE_DIR}")


# ---------- LIST VECTORS ----------

@app.get("/vectors")
def get_vectors():
    vectors = []

    for file in VECTOR_STORE_DIR.glob("*.json"):
        try:
            data = json.loads(file.read_text())
            vectors.append(data.get("metadata", {}))
        except Exception as e:
            logger.warning(f"Failed to read vector file {file}: {e}")

    return vectors


# ---------- GET METADATA ----------

@app.get("/vectors/{vector_id}")
def get_vector_metadata(vector_id: str):
    path = VECTOR_STORE_DIR / f"{vector_id}.json"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Vector not found")

    data = json.loads(path.read_text())
    return data.get("metadata")


# ---------- LOAD VECTOR DATA ----------

@app.get("/vectors/{vector_id}/data")
def load_vectors(vector_id: str):
    path = VECTOR_STORE_DIR / f"{vector_id}.json"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Vector not found")

    data = json.loads(path.read_text())
    return data.get("vectors")


# ---------- BUILD VECTORS ----------

@app.post("/vectors/build")
def build_vectorizer(request: VectorizationRequest):

    logger.info("Vectorization request received")

    # --- Validate input ---
    if not request.corpus_id and not request.corpus:
        raise HTTPException(
            status_code=400,
            detail="Must provide corpus_id or corpus"
        )

    if request.corpus_id and request.corpus:
        raise HTTPException(
            status_code=400,
            detail="Provide only one of corpus_id or corpus"
        )

    # --- Load corpus ---
    try:
        if request.corpus:
            corpus = request.corpus
            corpus_id = "inline"
        else:
            corpus = load_corpus_by_id(
                request.corpus_id,
                CORPUS_GENERATED_DIR
            )
            corpus_id = request.corpus_id

    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Corpus not found")

    # --- Compute vector ID ---
    vector_id = compute_vector_id(corpus_id, request.strategy)

    output_path = VECTOR_STORE_DIR / f"{vector_id}.json"

    # --- Avoid recompute if exists ---
    if output_path.exists():
        logger.info(f"Vector already exists: {vector_id}")
        return {
            "vector_id": vector_id,
            "status": "exists"
        }

    # --- Extract texts ---
    texts = corpus.get("corpus", [])

    # --- Build vectors ---
    try:
        vectors = build_vectors(texts, request.strategy)
    except Exception as e:
        logger.error(f"Vectorization failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    # --- Metadata ---
    metadata = VectorizationMetadata(
        vector_id=vector_id,
        corpus_id=corpus_id,
        strategy=request.strategy,
        created_at=str(datetime.utcnow()),
        num_vectors=len(vectors),
        embedding_dim=len(vectors[0]) if vectors else 0,
        corpus_metadata=corpus.get("metadata", {})
    )

    # --- Persist ---
    if request.persist:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "metadata": metadata.dict(),
                    "vectors": vectors,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        logger.info(f"Vectors stored: {output_path}")

    return {
        "vector_id": vector_id,
        "status": "created",
        "num_vectors": len(vectors)
    }


# ---------- BUILD INDEX (STUB) ----------

@app.post("/vectors/{vector_id}/index")
def index_vectorizer(vector_id: str):
    path = VECTOR_STORE_DIR / f"{vector_id}.json"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Vector not found")

    # Placeholder for FAISS / Annoy / etc.
    logger.info(f"Index build requested for {vector_id}")

    return {
        "vector_id": vector_id,
        "status": "indexing_not_implemented"
    }