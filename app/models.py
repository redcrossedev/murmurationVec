from pydantic import BaseModel, Field

class VectorizationStrategy(BaseModel):
    provider: str            # "sklearn", "huggingface", "openai", "custom"
    model_name: str          # e.g. "all-MiniLM-L6-v2"
    pooling: str | None      # "mean", "cls", etc.
    normalize: bool = False
    chunking: dict | None    # optional re-chunking rules
    params: dict = {}        # model-specific params

class VectorizationRequest(BaseModel):
    corpus_id: str
    strategy: VectorizationStrategy
    persist: bool = True

class VectorizationMetadata(BaseModel):
    vector_id: str
    corpus_id: str
    strategy: VectorizationStrategy

    created_at: str
    num_vectors: int
    embedding_dim: int

    # lineage tracking
    corpus_metadata: dict

class VectorizationStrategy(BaseModel):
    provider: str            # "sklearn", "huggingface", "openai", "custom"
    model_name: str          # e.g. "all-MiniLM-L6-v2"
    pooling: str | None      # "mean", "cls", etc.
    normalize: bool = False
    chunking: dict | None    # optional re-chunking rules
    params: dict = {}        # model-specific params