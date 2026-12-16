import hashlib
import json
from pathlib import Path


def load_corpus_by_id(corpus_id: str, base_path: Path):
    path = base_path / f"{corpus_id}.json"

    if not path.exists():
        raise FileNotFoundError

    return json.loads(path.read_text())


def compute_vector_id(corpus_id: str, strategy) -> str:
    fingerprint = f"{corpus_id}|{strategy.json()}"
    return hashlib.sha256(fingerprint.encode()).hexdigest()[:16]