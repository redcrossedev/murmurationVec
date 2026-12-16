from typing import List

from .vectorizer_registry import VECTORIZER_REGISTRY


def build_vectors(texts: List[str], strategy):
    vectorizer = VECTORIZER_REGISTRY[strategy.provider]
    return vectorizer(texts, strategy)