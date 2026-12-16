from typing import Callable, Dict
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from gensim.models import Word2Vec
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch



VECTORIZER_REGISTRY: Dict[str, Callable] = {}

def register_vectorizer(name):
    def wrapper(fn):
        VECTORIZER_REGISTRY[name] = fn
        return fn
    return wrapper


@register_vectorizer("tfidf")
def tfidf_vectorizer(texts, strategy):
    params = strategy.params or {}

    vectorizer = TfidfVectorizer(
        max_features=params.get("max_features"),
        ngram_range=params.get("ngram_range", (1, 1)),
        stop_words=params.get("stop_words"),
    )

    matrix = vectorizer.fit_transform(texts)

    return matrix.toarray()


@register_vectorizer("sentence_transformer")
def sentence_transformer_vectorizer(texts, strategy):
    model_name = strategy.model_name or "all-MiniLM-L6-v2"

    model = SentenceTransformer(model_name)

    return model.encode(
        texts,
        batch_size=strategy.params.get("batch_size", 32),
        normalize_embeddings=strategy.params.get("normalize", False),
        show_progress_bar=True,
    ).tolist()


@register_vectorizer("bow")
def bow_vectorizer(texts, strategy):
    params = strategy.params or {}

    vectorizer = CountVectorizer(
        max_features=params.get("max_features"),
        ngram_range=params.get("ngram_range", (1, 1)),
        stop_words=params.get("stop_words"),
    )

    matrix = vectorizer.fit_transform(texts)

    return matrix.toarray()


@register_vectorizer("ngrams")
def ngram_vectorizer(texts, strategy):
    params = strategy.params or {}

    vectorizer = CountVectorizer(
        ngram_range=params.get("ngram_range", (2, 3))
    )

    matrix = vectorizer.fit_transform(texts)
    return matrix.toarray()


@register_vectorizer("bert")
def bert_vectorizer(texts, strategy):
    model_name = strategy.model_name or "bert-base-uncased"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    embeddings = []

    for text in texts:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=strategy.params.get("max_length", 512)
        )

        with torch.no_grad():
            outputs = model(**inputs)

        # CLS token
        cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
        embeddings.append(cls_embedding.tolist())

    return embeddings


def load_glove(path):
    embeddings = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            word = parts[0]
            vector = np.array(parts[1:], dtype=float)
            embeddings[word] = vector
    return embeddings


@register_vectorizer("glove")
def glove_vectorizer(texts, strategy):
    glove_path = strategy.params.get("path")

    if not glove_path:
        raise ValueError("GloVe path required")

    embeddings = load_glove(glove_path)

    results = []

    for text in texts:
        words = text.split()
        vectors = [embeddings[w] for w in words if w in embeddings]

        if vectors:
            results.append(np.mean(vectors, axis=0).tolist())
        else:
            results.append([0.0] * 50)  # fallback dim

    return results


@register_vectorizer("word2vec")
def word2vec_vectorizer(texts, strategy):
    tokenized = [t.split() for t in texts]

    model = Word2Vec(
        sentences=tokenized,
        vector_size=strategy.params.get("vector_size", 100),
        window=strategy.params.get("window", 5),
        min_count=strategy.params.get("min_count", 1),
    )

    vectors = []

    for words in tokenized:
        word_vecs = [model.wv[w] for w in words if w in model.wv]

        if word_vecs:
            vectors.append(sum(word_vecs) / len(word_vecs))
        else:
            vectors.append([0.0] * model.vector_size)

    return [v.tolist() for v in vectors]

