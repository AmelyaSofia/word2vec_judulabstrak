import numpy as np
from gensim.models import Word2Vec

from preprocessing.preprocessing import preprocess_text


def preprocess_all_documents(documents):
    return {doc_id: preprocess_text(text) for doc_id, text in documents.items()}


def train_word2vec(tokenized_documents, vector_size=100, window=5, min_count=2):
    sentences = [tokens for tokens in tokenized_documents.values() if tokens]
    if not sentences:
        raise ValueError("No valid tokenized documents found for Word2Vec training.")

    return Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=1,
    )


def document_vector(model, tokens):
    valid_vectors = [model.wv[token] for token in tokens if token in model.wv]

    if not valid_vectors:
        return np.zeros(model.vector_size, dtype=float)

    return np.mean(valid_vectors, axis=0)


def build_document_vectors(model, tokenized_documents):
    return {
        doc_id: document_vector(model, tokens)
        for doc_id, tokens in tokenized_documents.items()
    }


def cosine_similarity(vector_a, vector_b):
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    similarity = np.dot(vector_a, vector_b) / (norm_a * norm_b)
    return float(similarity)
