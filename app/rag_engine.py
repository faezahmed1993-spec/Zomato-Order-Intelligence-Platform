
import json
import re
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity

from guardrails.input_guard import check_input
from guardrails.output_guard import sanitise

with open("data/help_center.json", encoding="utf-8") as f:
    documents = json.load(f)

texts = [doc["text"] for doc in documents]
doc_ids = [doc["doc_id"] for doc in documents]

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts, normalize_embeddings=True)

def tokenize(text):
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

bm25 = BM25Okapi([tokenize(text) for text in texts])

REFUSAL = "I don't have information about that. Please contact support."

def answer_question(question, threshold=0.40):
    guard = check_input(question)

    if not guard["allowed"]:
        return {
            "answer": REFUSAL,
            "refused": True,
            "sources": [],
            "guardrail": guard
        }

    # Direct policy ID lookup
    for i, doc_id in enumerate(doc_ids):
        if doc_id.lower() in question.lower():
            return {
                "answer": sanitise(texts[i]),
                "refused": False,
                "sources": [doc_id],
                "similarity_score": 1.0,
                "guardrail": guard
            }

    query_embedding = model.encode(
        [question], normalize_embeddings=True
    )

    dense_scores = cosine_similarity(
        query_embedding, embeddings
    )[0]

    keyword_scores = bm25.get_scores(tokenize(question))

    dense_ranks = np.argsort(np.argsort(-dense_scores))
    keyword_ranks = np.argsort(np.argsort(-keyword_scores))

    # Reciprocal Rank Fusion
    rrf_scores = (
        1 / (60 + dense_ranks + 1)
        + 1 / (60 + keyword_ranks + 1)
    )

    best_index = int(np.argmax(rrf_scores))
    best_score = float(rrf_scores[best_index])

    # Reject weak matches using semantic similarity
    if dense_scores[best_index] < threshold:
        return {
            "answer": REFUSAL,
            "refused": True,
            "sources": [],
            "similarity_score": float(dense_scores[best_index]),
            "guardrail": guard
        }

    return {
        "answer": sanitise(texts[best_index]),
        "refused": False,
        "sources": [doc_ids[best_index]],
        "similarity_score": best_score,
        "dense_score": float(dense_scores[best_index]),
        "guardrail": guard
    }
