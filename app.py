from pathlib import Path
import re

from flask import Flask, jsonify, render_template, request

from extraction import (
    build_document_vectors,
    cosine_similarity,
    document_vector,
    preprocess_all_documents,
    train_word2vec,
)
from preprocessing.loader import load_document_records
from preprocessing.preprocessing import preprocess_text


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "docs" / "arxiv_data.csv"

document_records = load_document_records(DATASET_PATH, limit=200)
documents = {doc_id: data["text"] for doc_id, data in document_records.items()}
preprocessed_documents = preprocess_all_documents(documents)
model = train_word2vec(preprocessed_documents, min_count=1)
document_vectors = build_document_vectors(model, preprocessed_documents)


def get_most_similar_example(model_instance, word="data"):
    if word not in model_instance.wv:
        return f"Kata '{word}' tidak ada di vocabulary model."

    similar_words = model_instance.wv.most_similar(word)
    formatted = ", ".join(
        f"{similar_word} ({score:.4f})" for similar_word, score in similar_words[:5]
    )
    return formatted


MOST_SIMILAR_EXAMPLE = get_most_similar_example(model, "data")


def highlight_text(text, terms):
    if not text or not terms:
        return text

    pattern = re.compile(
        r"\b(" + "|".join(re.escape(term) for term in sorted(set(terms), key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    return pattern.sub(r"<mark>\1</mark>", text)


def build_result_items(similarities_by_doc, in_vocab_tokens):
    results = []

    for doc_id, record in document_records.items():
        doc_tokens = preprocessed_documents.get(doc_id, [])
        matched_terms = [token for token in in_vocab_tokens if token in doc_tokens]
        if not matched_terms:
            continue

        summary = record["summary"]
        preview = summary[:240] + "..." if len(summary) > 240 else summary
        similarity = similarities_by_doc.get(doc_id, 0.0)

        results.append(
            {
                "document_id": doc_id,
                "title": record["title"],
                "title_highlighted": highlight_text(record["title"], matched_terms),
                "summary": summary,
                "summary_highlighted": highlight_text(summary, matched_terms),
                "preview_highlighted": highlight_text(preview, matched_terms),
                "matched_terms": matched_terms,
                "similarity": round(similarity, 6),
            }
        )

    return results


def search_documents(query):
    cleaned_query = query.strip()
    tokens = preprocess_text(cleaned_query)
    in_vocab_tokens = [token for token in tokens if token in model.wv]

    if not cleaned_query:
        query_status = "Ketik query untuk mulai mencari."
        return {
            "query": "",
            "tokens": [],
            "query_status": query_status,
            "results": [],
            "result_count": 0,
        }

    if not tokens:
        query_status = "Query tidak memiliki token yang valid setelah preprocessing."
    elif not in_vocab_tokens:
        query_status = "Semua token query tidak ada di vocabulary model."
    else:
        query_status = f"Token yang dipakai model: {', '.join(in_vocab_tokens)}"

    query_vector = document_vector(model, tokens)
    similarities_by_doc = {
        doc_id: cosine_similarity(query_vector, doc_vector)
        for doc_id, doc_vector in document_vectors.items()
    }
    results = build_result_items(similarities_by_doc, in_vocab_tokens)
    results.sort(key=lambda x: x["similarity"], reverse=True)

    return {
        "query": cleaned_query,
        "tokens": tokens,
        "query_status": query_status,
        "results": results,
        "result_count": len(results),
    }


@app.route("/", methods=["GET"])
def index():
    initial_state = search_documents("")

    return render_template(
        "index.html",
        query=initial_state["query"],
        tokens=initial_state["tokens"],
        results=initial_state["results"],
        similar_example=MOST_SIMILAR_EXAMPLE,
        query_status=initial_state["query_status"],
        result_count=initial_state["result_count"],
    )


@app.route("/search", methods=["GET"])
def search():
    query = request.args.get("query", "")
    return jsonify(search_documents(query))


if __name__ == "__main__":
    app.run(debug=True)
