from pathlib import Path

import pandas as pd


def load_document_records(csv_path, limit=50):
    dataset_path = Path(csv_path)
    dataframe = pd.read_csv(dataset_path).head(limit)

    required_columns = {"titles", "summaries"}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing_text}")

    records = {}

    for index, row in dataframe[["titles", "summaries"]].fillna("").iterrows():
        title = str(row["titles"]).strip()
        summary = str(row["summaries"]).strip()
        combined_text = f"{title} {summary}".strip()
        records[f"doc_{index + 1}"] = {
            "title": title or f"Untitled Document {index + 1}",
            "summary": summary or "Ringkasan tidak tersedia.",
            "text": combined_text,
        }

    return records


def load_documents_from_csv(csv_path, limit=50):
    """
    Load dataset CSV and return documents as:
    {
        "doc_1": "title summary",
        "doc_2": "title summary"
    }
    """
    records = load_document_records(csv_path, limit=limit)
    return {doc_id: data["text"] for doc_id, data in records.items()}
