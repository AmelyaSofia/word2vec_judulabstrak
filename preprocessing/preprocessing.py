import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


def _ensure_nltk_resources():
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("corpora/stopwords", "stopwords"),
    ]

    for resource_path, resource_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource_name, quiet=True)

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        try:
            nltk.download("punkt_tab", quiet=True)
        except Exception:
            pass


_ensure_nltk_resources()
STOP_WORDS = set(stopwords.words("english"))


def preprocess_text(text):
    text = str(text).lower()
    tokens = word_tokenize(text)
    filtered_tokens = [
        token for token in tokens if token.isalpha() and token not in STOP_WORDS
    ]
    return filtered_tokens
