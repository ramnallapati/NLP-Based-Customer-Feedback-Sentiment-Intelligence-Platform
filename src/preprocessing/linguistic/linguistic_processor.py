
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class LinguisticProcessor:
    """Performs linguistic processing on tokenized feedback."""

    NEGATION_WORDS = {
        "not",
        "no",
        "nor",
        "never",
        "neither",
        "none",
        "nothing",
        "nowhere",
        "cannot",
        "without",
        "hardly",
        "barely",
        "scarcely",
    }

    # A compact baseline list. This is intentionally conservative.
    STOPWORDS = {
        "a", "an", "the", "and", "or", "but",
        "if", "while", "of", "at", "by", "for",
        "with", "about", "against", "between",
        "into", "through", "during", "before",
        "after", "above", "below", "to", "from",
        "up", "down", "in", "out", "on", "off",
        "over", "under", "again", "further",
        "then", "once", "here", "there", "when",
        "where", "why", "how", "all", "any",
        "both", "each", "few", "more", "most",
        "other", "some", "such", "only", "own",
        "same", "so", "than", "too", "very",
        "can", "will", "just", "should", "now",
        "am", "is", "are", "was", "were", "be",
        "been", "being", "have", "has", "had",
        "having", "do", "does", "did", "doing",
        "this", "that", "these", "those",
        "i", "me", "my", "mine", "we", "our",
        "ours", "you", "your", "yours",
        "he", "him", "his", "she", "her", "hers",
        "it", "its", "they", "them", "their",
        "theirs", "what", "which", "who", "whom",
    }

    def __init__(self, config: dict | None = None):
        self.config = config or {}

        self.stemmer = None
        self.lemmatizer = None

        if self.config.get("stemming", False):
            try:
                from nltk.stem import SnowballStemmer

                self.stemmer = SnowballStemmer("english")
            except ImportError as exc:
                raise RuntimeError(
                    "Install nltk to enable stemming: pip install nltk"
                ) from exc

        if self.config.get("lemmatization", False):
            try:
                import spacy

                model_name = self.config.get(
                    "spacy_model",
                    "en_core_web_sm",
                )

                self.lemmatizer = spacy.load(
                    model_name,
                    disable=["parser", "ner"],
                )
            except ImportError as exc:
                raise RuntimeError(
                    "Install spaCy to enable lemmatization."
                ) from exc
            except OSError as exc:
                raise RuntimeError(
                    "spaCy model is missing. Run: "
                    "python -m spacy download en_core_web_sm"
                ) from exc

    def remove_stopwords(
        self,
        tokens: list[str],
    ) -> list[str]:
        if not self.config.get("remove_stopwords", True):
            return tokens.copy()

        return [
            token
            for token in tokens
            if token not in self.STOPWORDS
            or token in self.NEGATION_WORDS
        ]

    def stem_tokens(
        self,
        tokens: list[str],
    ) -> list[str]:
        if self.stemmer is None:
            return tokens.copy()

        return [
            token if token in self.NEGATION_WORDS
            else self.stemmer.stem(token)
            for token in tokens
        ]

    def lemmatize_tokens(
        self,
        tokens: list[str],
    ) -> list[str]:
        if self.lemmatizer is None:
            return tokens.copy()

        document = self.lemmatizer(" ".join(tokens))

        return [
            token.text if token.text.lower() in self.NEGATION_WORDS
            else token.lemma_.lower()
            for token in document
            if not token.is_space
        ]

    def process(
        self,
        tokens: list[str],
    ) -> dict[str, list[str]]:
        filtered = self.remove_stopwords(tokens)

        stemmed = self.stem_tokens(filtered)
        lemmatized = self.lemmatize_tokens(filtered)

        return {
            "tokens": tokens,
            "filtered_tokens": filtered,
            "stemmed_tokens": stemmed,
            "lemmatized_tokens": lemmatized,
        }
