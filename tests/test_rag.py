import numpy as np

from taleemai import config
from taleemai.rag import Retriever


class FakeEmbedder:
    def encode_queries(self, _):
        return np.array([[1.0, 0.0]], dtype="float32")


class FakeVectorStore:
    def __init__(self):
        self.row = {
            "chunk_id": "photosynthesis-en",
            "text": "Green plants use chlorophyll to absorb sunlight.",
            "metadata": {
                "text_en": "Green plants use chlorophyll to absorb sunlight.",
                "text_ur": "",
                "source": "approved notes",
                "topic": "photosynthesis",
                "subject": "Science",
                "grade": 7,
                "language": "en",
                "page_start": 3,
            },
        }

    def get_all(self):
        return [self.row]

    def query(self, embedding, k=5, filters=None):
        assert len(embedding) == 2
        metadata = self.row["metadata"]
        if filters:
            if "$and" in filters:
                conditions = filters["$and"]
                if any(metadata.get(key) != value for condition in conditions for key, value in condition.items()):
                    return []
            elif any(metadata.get(key) != value for key, value in filters.items()):
                return []
        return [{
            "chunk_id": self.row["chunk_id"],
            "text": self.row["text"],
            "metadata": metadata,
            "score": 0.9,
        }][:k]


def test_lexical_fallback_returns_contract_and_filters(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CHROMA_PATH", tmp_path / "missing-index")
    monkeypatch.setattr(config, "INGEST_VECTOR_BACKEND", "chroma")
    retriever = Retriever()

    hits = retriever.search(
        "What does chlorophyll do?",
        subject="Science",
        grade=7,
        language="en",
        k=4,
    )

    assert retriever.mode == "lexical-fallback"
    assert hits
    expected = {
        "id", "text_en", "text_ur", "source", "score", "topic", "subject",
        "grade", "page_start", "grounded", "reason",
    }
    assert expected <= hits[0].keys()
    assert any(hit["grounded"] for hit in hits)
    assert "chlorophyll" in hits[0]["text_en"].lower()
    assert all(hit["language"] == "en" for hit in hits)
    assert all(
        hit["topic"] == "integers"
        for hit in retriever.search("chlorophyll", topic="integers")
    )
    assert all(hit["grade"] == 6 for hit in retriever.search("integers", grade=6))
    assert all(hit["language"] == "ur" for hit in retriever.search("صحیح اعداد", language="ur"))


def test_off_topic_query_is_not_grounded(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CHROMA_PATH", tmp_path / "no-index")
    monkeypatch.setattr(config, "INGEST_VECTOR_BACKEND", "chroma")
    retriever = Retriever()

    hits = retriever.search("who won the 1992 cricket world cup?")

    assert hits
    assert not any(hit["grounded"] for hit in hits)
    assert all(hit["reason"] for hit in hits)


def test_hybrid_retrieval_matches_across_languages():
    retriever = Retriever(vector_store=FakeVectorStore(), embedder=FakeEmbedder())

    urdu_hits = retriever.search("کلوروفل سورج کی روشنی جذب کرتا ہے", k=1)
    english_hits = retriever.search("What absorbs sunlight in leaves?", k=1)

    assert retriever.mode == "hybrid"
    assert urdu_hits[0]["language"] == "en"
    assert urdu_hits[0]["grounded"] is True
    assert english_hits[0]["grounded"] is True
