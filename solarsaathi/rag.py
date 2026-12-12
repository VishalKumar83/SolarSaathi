"""AI assistant layer: retrieval-augmented answers about PM Surya Ghar.

Retrieval: TF-IDF over chunks of every .pdf/.md/.txt in knowledge/ (no embedding costs).
Generation: Claude, told to answer only from the retrieved passages and cite them.
Without Anthropic credentials, the app still shows the most relevant passages.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
MODEL = "claude-opus-5-5"
CHUNK_WORDS = 180
OVERLAP_WORDS = 40

SYSTEM_PROMPT = """You are SolarSaathi, a helper for Indian households asking about rooftop solar \
and the PM Surya Ghar: Muft Bijli Yojana scheme.

Answer only from the numbered source passages in the user's message. Cite them inline like [1] or [2]. \
If the passages don't contain the answer, say so plainly and suggest checking pmsuryaghar.gov.in or \
the local DISCOM. Don't invent amounts, dates or eligibility rules. Keep answers short and in plain \
language; reply in the language the user wrote in."""


@dataclass
class Chunk:
    source: str
    page: int | None
    text: str

    @property
    def label(self) -> str:
        return f"{self.source}" + (f", p. {self.page}" if self.page else "")


def _read_documents(folder: Path) -> list[tuple[str, int | None, str]]:
    docs = []
    for path in sorted(folder.glob("**/*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs.append((path.name, None, path.read_text(encoding="utf-8", errors="ignore")))
        elif path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            for i, page in enumerate(PdfReader(str(path)).pages, start=1):
                docs.append((path.name, i, page.extract_text() or ""))
    return docs


def _chunk(text: str) -> list[str]:
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    if len(words) <= CHUNK_WORDS:
        return [" ".join(words)] if words[0] else []
    step = CHUNK_WORDS - OVERLAP_WORDS
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words) - OVERLAP_WORDS, step)]


class KnowledgeBase:
    def __init__(self, folder: Path = KNOWLEDGE_DIR):
        self.chunks = [Chunk(src, page, c)
                       for src, page, text in _read_documents(folder)
                       for c in _chunk(text)]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks]) if self.chunks else None

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if self.matrix is None:
            return []
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        best = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]


def llm_available() -> bool:
    """True when an API key or an `ant auth login` profile is likely available."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").exists()


def build_user_message(question: str, hits: list[tuple[Chunk, float]]) -> str:
    sources = "\n\n".join(f"[{i}] ({c.label})\n{c.text}" for i, (c, _) in enumerate(hits, start=1))
    return f"Source passages:\n\n{sources}\n\nQuestion: {question}"


def answer_stream(question: str, hits: list[tuple[Chunk, float]],
                  history: list[dict] | None = None) -> Iterator[str]:
    """Stream Claude's answer as text chunks."""
    import anthropic

    client = anthropic.Anthropic()
    messages = list(history or []) + [{"role": "user", "content": build_user_message(question, hits)}]
    with client.beta.messages.stream(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        messages=messages,
        output_config={"effort": "low"},
        # If a safety classifier declines, the API retries on a fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    ) as stream:
        yield from stream.text_stream
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        yield "\n\n_The assistant declined to answer this one. Please check pmsuryaghar.gov.in._"
