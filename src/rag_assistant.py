"""Lightweight RAG: ingest knowledge_base/ documents, chunk, BM25 retrieval, grounded answer.

No heavy dependencies and no paid service required. If ANTHROPIC_API_KEY is set, the retrieved
passages are sent to an LLM with instructions to answer only from them; otherwise the assistant
returns the most relevant passages verbatim (extractive answer). Every answer lists its sources.
"""
import json
import math
import os
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "knowledge_base"
SUPPORTED = {".txt", ".md", ".pdf"}
IGNORED = {"readme.md"}
MIN_SCORE = 1.0  # below this the question is treated as not covered by the documents
MIN_COVERAGE = 0.5  # share of the question's key terms a passage must contain (and >= 2 terms)
STOP = set("a an the of to in on for and or is are was were be do does can i my me you your what how "
           "when where which with at by from it this that as if about".split())

NO_KB = ("The knowledge base is empty. Add academic documents (.txt, .md or .pdf) to the "
         "`knowledge_base/` folder - the assistant can only answer from those documents.")
SAMPLE_NOTICE = ("\n\n*Note: part of this answer comes from a SAMPLE demonstration document, "
                 "not official institutional policy. Verify with your institution.*")
NOT_FOUND = ("I could not find this in the knowledge base documents, so I will not guess. "
             "Please check with your academic office.")


@dataclass
class Chunk:
    source: str
    text: str
    tokens: list


def _stem(t: str) -> str:
    """Very light suffix stripping so 'submissions'/'submission' and 'calculated'/'calculate' match."""
    for suf in ("ing", "ed", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[:-len(suf)]
    return t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), step)]


class KnowledgeBase:
    """In-memory BM25 index over document chunks."""

    def __init__(self, kb_dir: Path = KB_DIR):
        self.chunks: list[Chunk] = []
        for p in sorted(Path(kb_dir).glob("*")):
            if p.suffix.lower() in SUPPORTED and p.name.lower() not in IGNORED:
                for c in chunk_text(extract_text(p)):
                    self.chunks.append(Chunk(p.name, c, tokenize(c)))
        n = len(self.chunks)
        self.avgdl = sum(len(c.tokens) for c in self.chunks) / n if n else 0
        df = Counter(t for c in self.chunks for t in set(c.tokens))
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    def search(self, query: str, k: int = 3, k1: float = 1.5, b: float = 0.75):
        q = tokenize(query)
        scored = []
        for c in self.chunks:
            tf = Counter(c.tokens)
            s = sum(self.idf.get(t, 0) * tf[t] * (k1 + 1) /
                    (tf[t] + k1 * (1 - b + b * len(c.tokens) / self.avgdl)) for t in q if t in tf)
            # Coverage guard: a passage matching only one word of a multi-word question
            # is not an answer, so it is dropped rather than shown as one.
            matched = sum(t in tf for t in set(q))
            coverage = matched / len(set(q)) if q else 0
            if s > 0 and coverage >= MIN_COVERAGE and matched >= min(2, len(set(q))):
                scored.append((s, c))
        return sorted(scored, key=lambda x: -x[0])[:k]


def _llm_answer(question: str, passages: list[Chunk]) -> str | None:
    """Optional grounded generation via the Anthropic HTTP API. Returns None if unavailable."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    context = "\n\n".join(f"[{i + 1}] ({c.source}) {c.text}" for i, c in enumerate(passages))
    body = {"model": os.environ.get("LLM_MODEL", "claude-haiku-5-5"), "max_tokens": 500,
            "system": "Answer ONLY using the numbered passages. If they do not contain the answer, "
                      "say you cannot find it. Cite passage numbers. Never invent rules or policies.",
            "messages": [{"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"}]}
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", json.dumps(body).encode(),
                                 {"x-api-key": key, "anthropic-version": "2023-06-01",
                                  "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["content"][0]["text"]
    except Exception:
        return None  # fall back to the extractive answer


def answer(kb: KnowledgeBase, question: str) -> dict:
    """Return {answer, sources: [{source, score, text}], mode}."""
    if kb.is_empty:
        return {"answer": NO_KB, "sources": [], "mode": "empty"}
    hits = [(s, c) for s, c in kb.search(question) if s >= MIN_SCORE]
    if not hits:
        return {"answer": NOT_FOUND, "sources": [], "mode": "not_found"}
    sources = [{"source": c.source, "score": round(s, 2), "text": c.text} for s, c in hits]
    note = SAMPLE_NOTICE if any(c.source.startswith("SAMPLE_") for _, c in hits) else ""
    llm = _llm_answer(question, [c for _, c in hits])
    if llm:
        return {"answer": llm + note, "sources": sources, "mode": "llm"}
    return {"answer": "Most relevant passage from the documents:\n\n> " + hits[0][1].text + note,
            "sources": sources, "mode": "extractive"}
