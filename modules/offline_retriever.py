"""Offline PDF and TXT knowledge base indexing and TF-IDF cosine retrieval."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils.source_utils import clean_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KB_DIR = PROJECT_ROOT / "knowledge_base"


@dataclass
class DocumentChunk:
    """Single indexed text chunk with provenance metadata."""

    document_name: str
    page_number: int | None
    chunk_index: int
    text: str
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _chunk_text(text: str, chunk_size: int = 650, overlap: int = 120) -> list[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            # Prefer breaking on a sentence or word boundary near the end
            boundary = max(cleaned.rfind(". ", start + chunk_size // 2, end), cleaned.rfind(" ", start + chunk_size // 2, end))
            if boundary > start:
                end = boundary + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        # Snap overlap start to the next word boundary so chunks never begin mid-word
        if next_start > 0 and next_start < n and cleaned[next_start - 1] != " ":
            space_idx = cleaned.find(" ", next_start)
            if space_idx != -1 and space_idx < end:
                next_start = space_idx + 1
        start = next_start
    return chunks


def extract_chunks_from_pdf_bytes(raw_bytes: bytes, document_name: str, source_path: str | None = None) -> list[DocumentChunk]:
    """Extract page-numbered text chunks from PDF bytes using PyMuPDF."""
    chunks: list[DocumentChunk] = []
    with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_text = page.get_text("text") or ""
            for c_idx, chunk_str in enumerate(_chunk_text(page_text)):
                chunks.append(
                    DocumentChunk(
                        document_name=document_name,
                        page_number=page_idx + 1,
                        chunk_index=c_idx,
                        text=chunk_str,
                        source_path=source_path,
                    )
                )
    return chunks


def extract_chunks_from_text(text: str, document_name: str, source_path: str | None = None) -> list[DocumentChunk]:
    """Extract chunks from plain text / markdown content."""
    chunks: list[DocumentChunk] = []
    for c_idx, chunk_str in enumerate(_chunk_text(text)):
        chunks.append(
            DocumentChunk(
                document_name=document_name,
                page_number=1,
                chunk_index=c_idx,
                text=chunk_str,
                source_path=source_path,
            )
        )
    return chunks


def parse_document_bytes(raw_bytes: bytes, filename: str, source_path: str | None = None) -> list[DocumentChunk]:
    """Parse PDF or TXT/MD document bytes into DocumentChunk records."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return extract_chunks_from_pdf_bytes(raw_bytes, document_name=filename, source_path=source_path)
    if suffix in {".txt", ".md", ".csv", ".log"}:
        decoded = raw_bytes.decode("utf-8", errors="replace")
        return extract_chunks_from_text(decoded, document_name=filename, source_path=source_path)
    raise ValueError(f"Unsupported knowledge-base file format '{suffix}'. Please upload PDF or TXT files.")


class OfflineKnowledgeBase:
    """In-memory TF-IDF + cosine similarity retriever over local PDF and TXT documents."""

    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []
        self.documents: dict[str, dict[str, Any]] = {}
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    def clear(self) -> None:
        self.chunks.clear()
        self.documents.clear()
        self._vectorizer = None
        self._matrix = None

    def add_document_bytes(self, raw_bytes: bytes, filename: str, source_path: str | None = None) -> int:
        """Index a PDF or TXT file from raw bytes. Returns chunk count added."""
        new_chunks = parse_document_bytes(raw_bytes, filename=filename, source_path=source_path)
        # Replace any existing document with the same name to prevent duplicate indexing
        if filename in self.documents:
            self.chunks = [c for c in self.chunks if c.document_name != filename]
        self.chunks.extend(new_chunks)
        self.documents[filename] = {
            "document_name": filename,
            "chunk_count": len(new_chunks),
            "size_bytes": len(raw_bytes),
            "source_path": source_path,
        }
        self._rebuild_index()
        return len(new_chunks)

    def load_directory(self, directory: Path = DEFAULT_KB_DIR) -> dict[str, int]:
        """Load all PDF and TXT files from a local folder."""
        loaded: dict[str, int] = {}
        dir_path = Path(directory)
        if not dir_path.is_dir():
            return loaded
        for file_path in sorted(dir_path.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in {".pdf", ".txt", ".md"}:
                try:
                    count = self.add_document_bytes(
                        file_path.read_bytes(),
                        filename=file_path.name,
                        source_path=str(file_path),
                    )
                    loaded[file_path.name] = count
                except Exception:
                    continue
        return loaded

    def _rebuild_index(self) -> None:
        if not self.chunks:
            self._vectorizer = None
            self._matrix = None
            return
        corpus = [c.text for c in self.chunks]
        try:
            vec = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            mat = vec.fit_transform(corpus)
        except ValueError:
            # Fallback if all tokens are stopwords or vocabulary is empty
            vec = TfidfVectorizer(lowercase=True, stop_words=None, ngram_range=(1, 1))
            mat = vec.fit_transform(corpus)
        self._vectorizer = vec
        self._matrix = mat

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.05,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks ranked by TF-IDF cosine similarity."""
        cleaned_query = clean_text(query)
        if not cleaned_query or not self.chunks or self._vectorizer is None or self._matrix is None:
            return []

        q_vec = self._vectorizer.transform([cleaned_query])
        sims = cosine_similarity(q_vec, self._matrix).ravel()
        ranked_indices = sims.argsort()[::-1]

        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            score = float(sims[idx])
            if score < min_similarity:
                break
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "source_type": "offline",
                    "document_name": chunk.document_name,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "relevant_text": chunk.text,
                    "snippet": chunk.text,
                    "similarity_score": round(score, 4),
                    "source_path": chunk.source_path,
                }
            )
            if len(results) >= top_k:
                break
        return results

