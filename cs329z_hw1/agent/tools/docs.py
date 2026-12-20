from dataclasses import asdict, dataclass
import json
from typing import Any
from cs329z_hw1.data import load_docs
from cs329z_hw1.retrievals.retriever import BM25Index, build_bm25_index, search_bm25
from cs329z_hw1.tokens import count_tokens
from cs329z_hw1.types import DocWindow, SearchResult


@dataclass
class Doc:
    doc_id: str
    title: str
    text: str


@dataclass
class Chunk:
    text: str
    title: str
    doc_id: str
    start_line: int
    end_line: int


class DocsTool:
    def __init__(self, dict_docs: list[dict] | None = None) -> None:
        self.docs: list[Doc] | None = None
        self.docs_by_doc_id: dict[str, Doc] = {}
        self.chunks: list[Chunk] | None = None
        self.bm25_index: BM25Index | None = None

        self._load_docs(dict_docs) if dict_docs is not None else None

    def build_docs_index(self) -> None:
        if self.bm25_index is not None:
            return

        self._load_docs_lazy()

        chunks_list_str = [f"{chunk.title}\n{chunk.text}" for chunk in self.chunks]
        self.bm25_index = build_bm25_index(chunks_list_str)

    def get_index(self) -> Any:
        return self.bm25_index

    def search_docs(self, query: str, k=5) -> None:
        return self._search(query, k)

    def read_doc(self, doc_id: str, start_line=1) -> DocWindow:
        self._load_docs_lazy()
        doc = self.docs_by_doc_id[doc_id]
        if doc is None:
            raise LookupError(f"No doc found with doc_id = {doc_id}")

        lines = doc.text.splitlines()

        if start_line < 1 or start_line > len(lines):
            raise ValueError(f"Invalid start line {start_line}")

        i = 0
        while start_line - 1 + i < len(lines):
            candidate = "\n".join(lines[start_line - 1 : start_line + i])
            if count_tokens(candidate) > 1500:
                break
            i += 1

        return DocWindow(
            doc_id=doc_id,
            start_line=start_line,
            end_line=start_line - 1 + i,
            total_lines=len(lines),
            text="\n".join(lines[start_line - 1 : start_line - 1 + i]),
        )

    def _load_docs_lazy(self, dict_docs: list[dict] | None = None) -> None:
        if self.docs is None:
            self._load_docs(dict_docs)

    def _load_docs(self, dict_docs: list[dict] | None = None) -> None:
        if dict_docs is None:
            dict_docs = load_docs()

        self.docs = _dict_to_docs(dict_docs)

        for doc in self.docs:
            self.docs_by_doc_id[doc.doc_id] = doc

        self._load_chunks()

    def _load_chunks(self) -> None:
        self.chunks = []

        for doc in self.docs:
            self.chunks.extend(self.chunk_document(doc))

    def chunk_document(self, doc: Doc) -> list[Chunk]:
        chunks = []
        lines = doc.text.splitlines()
        acc_tokens = 0
        acc_text = ""
        start_line_idx = 0
        for line_idx, line in enumerate(lines):
            tokens_in_line = count_tokens(line)
            if acc_tokens + tokens_in_line < 150:
                acc_tokens += tokens_in_line
                acc_text = acc_text + "\n" + line
                continue
            else:
                chunks.append(
                    Chunk(
                        doc_id=doc.doc_id,
                        title=doc.title,
                        start_line=start_line_idx + 1,
                        end_line=line_idx,
                        text=acc_text,
                    )
                )
                acc_text = lines[line_idx - 1] + "\n" + line
                acc_tokens = count_tokens(lines[line_idx - 1]) + tokens_in_line
                start_line_idx = line_idx - 1

        # last chunk
        chunks.append(
            Chunk(
                doc_id=doc.doc_id,
                title=doc.title,
                start_line=start_line_idx + 1,
                end_line=len(lines),
                text=acc_text,
            )
        )

        return chunks

    def _search(self, query: str, k: int = 5):
        self.build_docs_index()
        bm25_result: list[tuple[int, float]] = search_bm25(self.bm25_index, query, k)

        search_results = []
        for b in bm25_result:
            chunk = self.chunks[b[0]]
            search_result = SearchResult(
                doc_id=chunk.doc_id,
                title=chunk.title,
                snippet=chunk.text,
            )
            search_results.append(search_result)
        return search_results


def _dict_to_docs(dict_docs: list[dict]) -> list[Doc]:
    return [
        Doc(doc_id=d["doc_id"], title=d["title"], text=d["text"]) for d in dict_docs
    ]
