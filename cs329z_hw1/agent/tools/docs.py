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


class Chunk:
    text: str
    doc_id: str
    start_idx: int
    end_idx: int


class DocsTool:
    def __init__(self, dict_docs: list[dict] | None = None) -> None:
        self.docs = None
        self.docs_by_idx: dict[int, Doc] = {}
        self.docs_by_doc_id: dict[str, Doc] = {}
        self.chunks: list[Chunk] | None
        self.chunks_by_idx: dict[int, Doc] = {}
        self.bm25_docs_index: BM25Index | None = None

        self._load_docs(dict_docs) if dict_docs is not None else None

    def build_docs_index(self) -> None:
        if self.bm25_docs_index is not None:
            return

        self._load_docs_lazy()
        docs_list_str: list[str] = []

        for doc in self.docs:
            docs_list_str.append(json.dumps(asdict(doc)))

        self.bm25_docs_index = build_bm25_index(docs_list_str)

    def get_index(self) -> Any:
        return self.bm25_docs_index

    def search_docs(self, query: str, k=5) -> None:
        return self._search(query, k)

    def read_doc(self, doc_id: str, start_line=1) -> None:
        self._load_docs_lazy()
        doc = self.docs_by_doc_id[doc_id]
        if doc is None:
            raise LookupError(f"No doc found with doc_id = {doc_id}")

        lines = doc.text.splitlines()
        if start_line < 1 or start_line > len(lines):
            raise ValueError(f"Invalid start line {start_line}")

        total_tokens = 0
        end_line = start_line
        while True:
            tcnt = count_tokens(lines[end_line])
            if total_tokens + tcnt < 1500:
                total_tokens += tcnt
                end_line += 1
            else:
                break

        return DocWindow(
            doc_id=doc_id,
            start_line=start_line,
            end_line=end_line,
            total_lines=len(doc.text),
            text=doc.text[start_line:end_line],
        )

    def _load_docs_lazy(self, dict_docs: list[dict] | None = None) -> None:
        if self.docs is None:
            self._load_docs(dict_docs)

    def _load_docs(self, dict_docs: list[dict] | None = None) -> None:
        self.docs = _dict_to_docs(dict_docs) if dict_docs is not None else load_docs()
        for idx, doc in enumerate(self.docs):
            self.docs_by_idx[idx] = doc
            self.docs_by_doc_id[doc.doc_id] = doc

    def _load_chunks(self) -> None:
        # TODO
        pass

    def _search(self, query: str, k: int = 5):
        self.build_docs_index()
        bm25_result: list[tuple[int, float]] = search_bm25(
            self.bm25_docs_index, query, k
        )

        search_results = []
        for b in bm25_result:
            doc = self.docs_by_idx[b[0]]
            search_result = SearchResult(
                doc_id=doc.doc_id,
                title=doc.title,
                snippet=doc.text[:100],
            )
            search_results.append(search_result)
        return search_results


def _dict_to_docs(dict_docs: list[dict]) -> list[Doc]:
    return [
        Doc(doc_id=d["doc_id"], title=d["title"], text=d["text"]) for d in dict_docs
    ]
