from dataclasses import asdict, dataclass
import json
from typing import Any
from cs329z_hw1.data import load_docs
from cs329z_hw1.retrievals.retriever import build_bm25_index, search_bm25
from cs329z_hw1.types import SearchResult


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
        self.docs = _dict_to_docs(dict_docs) if dict_docs is not None else dict_docs
        self.docs_by_id: dict[int, Doc] = {}
        self.index = None

    def build_docs_index(self) -> None:
        if self.index is not None:
            return
        self._load_docs()
        docs_list_str: list[str] = []

        for idx, doc in enumerate(self.docs):
            docs_list_str.append(json.dumps(asdict(doc)))
            self.docs_by_id[idx] = doc

        self.index = build_bm25_index(docs_list_str)

    def get_index(self) -> Any:
        return self.index

    def search_docs(self, query: str, k=5) -> None:
        return self._search(query, k)

    def _load_docs(self) -> None:
        if self.docs is None:
            self.docs = _dict_to_docs(load_docs)

    def _search(self, query: str, k: int = 5):
        self.build_docs_index()
        bm25_result: list[tuple[int, float]] = search_bm25(self.index, query, k)

        search_results = []
        for b in bm25_result:
            doc = self.docs_by_id[b[0]]
            search_result = SearchResult(
                doc_id=doc.doc_id,
                title=doc.title,
                snippet=doc.text[:100],
            )
            search_results.append(search_result)
        return search_results


def read_doc(doc_id: str, start_line=1) -> None:
    # minumum start_line = 1
    pass


def _dict_to_docs(dict_docs: list[dict]) -> list[Doc]:
    return [
        Doc(doc_id=d["doc_id"], title=d["title"], text=d["text"]) for d in dict_docs
    ]
