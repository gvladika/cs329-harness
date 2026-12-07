import json
from typing import Any
from cs329z_hw1.retrievals.retriever import build_bm25_index, search_bm25
from cs329z_hw1.types import SearchResult


class DocsTool:
    def __init__(self, docs: list[dict]) -> None:
        self.docs: list[dict] = docs
        self.docs_by_id: dict = {}
        self.index = None

    def build_docs_index(self) -> None:
        if self.index is not None:
            return
        docs_list_str: list[str] = []

        for idx, doc in enumerate(self.docs):
            docs_list_str.append(json.dumps(doc))
            self.docs_by_id[idx] = doc

        self.index = build_bm25_index(docs_list_str)

    def get_index(self) -> Any:
        return self.index

    def search(self, query: str, k: int = 5):
        self.build_docs_index()
        bm25_result: list[tuple[int, float]] = search_bm25(self.index, query, k)

        search_results = []
        for b in bm25_result:
            doc = self.docs_by_id[b[0]]
            search_result = SearchResult(
                doc_id=doc["doc_id"],
                title=doc["title"],
                snippet=doc["text"][:100],
            )
            search_results.append(search_result)
        return search_results


def search_docs(query: str, k=5) -> None:
    pass


def read_doc(doc_id: str, start_line=1) -> None:
    # minumum start_line = 1
    pass
