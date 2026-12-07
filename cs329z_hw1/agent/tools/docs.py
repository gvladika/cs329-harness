import json
from typing import Any
from cs329z_hw1.retrievals.retriever import build_bm25_index


class DocsTool:
    def __init__(self, docs: list[dict]) -> None:
        self.docs: list[dict] = docs
        self.index = None

    def build_docs_index(self) -> None:
        if self.index is not None:
            return
        docs_list_str: list[str] = []
        docs_by_id = {}
        for idx, doc in enumerate(self.docs):
            docs_list_str.append(json.dumps(doc))
            docs_by_id[idx] = doc

        index = build_bm25_index(docs_list_str)
        index["docs_by_id"] = docs_by_id
        self.index = index

    def get_index(self) -> Any:
        return self.index


def search_docs(query: str, k=5) -> None:
    pass


def read_doc(doc_id: str, start_line=1) -> None:
    # minumum start_line = 1
    pass
