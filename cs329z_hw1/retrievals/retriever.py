from collections import defaultdict
import math
from operator import itemgetter
from typing import Any
from cs329z_hw1.tokenizer import tokenize
import heapq


def build_bm25_index(docs: list[str]):
    index = {}

    # params
    index["k1"] = 1.5
    index["b"] = 0.75
    N = len(docs)
    index["N"] = N
    index["d"] = {}

    # map tokens to docs to frequences
    # index["freq"]['apple'][3] = 9
    index["freq"] = {}
    token_sum = 0
    for doc_id, doc in enumerate(docs):
        tokens = tokenize(doc)
        d = len(tokens)

        # track num of tokens for each doc
        index["d"][doc_id] = d

        # track for avg calculation
        token_sum += d

        # calculate frequences
        for token in tokens:
            if token not in index["freq"]:
                index["freq"][token] = {}
            if doc_id not in index["freq"][token]:
                index["freq"][token][doc_id] = 0
            index["freq"][token][doc_id] += 1

    # at the end calculate average num of tokens per doc
    index["avgdl"] = token_sum / N
    return index


def search_bm25(index: Any, query: str, k: int) -> list[tuple[int, float]]:
    # remove duplicates and use lower case
    terms = tokenize(query)
    terms = [t.lower() for t in terms]
    terms = list(set(terms))

    # doc_id -> score
    scores: defaultdict[int, float] = defaultdict(float)

    # calculate score
    for t in terms:
        # query term maybe didn't occur at all in docs
        if t not in index["freq"]:
            continue
        # calc idf
        doc_ids_t = index["freq"][t]
        idf_t = math.log(
            ((index["N"] - len(doc_ids_t) + 0.5) / (len(doc_ids_t) + 0.5)) + 1
        )
        for doc_id in doc_ids_t:
            # score for term t in doc
            num = idf_t * index["freq"][t][doc_id] * (index["k1"] + 1)
            denum = index["freq"][t][doc_id] + index["k1"] * (
                1 - index["b"] + index["b"] * (index["d"][doc_id] / index["avgdl"])
            )
            score_t_d = num / denum

            # add score for every query term
            scores[doc_id] += score_t_d

    # extract top k
    non_zero_items = ((doc_id, score) for doc_id, score in scores.items() if score != 0)
    top_k_docs = heapq.nlargest(k, non_zero_items, key=itemgetter(1))

    return top_k_docs
