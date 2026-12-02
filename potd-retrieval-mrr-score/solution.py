from typing import List

def retrieval_mrr_score(rankings: List[List[int]]) -> float:
    total_rr = 0.0

    for ranking in rankings:
        for index, relevance in enumerate(ranking):
            if relevance == 1:
                total_rr += 1.0 / (index + 1)
                break

    return total_rr / len(rankings)
