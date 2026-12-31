"""Evaluation pipeline computing Recall@5, MRR, and Groundedness on golden_set.json."""

import json
import logging
import time
from pathlib import Path
from typing import Optional

from agent.graph import run_agent
from agent.vlm_client import extract_json_block, invoke_vlm
from config import settings
from ingestion.hybrid_retriever import get_index_manager

logger = logging.getLogger(__name__)

DEFAULT_GOLDEN_SET = Path(__file__).resolve().parent / "golden_set.json"


def _is_relevant_hit(
    page: dict, expected_pages: list[int], expected_keywords: list[str]
) -> bool:
    """Determine relevance by expected page number or expected technical keywords."""
    if page.get("page_number") in expected_pages:
        return True
    text_lower = (page.get("text") or "").lower()
    if expected_keywords and any(kw.lower() in text_lower for kw in expected_keywords):
        return True
    return False


def _score_groundedness(
    query: str,
    answer: str,
    retrieved_pages: list[dict],
    use_vlm_judge: bool = False,
) -> float:
    """Compute groundedness in [0, 1] using VLM judge (optional) or fast lexical overlap."""
    if not answer or not retrieved_pages:
        return 0.0

    context = "\n".join((p.get("text") or "")[:400] for p in retrieved_pages[:3])

    if use_vlm_judge:
        system_prompt = (
            "Score how well the answer is grounded in the retrieved manual context on a scale "
            "from 0.0 (hallucinated) to 1.0 (fully supported). "
            "Respond ONLY with JSON: {\"groundedness\": 0.9}"
        )
        user_prompt = f"Query: {query}\nAnswer: {answer}\nContext:\n{context}"
        try:
            raw = invoke_vlm(system_prompt, user_prompt, temperature=0.0)
            parsed = extract_json_block(raw or "")
            if parsed and "groundedness" in parsed:
                val = float(parsed["groundedness"])
                return max(0.0, min(1.0, val))
        except Exception as exc:
            logger.debug("VLM groundedness judge skipped: %s", exc)

    # Fast deterministic lexical overlap
    answer_tokens = {w.lower().strip(".,:;()") for w in answer.split() if len(w) > 3}
    context_tokens = {w.lower().strip(".,:;()") for w in context.split() if len(w) > 3}
    if not answer_tokens or not context_tokens:
        return 0.5 if retrieved_pages else 0.0
    overlap = len(answer_tokens & context_tokens) / max(len(answer_tokens), 1)
    return round(min(1.0, overlap * 1.8), 3)


def evaluate_pipeline(
    golden_set_path: Optional[Path] = None,
    run_full_agent: bool = False,
) -> dict:
    """Run Recall@5, MRR, and Groundedness evaluation against indexed manuals."""
    path = golden_set_path or DEFAULT_GOLDEN_SET
    items = json.loads(path.read_text(encoding="utf-8"))

    manager = get_index_manager()
    total_pages = len(manager.visual_indexer.metadata)
    if total_pages == 0:
        return {
            "status": "no_documents_indexed",
            "total_queries": len(items),
            "recall_at_5": 0.0,
            "mrr": 0.0,
            "groundedness": 0.0,
            "per_query": [],
        }

    recall_hits = 0
    reciprocal_ranks: list[float] = []
    groundedness_scores: list[float] = []
    latencies_ms: list[float] = []
    per_query: list[dict] = []

    for entry in items:
        t0 = time.perf_counter()
        query = entry["query"]
        expected_pages = entry.get("expected_pages", [])
        expected_keywords = entry.get("expected_keywords", [])

        retrieved = manager.hybrid_search(
            query_text=query, top_k=settings.TOP_K_RETRIEVAL
        )

        first_rel_rank = 0
        for rank, page in enumerate(retrieved[:5], start=1):
            if _is_relevant_hit(page, expected_pages, expected_keywords):
                first_rel_rank = rank
                break

        hit_at_5 = 1 if first_rel_rank > 0 else 0
        rr = (1.0 / first_rel_rank) if first_rel_rank > 0 else 0.0
        recall_hits += hit_at_5
        reciprocal_ranks.append(rr)

        if run_full_agent:
            agent_result = run_agent(query=query)
            answer = agent_result.get("answer", "")
        else:
            answer = " ".join((p.get("text") or "")[:300] for p in retrieved[:2])

        g_score = _score_groundedness(
            query, answer, retrieved, use_vlm_judge=run_full_agent
        )
        groundedness_scores.append(g_score)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        latencies_ms.append(elapsed_ms)

        per_query.append(
            {
                "id": entry.get("id"),
                "query": query,
                "hit_at_5": bool(hit_at_5),
                "reciprocal_rank": round(rr, 4),
                "groundedness": round(g_score, 4),
                "latency_ms": elapsed_ms,
                "top_pages": [p.get("page_number") for p in retrieved[:5]],
            }
        )

    n = max(len(items), 1)
    return {
        "status": "completed",
        "total_queries": len(items),
        "indexed_pages": total_pages,
        "recall_at_5": round(recall_hits / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "groundedness": round(sum(groundedness_scores) / n, 4),
        "avg_latency_ms": round(sum(latencies_ms) / n, 1),
        "per_query": per_query,
    }


if __name__ == "__main__":
    report = evaluate_pipeline(run_full_agent=False)
    print(json.dumps(report, indent=2))
