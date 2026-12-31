"""LangGraph StateGraph implementing the BlueprintQA CRAG multimodal workflow."""

import logging
import re
from typing import Literal, Optional

from langgraph.graph import END, START, StateGraph

from config import settings
from agent.state import AgentState, Citation, TraceStep
from agent.tools import bm25_search_tool, hybrid_rrf_tool, visual_search_tool
from agent.vlm_client import extract_json_block, invoke_vlm, model_supports_vision

logger = logging.getLogger(__name__)

PART_CODE_PATTERN = re.compile(r"\b[A-Za-z]{1,5}[-_/]?\d{2,6}[A-Za-z0-9-]*\b")


def _append_trace(
    state: AgentState, node: str, status: str, summary: str, details: dict | None = None
) -> list[TraceStep]:
    trace = list(state.get("trace") or [])
    trace.append(
        {
            "node": node,
            "status": status,
            "summary": summary,
            "details": details or {},
        }
    )
    return trace


# ---------------------------------------------------------------------------
# Node 1: router (fast deterministic routing to cut LLM roundtrip latency)
# ---------------------------------------------------------------------------
def _deduplicate_pages(pages: list[dict], limit: int) -> list[dict]:
    """Keep the highest-scoring unique (doc_name, page_number) entries."""
    seen: set[tuple[str, int]] = set()
    unique: list[dict] = []
    for page in pages:
        key = (page.get("doc_name", ""), int(page.get("page_number", 0)))
        if key in seen:
            continue
        seen.add(key)
        unique.append(page)
        if len(unique) >= limit:
            break
    return unique


def router_node(state: AgentState) -> dict:
    """Analyze user query (+ optional part photo) and select retrieval strategy quickly."""
    query = state["query"]
    query_lower = query.lower()
    has_image = bool(state.get("image_path"))
    has_part_code = bool(PART_CODE_PATTERN.search(query))
    visual_keywords = (
        "diagram", "schematic", "wiring", "layout", "figure", "photo",
        "image", "circuit", "where is", "located", "picture", "connector",
    )
    has_visual_intent = any(kw in query_lower for kw in visual_keywords)

    if has_image:
        route: Literal["visual_search", "bm25_search", "hybrid_rrf"] = (
            "hybrid_rrf" if has_part_code else "visual_search"
        )
        reason = "Uploaded part photo detected; routing to visual CLIP search."
    elif has_visual_intent:
        route = "hybrid_rrf"
        reason = "Visual/diagram intent detected; using hybrid RRF (BM25 + Visual)."
    else:
        route = "bm25_search"
        reason = "Text query; using fast BM25 lexical search (auto-falls back to hybrid if no match)."

    trace = _append_trace(
        state,
        node="router",
        status="completed",
        summary=f"Routed to {route}",
        details={"route": route, "reason": reason, "has_image": has_image},
    )
    return {"route": route, "trace": trace}


# ---------------------------------------------------------------------------
# Node 2: retrieve
# ---------------------------------------------------------------------------
def retrieve_node(state: AgentState) -> dict:
    """Execute the selected retrieval tool and return top-k page images & snippets."""
    active_query = state.get("rewritten_query") or state["query"]
    route = state.get("route", "hybrid_rrf")
    image_path = state.get("image_path")
    doc_id = state.get("doc_id")
    top_k = settings.TOP_K_RETRIEVAL
    fetch_k = top_k * 3

    tool_input = {
        "query": active_query,
        "doc_id": doc_id,
        "top_k": fetch_k,
    }

    if route == "visual_search":
        raw_results = visual_search_tool.invoke({**tool_input, "image_path": image_path})
    elif route == "bm25_search":
        raw_results = bm25_search_tool.invoke(tool_input)
        # Fallback to hybrid if BM25 finds zero lexical matches
        if not raw_results:
            raw_results = hybrid_rrf_tool.invoke({**tool_input, "image_path": image_path})
    else:
        raw_results = hybrid_rrf_tool.invoke({**tool_input, "image_path": image_path})

    results = _deduplicate_pages(raw_results, limit=top_k)

    page_refs = [
        f"{r.get('doc_name', 'doc')} p.{r.get('page_number')} ({r.get('score', 0):.3f})"
        for r in results
    ]
    trace = _append_trace(
        state,
        node="retrieve",
        status="completed",
        summary=f"Retrieved {len(results)} candidate page(s) via {route}",
        details={"query_used": active_query, "pages": page_refs},
    )
    return {"retrieved_pages": results, "trace": trace}


# ---------------------------------------------------------------------------
# Node 3: grade_relevance (CRAG)
# ---------------------------------------------------------------------------
def grade_relevance_node(state: AgentState) -> dict:
    """Evaluate whether retrieved pages actually answer the user's query."""
    pages = state.get("retrieved_pages") or []
    if not pages:
        trace = _append_trace(
            state,
            node="grade_relevance",
            status="low_confidence",
            summary="No candidate pages retrieved (LOW confidence)",
            details={"confidence": "LOW", "reason": "Empty retrieval result."},
        )
        return {
            "relevance_confidence": "LOW",
            "relevance_reason": "No matching pages were found in the indexed manuals.",
            "trace": trace,
        }

    active_query = state.get("rewritten_query") or state["query"]
    top_pages = pages[:3]
    needs_visual_grade = bool(state.get("image_path")) or any(
        len((p.get("text") or "").strip()) < 120 for p in top_pages
    )
    page_images = (
        [p["image_path"] for p in top_pages[:2] if p.get("image_path")]
        if (needs_visual_grade and model_supports_vision())
        else None
    )
    snippets = "\n\n".join(
        f"[Page {p['page_number']} - {p['doc_name']}]\n{(p.get('text') or '')[:1200]}"
        for p in top_pages
    )

    system_prompt = (
        "You are a strict Corrective RAG (CRAG) relevance grader for engineering manuals. "
        "Inspect the retrieved manual page images and text snippets against the user query. "
        "Determine if the retrieved pages contain enough visual or textual evidence to answer the query.\n"
        "Respond ONLY with JSON: {\"confidence\": \"HIGH\" | \"LOW\", \"reason\": \"...\"}"
    )
    user_prompt = f"User Query: {active_query}\n\nRetrieved Snippets:\n{snippets}"

    confidence: Literal["HIGH", "LOW"] = "HIGH"
    reason = "Retrieved pages match query context."

    try:
        raw = invoke_vlm(
            system_prompt, user_prompt, image_paths=page_images, temperature=0.0
        )
        if raw is None:
            # No VLM key configured: use retrieval score heuristic
            top_score = float(pages[0].get("score", 0.0))
            if top_score <= 0.01:
                confidence = "LOW"
                reason = "Low retrieval similarity score (no VLM key configured)."
            else:
                confidence = "HIGH"
                reason = f"Heuristic pass (top score {top_score:.3f}, VLM key not configured)."
        else:
            parsed = extract_json_block(raw)
            if parsed and parsed.get("confidence") in ("HIGH", "LOW"):
                confidence = parsed["confidence"]
                reason = parsed.get("reason", "CRAG VLM evaluation.")
    except Exception as exc:
        logger.warning("CRAG grader failed, defaulting to HIGH: %s", exc)
        confidence = "HIGH"
        reason = "Proceeding with top retrieved pages after grader fallback."

    trace = _append_trace(
        state,
        node="grade_relevance",
        status="high_confidence" if confidence == "HIGH" else "low_confidence",
        summary=f"CRAG Grade: {confidence}",
        details={"confidence": confidence, "reason": reason, "retry_count": state.get("retry_count", 0)},
    )
    return {
        "relevance_confidence": confidence,
        "relevance_reason": reason,
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Node 4: rewrite_query
# ---------------------------------------------------------------------------
def rewrite_query_node(state: AgentState) -> dict:
    """Rewrite the query with technical synonyms/part-code variations for retry."""
    original = state["query"]
    previous = state.get("rewritten_query") or original
    retries = state.get("retry_count", 0) + 1

    system_prompt = (
        "You are an engineering search query rewriter. The previous search did not find "
        "high-confidence pages in the technical manual. Rewrite the query to be more specific, "
        "expanding abbreviations or adding schematic/wiring/component keywords.\n"
        "Respond ONLY with JSON: {\"rewritten_query\": \"...\"}"
    )
    user_prompt = (
        f"Original query: {original}\n"
        f"Previous query: {previous}\n"
        f"Grader feedback: {state.get('relevance_reason', '')}"
    )

    rewritten = f"{original} schematic diagram component specification"
    try:
        raw = invoke_vlm(system_prompt, user_prompt, temperature=0.2)
        parsed = extract_json_block(raw or "")
        if parsed and parsed.get("rewritten_query"):
            rewritten = str(parsed["rewritten_query"]).strip()
    except Exception as exc:
        logger.warning("Query rewrite failed, using expanded fallback: %s", exc)

    trace = _append_trace(
        state,
        node="rewrite_query",
        status="retrying",
        summary=f"Retry {retries}/{settings.MAX_CRAG_RETRIES}: '{rewritten}'",
        details={"rewritten_query": rewritten, "retry_count": retries},
    )
    return {
        "rewritten_query": rewritten,
        "retry_count": retries,
        "route": "hybrid_rrf",
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Node 5: generate_answer
# ---------------------------------------------------------------------------
def generate_answer_node(state: AgentState) -> dict:
    """Generate a grounded multimodal answer with page citations & bounding boxes."""
    pages = state.get("retrieved_pages") or []
    top_pages = pages[:4]
    query = state["query"]

    image_paths: list[str] = []
    needs_visual_answer = (
        bool(state.get("image_path"))
        or state.get("route") in ("visual_search", "hybrid_rrf")
        or any(len((p.get("text") or "").strip()) < 120 for p in top_pages[:2])
    )
    if needs_visual_answer and model_supports_vision():
        if state.get("image_path"):
            image_paths.append(state["image_path"])
        for p in top_pages[:2]:
            if p.get("image_path"):
                image_paths.append(p["image_path"])

    page_context = "\n\n".join(
        f"=== Page {p['page_number']} of '{p['doc_name']}' (doc_id={p['doc_id']}) ===\n"
        f"{(p.get('text') or '')[:3500]}"
        for p in top_pages
    )

    system_prompt = (
        "You are BlueprintQA, an expert assistant answering questions from technical manuals, "
        "guides, schematics, and documentation. Answer the user's question accurately, thoroughly, "
        "and concisely using ONLY the provided manual page text (and images if attached). "
        "Quote exact part numbers, specifications, steps, code, or definitions directly from the retrieved pages. "
        "Do NOT invent details that are not present in the retrieved pages. "
        "For each cited page, provide a normalized bounding box [ymin, xmin, ymax, xmax] "
        "with integer coordinates from 0 to 1000 highlighting the most relevant region.\n"
        "Respond ONLY with JSON:\n"
        "{\n"
        "  \"answer\": \"Accurate, grounded explanation citing page numbers...\",\n"
        "  \"citations\": [\n"
        "    {\n"
        "      \"page_number\": 1,\n"
        "      \"bbox\": [100, 150, 450, 600],\n"
        "      \"label\": \"Short label of cited region\"\n"
        "    }\n"
        "  ]\n"
        "}"
    )
    user_prompt = (
        f"User Question: {query}\n\n"
        f"Retrieved Manual Pages (images attached in order):\n{page_context}"
    )

    answer_text = ""
    raw_citations: list[dict] = []

    try:
        raw = invoke_vlm(
            system_prompt, user_prompt, image_paths=image_paths, temperature=0.1
        )
        if raw is None:
            # Graceful response when API key is not configured
            if top_pages:
                p0 = top_pages[0]
                answer_text = (
                    f"**VLM API key not configured** (set `GOOGLE_API_KEY` or `GROQ_API_KEY` in `.env` "
                    f"to enable full Vision-Language reasoning).\n\n"
                    f"However, hybrid retrieval located the most relevant manual page: "
                    f"**{p0['doc_name']} (Page {p0['page_number']})**.\n\n"
                    f"Extracted snippet:\n{(p0.get('text') or 'Visual diagram page')[:400]}"
                )
                raw_citations = [
                    {
                        "page_number": p0["page_number"],
                        "bbox": [120, 120, 880, 880],
                        "label": "Retrieved Schematic Page",
                    }
                ]
            else:
                answer_text = "No manuals are indexed yet. Please upload a PDF manual first."
        else:
            parsed = extract_json_block(raw)
            if parsed and parsed.get("answer"):
                answer_text = str(parsed["answer"])
                raw_citations = parsed.get("citations") or []
            else:
                answer_text = raw
    except Exception as exc:
        logger.exception("Answer generation failed: %s", exc)
        answer_text = f"Error generating VLM response: {exc}"

    # Map VLM citations back to full page metadata
    page_lookup = {p["page_number"]: p for p in top_pages}
    citations: list[Citation] = []
    for cit in raw_citations:
        pnum = cit.get("page_number")
        matched = page_lookup.get(pnum) or (top_pages[0] if top_pages else None)
        if not matched:
            continue
        bbox = cit.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            bbox = [100, 100, 900, 900]
        bbox = [max(0, min(1000, int(v))) for v in bbox]
        citations.append(
            {
                "doc_id": matched["doc_id"],
                "doc_name": matched["doc_name"],
                "page_number": matched["page_number"],
                "image_url": matched["image_url"],
                "bbox": bbox,
                "label": str(cit.get("label") or f"Page {matched['page_number']} Citation"),
                "score": float(matched.get("score", 0.0)),
            }
        )

    # Ensure at least the top retrieved page is cited if pages were found
    if not citations and top_pages:
        p0 = top_pages[0]
        citations.append(
            {
                "doc_id": p0["doc_id"],
                "doc_name": p0["doc_name"],
                "page_number": p0["page_number"],
                "image_url": p0["image_url"],
                "bbox": [100, 100, 900, 900],
                "label": f"Page {p0['page_number']} Reference",
                "score": float(p0.get("score", 0.0)),
            }
        )

    trace = _append_trace(
        state,
        node="generate_answer",
        status="completed",
        summary=f"Generated grounded answer with {len(citations)} visual citation(s)",
        details={"citation_pages": [c["page_number"] for c in citations]},
    )
    return {
        "answer": answer_text,
        "citations": citations,
        "clarifying_question": None,
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Node 6: fallback_clarify
# ---------------------------------------------------------------------------
def fallback_clarify_node(state: AgentState) -> dict:
    """Ask a clarifying question instead of hallucinating after max retries."""
    query = state["query"]
    reason = state.get("relevance_reason", "Insufficient evidence in retrieved pages.")

    clarifying = (
        f"I could not find high-confidence evidence in the uploaded manuals to answer: \"{query}\". "
        f"({reason})\n\n"
        "Could you clarify the exact model/subsystem name, part number, or upload a clearer photo of the component?"
    )

    trace = _append_trace(
        state,
        node="fallback_clarify",
        status="clarification_requested",
        summary="Max CRAG retries reached; requesting user clarification",
        details={"retry_count": state.get("retry_count", 0), "reason": reason},
    )
    return {
        "answer": clarifying,
        "clarifying_question": clarifying,
        "citations": [],
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Conditional Edge Routing
# ---------------------------------------------------------------------------
def route_after_grading(
    state: AgentState,
) -> Literal["generate_answer", "rewrite_query", "fallback_clarify"]:
    """Route based on CRAG confidence and retry budget."""
    if state.get("relevance_confidence") == "HIGH":
        return "generate_answer"
    if state.get("retry_count", 0) < settings.MAX_CRAG_RETRIES:
        return "rewrite_query"
    return "fallback_clarify"


def build_graph():
    """Construct and compile the BlueprintQA LangGraph StateGraph."""
    workflow = StateGraph(AgentState)

    workflow.add_node("router", router_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_relevance", grade_relevance_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("generate_answer", generate_answer_node)
    workflow.add_node("fallback_clarify", fallback_clarify_node)

    workflow.add_edge(START, "router")
    workflow.add_edge("router", "retrieve")
    workflow.add_edge("retrieve", "grade_relevance")
    workflow.add_conditional_edges(
        "grade_relevance",
        route_after_grading,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "fallback_clarify": "fallback_clarify",
        },
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("generate_answer", END)
    workflow.add_edge("fallback_clarify", END)

    return workflow.compile()


schematic_agent = build_graph()


def run_agent(
    query: str,
    image_path: Optional[str] = None,
    doc_id: Optional[str] = None,
) -> AgentState:
    """Invoke the compiled BlueprintQA LangGraph agent."""
    initial_state: AgentState = {
        "query": query,
        "rewritten_query": None,
        "image_path": image_path,
        "doc_id": doc_id,
        "route": "hybrid_rrf",
        "retrieved_pages": [],
        "relevance_confidence": "LOW",
        "relevance_reason": "",
        "retry_count": 0,
        "answer": "",
        "citations": [],
        "clarifying_question": None,
        "trace": [],
    }
    return schematic_agent.invoke(initial_state)
