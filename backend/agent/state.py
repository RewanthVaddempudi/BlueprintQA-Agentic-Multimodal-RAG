"""LangGraph AgentState definition for BlueprintQA."""

from typing import Literal, Optional, TypedDict


class Citation(TypedDict):
    """Grounded visual citation pointing to a PDF page and normalized region."""

    doc_id: str
    doc_name: str
    page_number: int
    image_url: str
    bbox: list[int]  # [ymin, xmin, ymax, xmax] normalized 0-1000
    label: str
    score: float


class TraceStep(TypedDict):
    """Single execution step recorded for the UI Agent Trace Panel."""

    node: str
    status: str
    summary: str
    details: dict


class AgentState(TypedDict):
    """State passed between nodes in the BlueprintQA LangGraph StateGraph."""

    query: str
    rewritten_query: Optional[str]
    image_path: Optional[str]
    doc_id: Optional[str]
    route: Literal["visual_search", "bm25_search", "hybrid_rrf"]
    retrieved_pages: list[dict]
    relevance_confidence: Literal["HIGH", "LOW"]
    relevance_reason: str
    retry_count: int
    answer: str
    citations: list[Citation]
    clarifying_question: Optional[str]
    trace: list[TraceStep]
