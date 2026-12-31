"""PDF-to-image converter and embedded text extractor using PyMuPDF."""

from dataclasses import dataclass, asdict
from pathlib import Path
import re
import pymupdf

from config import settings


@dataclass
class PageRecord:
    """Metadata and content for a single rendered PDF page."""

    doc_id: str
    doc_name: str
    page_number: int  # 1-indexed
    image_path: str
    image_url: str
    text: str
    width: int
    height: int

    def to_dict(self) -> dict:
        return asdict(self)


def _clean_text(raw: str) -> str:
    """Normalize whitespace while preserving part codes and line breaks."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
    return "\n".join(line for line in lines if line)


def process_pdf(pdf_path: Path, doc_id: str, doc_name: str) -> list[PageRecord]:
    """Render each page of a PDF to PNG and extract embedded text metadata."""
    output_dir = settings.PAGES_DIR / doc_id
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[PageRecord] = []
    zoom = settings.PDF_RENDER_DPI / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    with pymupdf.open(str(pdf_path)) as doc:
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            filename = f"page_{idx:04d}.png"
            image_path = output_dir / filename
            pix.save(str(image_path))

            extracted_text = _clean_text(page.get_text("text") or "")

            records.append(
                PageRecord(
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page_number=idx,
                    image_path=str(image_path.resolve()),
                    image_url=f"/static/pages/{doc_id}/{filename}",
                    text=extracted_text,
                    width=pix.width,
                    height=pix.height,
                )
            )

    return records
