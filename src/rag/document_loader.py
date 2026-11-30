"""Chargement des documents depuis le disque vers des objets LlamaIndex Document.

Les PDF sont d'abord nettoyés et filtrés page par page (gibberish, TOC,
affiliations, back-matter), puis reconstruits en *sections* heading-aware
(via text_cleaning._build_sections_from_pages) plutôt qu'en un Document par
page. Cela permet à une section logique (ex: "3.2 First-line agents") de
rester intacte même si elle s'étend sur plusieurs pages, et donne au
retriever un chemin hiérarchique (section_path) à exploiter.

L'extraction utilise PyMuPDF (fitz) avec une détection multi-colonnes par
positionnement de blocs, évitant les artefacts de concaténation ligne par
ligne que produisent les extracteurs naïfs sur les PDF à 2 colonnes.
"""

from pathlib import Path
from typing import Iterable

import fitz
from llama_index.core import Document

from .config import MIN_SECTION_CHARS
from .text_cleaning import (
    _build_sections_from_pages,
    _clean_text,
    _find_back_matter_heading_line,
    _is_citation_heavy,
    _is_probable_affiliations_page,
    _is_probable_toc_page,
    _looks_like_gibberish,
    _split_lines,
)


def _iter_files(doc_dir: Path) -> Iterable[Path]:
    """
    Yields all non-hidden files under the given directory recursively in
    sorted order.

    PARAMETERS
    ----------
        (Path) doc_dir:
            The root directory to search for files.

    RETURNS
    -------
        (Iterable[Path]) return[0]:
            An iterable of Path objects for each non-hidden file found.

    RAISES
    ------
        None
    """
    for p in sorted(doc_dir.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            yield p


def _guess_doc_type(section_paths: list[str]) -> str:
    """
    Infers the document type by checking the joined section paths for
    keywords typical of research articles or clinical guidelines.

    PARAMETERS
    ----------
        (list[str]) section_paths:
            A list of section heading strings from the document, used to
            detect the document type.

    RETURNS
    -------
        (str) return[0]:
            The guessed document type as a string: 'article', 'guideline',
            or 'unknown'.

    RAISES
    ------
        None
    """
    joined = " ".join(section_paths).lower()
    imrad_hits = sum(
        kw in joined for kw in ("methods", "results", "discussion", "abstract")
    )
    if imrad_hits >= 2:
        return "article"
    if "recommendation" in joined or "guideline" in joined:
        return "guideline"
    return "unknown"


def _extract_page_text(page: fitz.Page) -> str:
    """
    Extracts readable text from a PDF page by reconstructing block text
    from spans and sorting blocks into single- or multi-column reading
    order.

    PARAMETERS
    ----------
        (Page) page:
            The PyMuPDF Page object from which to extract text.

    RETURNS
    -------
        (str) return[0]:
            The extracted text as a string, with blocks ordered by reading
            position; an empty string if no usable text blocks are found.

    RAISES
    ------
        None
    """
    blocks = page.get_text("dict")["blocks"]

    def _block_text(block: dict) -> str:
        """Reconstruct block text with spaces between spans positioned apart."""
        buf: list[str] = []
        prev_x1: float | None = None
        for line in block["lines"]:
            for span in line["spans"]:
                t = span["text"]
                x0 = span["bbox"][0]
                # Insert space when spans are separated by a visible gap (>1 px)
                # indicating a word boundary (PDFs often omit space glyphs).
                if prev_x1 is not None and x0 > prev_x1 + 1:
                    buf.append(" ")
                buf.append(t)
                prev_x1 = span["bbox"][2]
            buf.append("\n")
            prev_x1 = None
        return "".join(buf).strip()

    entries: list[tuple[float, float, float, str]] = []
    for b in blocks:
        if b["type"] != 0:
            continue
        x0, y0, x1, _ = b["bbox"]
        text = _block_text(b)
        if len(text) < 3:
            continue
        entries.append((x0, y0, x1 - x0, text))

    if not entries:
        return ""

    page_w = page.rect.width

    full: list[tuple[float, str]] = []
    left: list[tuple[float, str]] = []
    right: list[tuple[float, str]] = []

    for x0, y0, w, t in entries:
        if w > page_w * 0.6:
            full.append((y0, t))
        elif x0 < page_w / 2:
            left.append((y0, t))
        else:
            right.append((y0, t))

    full.sort(key=lambda x: x[0])
    left.sort(key=lambda x: x[0])
    right.sort(key=lambda x: x[0])

    # Right column is too sparse ⇒ treat page as single column
    if len(right) < 3 and sum(len(t) for _, t in right) < 100:
        combined = sorted(full + left + right, key=lambda x: x[0])
        return "\n".join(t for _, t in combined)

    # Multi-column reading order: full-width blocks at y, then left col, then right col
    ordered: list[tuple[float, str]] = list(full)
    ordered.extend((y, t) for y, t in left)
    ordered.extend((y + page.rect.height, t) for y, t in right)
    ordered.sort(key=lambda x: x[0])

    return "\n".join(t for _, t in ordered)


def _load_pdf_sections(path: Path) -> list[Document]:
    """
    Loads a PDF file, cleans and filters its pages, reconstructs
    heading-aware sections, and returns them as Document objects with
    metadata.

    PARAMETERS
    ----------
        (Path) path:
            The path to the PDF file to load.

    RETURNS
    -------
        (list[Document]) return[0]:
            A list of Document objects representing the extracted
            sections, or an empty list if the PDF is unreadable or no
            valid sections are found.

    RAISES
    ------
        None
    """
    try:
        doc = fitz.open(str(path))
    except Exception as e:
        print(f"[rag] Skip unreadable PDF: {path} ({e})")
        return []

    pdf_title = None
    try:
        meta = doc.metadata or {}
        pdf_title = (meta.get("title") or "").strip() or None
    except Exception:
        pdf_title = None
    if not pdf_title:
        pdf_title = path.stem

    page_count = 0
    try:
        page_count = len(doc)
    except Exception:
        page_count = 0

    # ---- Pass 1: page-level cleaning & filtering (unchanged heuristics) ----
    kept_pages: list[tuple[int, str, str]] = []
    skip_rest_of_pdf = False

    for i, page in enumerate(doc, start=1):
        if skip_rest_of_pdf:
            break

        raw = ""
        try:
            raw = _extract_page_text(page) or ""
        except Exception:
            raw = ""

        cleaned = _clean_text(raw)
        if _looks_like_gibberish(cleaned):
            continue

        if i <= 3:
            if _is_probable_toc_page(cleaned):
                continue
            if _is_probable_affiliations_page(cleaned):
                continue

        heading_idx, _heading = _find_back_matter_heading_line(cleaned)
        page_kind = "body"
        if heading_idx is not None:
            page_kind = "back_matter"
            lines = _split_lines(cleaned)
            kept = "\n".join(lines[:heading_idx]).strip()
            skip_rest_of_pdf = True
            if not kept or _looks_like_gibberish(kept):
                continue
            cleaned = kept

        if _is_citation_heavy(cleaned):
            if page_count and i >= int(page_count * 0.6):
                skip_rest_of_pdf = True
            continue

        kept_pages.append((i, cleaned, page_kind))

    if not kept_pages:
        return []

    # ---- Pass 2: heading-aware section reconstruction across pages ----
    sections = _build_sections_from_pages(
        kept_pages, min_section_chars=MIN_SECTION_CHARS
    )
    doc_type = _guess_doc_type([s["section_path"] for s in sections])

    docs: list[Document] = []
    for sec in sections:
        docs.append(
            Document(
                text=sec["text"],
                metadata={
                    "file_name": path.name,
                    "file_path": str(path),
                    "page_number": sec["start_page"],
                    "page_range": (
                        f"{sec['start_page']}-{sec['end_page']}"
                        if sec["end_page"] != sec["start_page"]
                        else str(sec["start_page"])
                    ),
                    "page_count": page_count or None,
                    "doc_title": pdf_title,
                    "source_type": "pdf",
                    "page_kind": sec["page_kind"],
                    "section_path": sec["section_path"],
                    "doc_type": doc_type,
                },
            )
        )

    return docs


def _load_documents_from_dir(doc_dir: Path) -> list[Document]:
    """
    Loads all supported documents from the given directory by iterating
    over its files, extracting text from PDFs and reading text/markdown
    files, while skipping unsupported or unreadable files.

    PARAMETERS
    ----------
        (Path) doc_dir:
            The directory path to scan for document files.

    RETURNS
    -------
        (list[Document]) return[0]:
            A list of Document objects created from the supported files
            found in the directory.

    RAISES
    ------
        None
    """
    docs: list[Document] = []

    for path in _iter_files(doc_dir):
        ext = path.suffix.lower()

        if ext == ".pdf":
            docs.extend(_load_pdf_sections(path))

        elif ext in {".txt", ".md"}:
            try:
                raw = path.read_text(encoding="utf-8", errors="ignore")
            except Exception as e:
                print(f"[rag] Skip unreadable text file: {path} ({e})")
                continue

            cleaned = _clean_text(raw)
            if _looks_like_gibberish(cleaned):
                continue

            docs.append(
                Document(
                    text=cleaned,
                    metadata={
                        "file_name": path.name,
                        "file_path": str(path),
                        "doc_title": path.stem,
                        "source_type": "text",
                        "section_path": "(no heading)",
                        "doc_type": "unknown",
                    },
                )
            )
        else:
            # For now, ignore other formats to avoid indexing binary internals.
            continue

    return docs
