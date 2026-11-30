"""Nettoyage de texte extrait de PDF et heuristiques de filtrage de pages."""

import html
import re

from src.rag.config import _BACK_MATTER_HEADINGS, MAX_SECTION_CHARS, MAX_SECTION_PAGES


# ---------------------------------------------------------------------------
# Nettoyage bas niveau
# ---------------------------------------------------------------------------


def _normalize_line(s: str) -> str:
    """
    Normalizes a single line of text by stripping whitespace, decoding
    HTML entities, collapsing internal whitespace, removing
    leading/trailing punctuation, and converting to lowercase.

    PARAMETERS
    ----------
        (str) s:
            The input string line to normalize.

    RETURNS
    -------
        (str) return[0]:
            The normalized lowercase string with cleaned whitespace and
            punctuation.

    RAISES
    ------
        None
    """
    s = (s or "").strip()
    s = html.unescape(s)
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" \t\r\n:;-—–")
    return s.lower()


def _split_lines(text: str) -> list[str]:
    # keep non-empty, normalized-ish lines for structural heuristics
    """
    Splits the input text into a list of non-empty lines, normalizing
    whitespace within each line.

    PARAMETERS
    ----------
        (str) text:
            The raw text to split into lines.

    RETURNS
    -------
        (list[str]) return[0]:
            A list of cleaned, non-empty line strings.

    RAISES
    ------
        None
    """
    raw_lines = (text or "").replace("\r", "\n").split("\n")
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw_lines]
    return [ln for ln in lines if ln]


def _clean_text(text: str) -> str:
    """
    Cleans raw PDF-extracted text by unescaping HTML entities, removing
    backslashes, control characters, XML-like tags, base64 runs,
    pipe/box-drawing characters, and typographic ligatures, then rejoins
    hyphenated line breaks, collapses excessive whitespace, and drops
    table-like lines before returning the trimmed result.

    PARAMETERS
    ----------
        (str) text:
            The raw text string to be cleaned.

    RETURNS
    -------
        (str) return[0]:
            The cleaned text with artifacts removed and whitespace
            normalized.

    RAISES
    ------
        None
    """
    if not text:
        return ""

    # Decode HTML entities like "&#xA;" or "&amp;".
    text = html.unescape(text)

    # Remove backslashes — PDF extraction artifacts (ligatures, soft hyphens,
    # escaped chars in embedded font encodings).
    text = text.replace("\\", " ")

    # Drop ASCII control chars except \n and \t.
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)

    # Remove XML-ish tags likely coming from XMP/RDF metadata.
    # We only remove tags starting with a letter/underscore to avoid deleting
    # clinical inequalities like "< 30".
    text = re.sub(
        r"</?[A-Za-z_][A-Za-z0-9_:\-\.]{0,60}[^>]*>",
        " ",
        text,
    )

    # Remove long base64-like runs.
    text = re.sub(r"[A-Za-z0-9+/]{120,}={0,2}", " ", text)

    # Remove pipe / vertical-bar characters (multi-column PDF artifacts /
    # column separators).  Covers ASCII |, broken bar ¦, and all box-drawing
    # vertical lines (U+2502..U+2503, U+250E, U+2510, etc.).
    text = re.sub(r"[│┃┆┊┋┇┎┏┠┡┢┣║╏┃╽╾╿╎╏╼]", " ", text)
    text = text.replace("|", " ").replace("¦", " ")

    # Normalize typographic ligatures to ASCII equivalents.
    # PDFs commonly embed ﬁ, ﬂ, ﬀ, ﬃ, ﬄ — embeddings see these as
    # OOV/uncommon chars, breaking match with plain-text queries.
    text = (
        text.replace("ﬁ", "fi")
        .replace("ﬂ", "fl")
        .replace("ﬀ", "ff")
        .replace("ﬃ", "ffi")
        .replace("ﬄ", "ffl")
        .replace("℔", "lb")
        .replace("℀", "a/a")
        .replace("℁", "a/s")
        .replace("℅", "c/o")
        .replace("℆", "c/u")
        .replace("№", "No")
    )

    # Rejoin hyphenated words broken across line breaks — very common in
    # two-column PDF layouts.  Catches both:
    #   word- \n word   (explicit hyphenation) and
    #   word-\nword     (soft hyphen / zero-width break inside a word).
    # The pattern below removes the newline (and any surrounding spaces)
    # when preceded by a letter-hyphen or hyphen-letter boundary.
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "-", text)
    text = re.sub(r"(?<=\w)\u00ad\s*\n\s*(?=\w)", "", text)

    # Collapse excessive whitespace but keep paragraph breaks roughly.
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r" *\n *", "\n", text)

    # Remove table-like lines (forest plots, score tables, numeric matrices).
    # A line is "table-like" if ≥50% of its tokens are purely numeric OR
    # ≥60% of its tokens are ≤3 characters (data cells), with at least 4 tokens.
    cleaned_lines: list[str] = []
    for ln in text.split("\n"):
        tokens = ln.strip().split()
        if len(tokens) >= 4:
            numeric = sum(
                1
                for t in tokens
                if t.replace(".", "").replace(",", "").replace("%", "").isdigit()
            )
            short = sum(1 for t in tokens if len(t) <= 3)
            if numeric / len(tokens) >= 0.50 or short / len(tokens) >= 0.60:
                continue
        cleaned_lines.append(ln)
    text = "\n".join(cleaned_lines)

    return text.strip()


# ---------------------------------------------------------------------------
# Heuristiques de filtrage de pages
# ---------------------------------------------------------------------------


def _looks_like_gibberish(text: str) -> bool:
    """
    Determines whether a text string is likely gibberish or unusable for
    guideline retrieval based on length, word count, alphabetic ratio, and
    RDF/XMP tokens.

    PARAMETERS
    ----------
        (str) text:
            The input text to inspect for gibberish characteristics.

    RETURNS
    -------
        (bool) return[0]:
            True if the text is considered gibberish or too short/noisy,
            False otherwise.

    RAISES
    ------
        None
    """
    t = (text or "").strip()
    if not t:
        return True

    # Too short is usually useless for guideline retrieval.
    if len(t) < 120:
        return True

    # Word count gate.
    words = re.findall(r"[A-Za-z]{2,}", t)
    if len(words) < 25:
        return True

    # Alphabetic ratio gate: if most characters are not letters, it's likely
    # encoded data.
    alpha = sum(ch.isalpha() for ch in t)
    if alpha / max(len(t), 1) < 0.45:
        return True

    # If the page still contains a lot of RDF/XMP tokens, skip.
    if re.search(r"\b(?:rdf:|xmp|dc:identifier|<rdf)\b", t, re.I):
        return True

    return False


_DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\]\)\"\'>]+", re.I)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def _is_citation_heavy(text: str) -> bool:
    """
    Determines whether the given text appears to be dominated by citations
    or references, based on counts of DOIs, 'et al.' occurrences, years,
    and citation-like line patterns.

    PARAMETERS
    ----------
        (str) text:
            The text content to analyze for citation-heavy
            characteristics.

    RETURNS
    -------
        (bool) return[0]:
            True if the text is considered citation-heavy; False
            otherwise.

    RAISES
    ------
        None
    """
    t = (text or "").strip()
    if len(t) < 200:
        return False

    lines = _split_lines(t)
    if not lines:
        return False

    doi_count = len(_DOI_RE.findall(t))
    etal_count = len(re.findall(r"\bet\s+al\.?\b", t, flags=re.I))
    year_count = len(_YEAR_RE.findall(t))

    cit_line = 0
    for ln in lines:
        n = ln.strip()
        if re.match(r"^(\[\d{1,4}\]|\d{1,4}(?:\.|\)))\s+", n):
            cit_line += 1
            continue
        if _YEAR_RE.search(n) and "," in n and len(n) < 220:
            cit_line += 1

    cit_ratio = cit_line / max(len(lines), 1)

    if doi_count >= 2 and (etal_count >= 2 or year_count >= 6):
        return True
    if cit_ratio >= 0.45 and (year_count >= 8 or etal_count >= 3):
        return True

    return False


def _is_probable_toc_page(text: str) -> bool:
    """
    Determines whether a given page of text is likely a table of contents
    by checking for explicit TOC headings, dotted leaders, and lines
    ending in page numbers.

    PARAMETERS
    ----------
        (str) text:
            The raw text of a page to inspect for table-of-contents
            characteristics.

    RETURNS
    -------
        (bool) return[0]:
            True if the text is probably a table of contents page,
            otherwise False.

    RAISES
    ------
        None
    """
    t = (text or "").strip()
    if len(t) < 200:
        return False
    if re.search(r"\b(table of contents|contents)\b", t, re.I):
        return True

    lines = _split_lines(t)
    if len(lines) < 8:
        return False

    # dotted leaders are a strong signal.
    dotted = sum(1 for ln in lines if re.search(r"\.{5,}", ln))
    if dotted >= 4:
        return True

    # many lines ending with a page number can indicate TOC.
    ends_with_page = sum(
        1 for ln in lines if re.search(r"\s\.{0,10}\s\d{1,3}\s*$", ln) and len(ln) < 140
    )
    if ends_with_page >= 6:
        return True

    return False


def _is_probable_affiliations_page(text: str) -> bool:
    """
    Determines whether a page of extracted text is likely an author
    affiliations page by checking for a minimum length and distinctive
    signals such as emails, ORCID identifiers, correspondence phrases, and
    academic affiliation keywords.

    PARAMETERS
    ----------
        (str) text:
            The raw text content of the page to be classified.

    RETURNS
    -------
        (bool) return[0]:
            True if the text is probably an affiliations page, otherwise
            False.

    RAISES
    ------
        None
    """
    t = (text or "").strip()
    if len(t) < 200:
        return False

    # Many emails/ORCID/correspondence strings strongly indicate author info.
    email_count = len(re.findall(r"\b[\w.\-+]+@[\w\-]+\.[\w\-\.]+\b", t))
    orcid = bool(re.search(r"\bORCID\b", t, re.I))
    corr = bool(re.search(r"\bcorrespondence\b|\bcorresponding author\b", t, re.I))
    affiliation_tokens = len(
        re.findall(
            r"\b(department of|university|hospital|institute|faculty|division of)\b",
            t,
            flags=re.I,
        )
    )

    if email_count >= 2 and (orcid or corr or affiliation_tokens >= 3):
        return True
    if affiliation_tokens >= 8 and (orcid or corr or email_count >= 1):
        return True

    return False


def _find_back_matter_heading_line(
    text: str,
) -> tuple[int | None, str | None]:
    """
    Finds the first line in the given text that looks like a back matter
    heading (e.g., references, bibliography, acknowledgments) and returns
    its line index and normalized heading, or (None, None) if no such
    heading is found.

    PARAMETERS
    ----------
        (str) text:
            The text to scan for a back matter heading line.

    RETURNS
    -------
        (int | None) return[0]:
            A tuple containing the 0-based line number of the detected
            heading (or None) and the normalized heading text (or None).

        (str | None) return[1]:
            A tuple containing the 0-based line number of the detected
            heading (or None) and the normalized heading text (or None).

    RAISES
    ------
        None
    """
    lines = _split_lines(text)
    for i, ln in enumerate(lines):
        n = _normalize_line(ln)
        if not n:
            continue

        # avoid false positives like "see references" or "references are..."
        # We only accept very short lines that equal a known heading.
        if len(n) > 40:
            continue

        if n in _BACK_MATTER_HEADINGS:
            return i, n

        # allow things like "References and notes" / "References (continued)"
        if n.startswith("references") and len(n) <= 30:
            return i, "references"
        if n.startswith("bibliography") and len(n) <= 30:
            return i, "bibliography"
        if n.startswith("acknowledg") and len(n) <= 30:
            return i, "acknowledgments"

    return None, None


# ---------------------------------------------------------------------------
# Détection de titres et découpage hiérarchique (chunking heading-aware)
# ---------------------------------------------------------------------------

# Section labels commonly found in clinical/scientific articles & guidelines.
_NAMED_SECTION_RE = re.compile(
    r"^(introduction|background|methods?|methodology|materials and methods|"
    r"results?|discussion|conclusions?|recommendations?|summary|abstract|"
    r"epidemiology|diagnosis|management|treatment|pharmacological treatment|"
    r"non-pharmacological (?:treatment|management)|risk (?:assessment|"
    r"stratification|factors)|indications?|contra-?indications?|dosage|"
    r"monitoring|follow-?up|prognosis|etiology|pathophysiology)\s*$",
    re.I,
)

# "1." / "1.2" / "3.2.1" style numbering, optionally followed by a title.
_NUMBERED_HEADING_RE = re.compile(
    r"^(?P<num>\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+(?P<title>[A-Z][A-Za-z].{2,80})$"
)

# ALL CAPS short standalone line (common for top-level headings in PDFs).
_ALLCAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 \-/&,]{3,70}$")

# Running header / footer patterns that appear on every page but are not
# real section headings.
_RUNNING_HEADER_PATTERNS = re.compile(
    r"^(article\s+in\s+(press|pressing)|"
    r"journal\s+of\s+\w+|"
    r"\d+\s+(november|december|january|february|march|april|may|june|july|august|september|october)\s+\d{4}|"
    r"volume\s+\d+|"
    r"copyright\s+\d{4}|"
    r"all\s+rights\s+reserved|"
    r"figure\s+legends?|"
    r"(online\s+)?supplement|"
    r"supplementary\s+(material|data|table|figure|file)|"
    r"this\s+article\s+is\s+protected\s+by\s+copyright|"
    r"submitted\s+|"
    r"manuscript\s+no\.|"
    r"running\s+(head|title)|"
    r"word\s+count|"
    r"correspondence\s+|"
    r"conflict(?:s)?\s+of\s+interest|"
    r"author\s+contributions|"
    r"acknowledg(?:ments?|ements?)|"
    r"data\s+sharing|"
    r"trial\s+registration)",
    re.I,
)

# Pattern to detect reference citations that start with a number:
# "1 Author A, Author B, et al." or "1 Author A, Author B, Journal..."
_REFERENCE_LINE_RE = re.compile(
    r"^(?:\d{1,2}[\.\)]?\s+)?[A-Z][A-Za-z]*(?:[-,]\s+[A-Z][A-Za-z]*)+"
    r",?\s+(?:et\s+al\.?|and\s+[A-Z])",
)

# Strong signal that a line is a reference: has more than 3 commas
# (multiple authors) + uppercase word patterns.
_HAS_MANY_COMMA_AUTHORS = re.compile(r"(?:[A-Z][a-z]+,\s+){3,}")

# Words that almost never appear in real section headings but are common
# in body-text sentences that happen to start with a number.
_BODY_TEXT_HEADING_STOPWORDS = re.compile(
    r"\b(?:"
    r"we[\s,]|our[\s,]|this\s+study|these\s+patients|"
    r"patients?\s+(?:were|had|was|received|underwent)|"
    r"was[\s,]|were[\s,]|has\s+been|had\s+been|"
    r"however[,:]|therefore[,:]|although|"
    r"second(?:ly)?[,:]|third(?:ly)?[,:]|fourth(?:ly)?[,:]|"
    r"the\s+(?:percentage|number|majority|presence|absence|"
    r"risk\s+of|rate\s+of|incidence\s+of)|"
    r"as\s+(?:a|an)\s+|in\s+the\s+|after\s+the\s+|"
    r"during\s+the\s+|"
    r"attempted|included|demonstrated|observed|analyzed"
    r")",
    re.I,
)

# Lines that consist mostly of very short tokens (1-3 chars) are usually
# garbled table data, not headings.
_SHORT_TOKEN_RATIO_THRESHOLD = 0.5


def _high_short_token_ratio(text: str) -> bool:
    """
    Determines whether the given text has a high proportion of very short
    tokens (three characters or fewer) relative to a predefined threshold,
    after discarding leading and trailing whitespace.

    PARAMETERS
    ----------
        (str) text:
            The string to analyze for its ratio of short tokens.

    RETURNS
    -------
        (bool) return[0]:
            True if the ratio of short tokens exceeds the threshold and
            the text contains at least three tokens, otherwise False.

    RAISES
    ------
        None
    """
    tokens = text.strip().split()
    if len(tokens) < 3:
        return False
    short = sum(1 for t in tokens if len(t) <= 3)
    return short / len(tokens) > _SHORT_TOKEN_RATIO_THRESHOLD


def _looks_like_reference_citation(text: str) -> bool:
    """
    Determines whether a line of text resembles a reference citation by
    checking for author markers such as 'et al', comma-separated
    capitalized names, or initials followed by surnames.

    PARAMETERS
    ----------
        (str) text:
            The text line to inspect for citation-like patterns.

    RETURNS
    -------
        (bool) return[0]:
            True if the text appears to be a reference citation, otherwise
            False.

    RAISES
    ------
        None
    """
    t = text.strip()
    # Contains "et al" is a dead giveaway
    if re.search(r"\bet\s+al\.?\b", t, re.I):
        return True
    # Multiple comma-separated capitalized words (author names)
    if _HAS_MANY_COMMA_AUTHORS.search(t):
        return True
    # Pattern: initial(s) + surname pattern ("Nicolaides AN, Kakkar VV")
    if re.search(r"\b[A-Z]{2,5}\b,\s+[A-Z][a-z]", t):
        return True
    return False


def _looks_like_body_text_fragment(text: str) -> bool:
    """
    Determines whether the given text fragment appears to be body text by
    checking for the presence of heading stopwords.

    PARAMETERS
    ----------
        (str) text:
            The text fragment to examine.

    RETURNS
    -------
        (bool) return[0]:
            True if the text looks like a body text fragment, False
            otherwise.

    RAISES
    ------
        None
    """
    return bool(_BODY_TEXT_HEADING_STOPWORDS.search(text))


def _looks_like_running_header(text: str) -> bool:
    """
    Determines whether the given text matches a known running header
    pattern.

    PARAMETERS
    ----------
        (str) text:
            The line of text to test for a running header.

    RETURNS
    -------
        (bool) return[0]:
            True if the text matches a running header pattern, otherwise
            False.

    RAISES
    ------
        None
    """
    return bool(_RUNNING_HEADER_PATTERNS.match(text.strip()))


def _detect_heading(line: str) -> dict | None:
    """
    Detects whether a single stripped text line is a section heading and
    returns its normalized text and hierarchy level, or None if the line
    is not a heading.

    PARAMETERS
    ----------
        (str) line:
            The raw text line to inspect for heading patterns.

    RETURNS
    -------
        (dict | None) return[0]:
            A dictionary with keys 'text' and 'level' if the line is
            recognized as a heading, otherwise None.

    RAISES
    ------
        None
    """
    ln = line.strip()
    if not ln or len(ln) > 90:
        return None

    # Reject lines that look like body sentences (end with a period and are
    # long), or that are clearly data/citation lines.
    if ln.endswith((".", ",", ";")) and len(ln) > 40:
        return None

    # Reject known running headers / footers before any other check.
    if _looks_like_running_header(ln):
        return None

    m = _NUMBERED_HEADING_RE.match(ln)
    if m:
        num = m.group("num")
        title = m.group("title").strip()
        level = num.count(".") + 1

        # --- False-positive filters for numbered headings ---
        # Line ending with a hyphen is a page-break fragment, not a heading.
        if title.endswith("-"):
            return None
        # Very short titles (< 6 chars) are rarely real section headings.
        if len(title) < 6:
            return None
        # Lines that look like reference citations
        if _looks_like_reference_citation(f"{num} {title}"):
            return None
        # Lines that read like body-text sentence fragments
        if _looks_like_body_text_fragment(title):
            return None
        # Titles that are all-lowercase (after the first letter) are usually
        # running text fragments, not headings.
        if title[1:].islower() and len(title) < 20:
            return None

        return {"text": f"{num} {title}", "level": min(level, 4)}

    if _NAMED_SECTION_RE.match(ln):
        return {"text": ln.strip().title(), "level": 1}

    if _ALLCAPS_HEADING_RE.match(ln):
        words = ln.split()
        # Avoid false positives on short acronym-only lines (e.g. "DOI",
        # "ICU") which are not real section headings.
        if len(words) >= 3 and len(ln) >= 12:
            # Reject lines that still look like running headers (volume/issue,
            # copyright, etc.)
            if words[0].isdigit():
                return None
            # Reject lines that look like comma-separated table headers
            # (e.g. "COVER I, RE-COVER II, EINSTEIN-DVT, EINSTEIN-")
            if "," in ln and all(len(w.rstrip(",")) <= 6 for w in words):
                return None
            # Reject garbled table content (mostly short tokens)
            if _high_short_token_ratio(ln):
                return None
            return {"text": ln.strip().title(), "level": 1}

    return None


class _Section:
    __slots__ = (
        "path",
        "lines",
        "start_page",
        "end_page",
        "page_kind",
    )

    def __init__(self, path: list[str], start_page: int, page_kind: str):
        """
        Initializes a new _Section instance, storing the section path,
        starting page, page kind, and an initially empty list of lines.

        PARAMETERS
        ----------
            (list[str]) path:
                The hierarchical list of section names or labels that identify
                this section's location.

            (int) start_page:
                The page number on which this section begins.

            (str) page_kind:
                A string describing the type or role of the section's starting
                page, such as 'body', 'toc', or 'front_matter'.

        RETURNS
        -------
            None

        RAISES
        ------
            None
        """
        self.path = list(path)
        self.lines: list[str] = []
        self.start_page = start_page
        self.end_page = start_page
        self.page_kind = page_kind

    @property
    def text(self) -> str:
        """
        Returns the section's text as a single string by joining its lines
        with newlines and stripping surrounding whitespace.

        PARAMETERS
        ----------
            None

        RETURNS
        -------
            (str) return[0]:
                The combined and stripped text of the section.

        RAISES
        ------
            None
        """
        return "\n".join(self.lines).strip()

    @property
    def section_path(self) -> str:
        """
        Returns the hierarchical section path as a string, joining heading
        components with ' > ', or a placeholder when no headings exist.

        PARAMETERS
        ----------
            None

        RETURNS
        -------
            (str) return[0]:
                The section path string, or '(no heading)' if the path is
                empty.

        RAISES
        ------
            None
        """
        return " > ".join(self.path) if self.path else "(no heading)"


def _build_sections_from_pages(
    pages: list[tuple[int, str, str]],
    *,
    min_section_chars: int = 200,
) -> list[dict]:
    """
    Builds a list of section dictionaries from page text by detecting
    headings, accumulating lines into sections, and merging undersized
    sections into adjacent ones.

    PARAMETERS
    ----------
        (list[tuple[int, str, str]]) pages:
            A list of tuples containing page number, page text, and page
            kind for each page.

        (int) min_section_chars:
            (default: 200)
            The minimum number of characters a section must have to be
            kept; smaller sections are merged into the next section.

    RETURNS
    -------
        (list[dict]) return[0]:
            A list of dictionaries, each with keys section_path, text,
            start_page, end_page, and page_kind, representing a cleaned
            section.

    RAISES
    ------
        None
    """
    heading_stack: list[tuple[int, str]] = []  # (level, text)
    sections: list[_Section] = []
    current: _Section | None = None

    for page_num, page_text, page_kind in pages:
        lines = _split_lines(page_text)
        for raw_line in lines:
            heading = _detect_heading(raw_line)

            if heading is not None:
                # Close current section before starting a new one.
                if current is not None and current.lines:
                    sections.append(current)

                # Pop deeper-or-equal levels, then push the new heading.
                while heading_stack and heading_stack[-1][0] >= heading["level"]:
                    heading_stack.pop()
                heading_stack.append((heading["level"], heading["text"]))

                current = _Section(
                    path=[h[1] for h in heading_stack],
                    start_page=page_num,
                    page_kind=page_kind,
                )
                continue

            if current is None:
                current = _Section(
                    path=[h[1] for h in heading_stack],
                    start_page=page_num,
                    page_kind=page_kind,
                )

            # Force-split if section spans too many pages or accumulates
            # too much text (heading detection may have failed →
            # anomalously large chunk otherwise).
            estimated_chars = sum(len(l) for l in current.lines)
            if current.lines and (
                page_num - current.start_page >= MAX_SECTION_PAGES
                or estimated_chars >= MAX_SECTION_CHARS
            ):
                sections.append(current)
                current = _Section(
                    path=(
                        [h[1] for h in heading_stack]
                        if heading_stack
                        else ["(continued)"]
                    ),
                    start_page=page_num,
                    page_kind=page_kind,
                )

            current.end_page = page_num
            current.lines.append(raw_line)

    if current is not None and current.lines:
        sections.append(current)

    # Merge sections that are too small into the *next* section, prefixing
    # their (likely heading-only) text so it isn't lost.
    merged: list[_Section] = []
    pending_text: str = ""
    for sec in sections:
        text = sec.text
        if pending_text:
            text = (pending_text + "\n" + text).strip()
            pending_text = ""

        if len(text) < min_section_chars and sec is not sections[-1]:
            pending_text = text
            continue

        sec.lines = [text] if text else []
        merged.append(sec)

    if pending_text and merged:
        merged[-1].lines = [(merged[-1].text + "\n" + pending_text).strip()]
    elif pending_text and not merged:
        # Whole document was below the threshold: keep it anyway.
        fallback = _Section(path=[], start_page=0, page_kind="body")
        fallback.lines = [pending_text]
        merged.append(fallback)

    return [
        {
            "section_path": sec.section_path,
            "text": sec.text,
            "start_page": sec.start_page,
            "end_page": sec.end_page,
            "page_kind": sec.page_kind,
        }
        for sec in merged
        if sec.text
    ]
