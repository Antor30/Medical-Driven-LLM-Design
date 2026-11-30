CSV_COLS = [
    "thrombotic_risk",
    "bleeding_risk",
    "duration",
    "molecule",
    "dosage",
    "explanation",
    "refs",
]

# Mapping from possible input key names (lowercase, no underscores/spaces) to canonical keys
_KEY_ALIASES: dict[str, str] = {}
for c in CSV_COLS:
    _KEY_ALIASES[c.replace("_", "").replace(" ", "")] = c
    _KEY_ALIASES[c] = c
# French aliases
for eng, canon in [
    ("risquethrombotique", "thrombotic_risk"),
    ("risque_thrombotique", "thrombotic_risk"),
    ("risquethrombo", "thrombotic_risk"),
    ("thomboticrisk", "thrombotic_risk"),
    ("thombotic_risk", "thrombotic_risk"),
    ("thrombotic", "thrombotic_risk"),
    ("hrombotic", "thrombotic_risk"),
    ("hrombotic_risk", "thrombotic_risk"),
    ("hromboticrisk", "thrombotic_risk"),
    ("risk", "thrombotic_risk"),
    ("risquehemorragique", "bleeding_risk"),
    ("risque_hemorragique", "bleeding_risk"),
    ("bleeding", "bleeding_risk"),
    ("hemorragique", "bleeding_risk"),
    ("duree", "duration"),
    ("duration", "duration"),
]:
    _KEY_ALIASES[eng.lower().replace(" ", "")] = canon

# Aliases used by _try_parse_kv_underscore — canonical names + short French ones
# that won't falsely match as prefixes of longer aliases.
_UNDERSCORE_ALIASES: list[tuple[str, str]] = [(c.lower(), c) for c in CSV_COLS]
_UNDERSCORE_ALIASES.append(("duree", "duration"))
_UNDERSCORE_ALIASES.append(("hrombotic_risk", "thrombotic_risk"))
# Sort by length descending so longest key wins (e.g. "bleeding_risk" before "duree")
_UNDERSCORE_ALIASES.sort(key=lambda x: -len(x[0]))


def _first_meaningful_line(text: str) -> str | None:
    """
    Returns the first non-empty line in the input text that does not start
    with a triple backtick code fence, or None if no such line exists.

    PARAMETERS
    ----------
        (str) text:
            The input text to scan for the first meaningful line.

    RETURNS
    -------
        (str | None) return[0]:
            The first non-empty line that does not start with triple
            backticks, or None if no such line exists.

    RAISES
    ------
        None
    """
    for ln in text.splitlines():
        stripped = ln.strip()
        if not stripped:
            continue
        if stripped.startswith("```"):
            continue
        return stripped
    return None


def _try_parse_kv(text: str) -> dict | None:
    """
    Attempts to parse key-value pairs from a comma-separated string,
    returning a dict of normalized keys to values, or None if no pairs are
    found or the text looks like positional CSV.

    PARAMETERS
    ----------
        (str) text:
            The raw text to parse for key-value pairs.

    RETURNS
    -------
        (dict | None) return[0]:
            A dictionary mapping normalized keys to values, or None if
            parsing fails or no pairs are found.

    RAISES
    ------
        None
    """
    import re

    # Skip if this looks like positional CSV (first token is LOW/HIGH or digit)
    first_comma = text.find(",")
    first_token = text[:first_comma] if first_comma != -1 else text
    first_token = first_token.strip()
    if first_token.upper() in {"LOW", "HIGH"} or first_token.isdigit():
        return None
    # Split on commas (NOT semicolons, which appear in explanation text)
    parts = re.split(r"\s*,\s*", text)
    # Further split space-separated pairs within each part
    tokens: list[str] = []
    for pt in parts:
        pt = pt.strip()
        if not pt:
            continue
        sub = re.split(r"\s+(?=[a-zA-Z_]+\s*[=:])", pt)
        tokens.extend(s.strip() for s in sub if s.strip())

    result: dict[str, str] = {}
    for part in tokens:
        for sep in ("=", ":"):
            if sep in part:
                k, v = part.split(sep, 1)
                k = k.strip().lower().replace(" ", "")
                v = v.strip()
                if k in _KEY_ALIASES:
                    result[_KEY_ALIASES[k]] = v
                    break
    return result if result else None


def _normalise_key(s: str) -> str:
    """
    Normalises a key string by stripping surrounding whitespace,
    converting to lowercase, and removing all spaces and underscores.

    PARAMETERS
    ----------
        (str) s:
            The raw key string to normalise.

    RETURNS
    -------
        (str) return[0]:
            The normalised key string with no leading/trailing whitespace,
            all lowercase, and no spaces or underscores.

    RAISES
    ------
        None
    """
    return s.strip().lower().replace(" ", "").replace("_", "")


def _try_parse_kv_underscore(text: str) -> dict | None:
    """
    Attempts to parse underscore-separated key-value pairs from the given
    text, returning a dictionary of normalized keys to values, or None if
    no valid pairs are found.

    PARAMETERS
    ----------
        (str) text:
            The raw text to scan for underscore-style key-value pairs.

    RETURNS
    -------
        (dict | None) return[0]:
            A dictionary mapping normalized keys to extracted values if at
            least one valid pair is found, otherwise None.

    RAISES
    ------
        None
    """
    parts = [p.strip() for p in text.replace(";", ",").split(",")]
    result: dict[str, str] = {}

    _RISK_KEYS = {"thrombotic_risk", "bleeding_risk"}

    for part in parts:
        if not part:
            continue
        part_lower = part.lower()
        for alias, canon in _UNDERSCORE_ALIASES:
            if part_lower.startswith(alias):
                suffix = part[len(alias) :]
                if suffix.startswith("_") and len(suffix) > 1:
                    value = suffix[1:].strip()
                    if not value or canon in result:
                        break
                    # For risk keys, reject values that don't look like a risk
                    # level (e.g. "thrombotic_risk_STOP" is a model confusion,
                    # not a meaningful key-value pair).
                    if canon in _RISK_KEYS:
                        v_low = value.lower()
                        if not any(x in v_low for x in ("high", "low", ">", "<")):
                            break
                    result[canon] = value
                    break
    return result if result else None


def _try_parse_kv_commas(text: str) -> dict | None:
    """
    Parses a string of comma- or semicolon-separated key-value pairs,
    normalising keys and resolving aliases, and returns a dictionary of
    the parsed pairs, or None if no valid pairs are found.

    PARAMETERS
    ----------
        (str) text:
            The input string to parse; it may contain key-value pairs
            separated by commas or semicolons.

    RETURNS
    -------
        (dict | None) return[0]:
            A dictionary mapping resolved key names to their string values
            if at least one valid pair is found; otherwise None.

    RAISES
    ------
        None
    """
    parts = [p.strip() for p in text.replace(";", ",").split(",")]
    result: dict[str, str] = {}
    i = 0
    while i < len(parts):
        key = _normalise_key(parts[i])
        if key in _KEY_ALIASES and i + 1 < len(parts):
            next_norm = _normalise_key(parts[i + 1])
            if next_norm not in _KEY_ALIASES:
                result[_KEY_ALIASES[key]] = parts[i + 1]
                i += 2
                continue
        i += 1
    return result if result else None


def _is_header_line(text: str) -> bool:
    """
    Determines whether a given text line appears to be a CSV header by
    checking if at least all but one of its comma- or semicolon-separated
    parts match known key aliases.

    PARAMETERS
    ----------
        (str) text:
            The line of text to inspect for header-like content.

    RETURNS
    -------
        (bool) return[0]:
            True if the line is considered a header line, otherwise False.

    RAISES
    ------
        None
    """
    parts = [p.strip() for p in text.replace(";", ",").split(",")]
    if len(parts) < 2:
        return False
    known = 0
    for p in parts:
        if _normalise_key(p) in _KEY_ALIASES:
            known += 1
    return known >= max(2, len(parts) - 1)


def clean_raw_output(raw_output: str) -> str:
    """
    Extracts the first CSV line found in the raw output, or returns the
    original raw output if no CSV line is detected.

    PARAMETERS
    ----------
        (str) raw_output:
            The raw text output from an LLM that may contain a CSV line
            along with other text.

    RETURNS
    -------
        (str) return[0]:
            The detected CSV line as a string, or the original raw_output
            when no CSV line is found.

    RAISES
    ------
        None
    """
    csv_line = _find_csv_line(raw_output)
    return csv_line if csv_line is not None else raw_output


def _find_csv_line(text: str) -> str | None:
    """
    Searches the given text for the first line that contains CSV data
    beginning with 'HIGH,' or 'LOW,' after stripping any leading XML-like
    tags, and returns that cleaned line.

    PARAMETERS
    ----------
        (str) text:
            The raw text to scan line by line for a CSV line starting with
            HIGH, or LOW,.

    RETURNS
    -------
        (str | None) return[0]:
            The cleaned CSV line if found, otherwise None.

    RAISES
    ------
        None
    """
    import re

    for ln in text.splitlines():
        stripped = ln.strip()
        # Strip ALL leading XML-like tags to get clean content
        cleaned = re.sub(r"^(<[^>]+>)+", "", stripped).strip()
        if cleaned.upper().startswith("HIGH,") or cleaned.upper().startswith("LOW,"):
            return cleaned
        # Also check if the CSV starts right after the last tag (same line)
        idx = stripped.rfind(">")
        if idx != -1:
            after_tag = stripped[idx + 1 :].strip()
            if after_tag.upper().startswith("HIGH,") or after_tag.upper().startswith(
                "LOW,"
            ):
                return after_tag
    return None


def _strip_triple_quotes(text: str) -> str:
    """
    Removes triple double quotes from the input text, replacing them with
    single double quotes and removing any standalone triple-quote lines.

    PARAMETERS
    ----------
        (str) text:
            The string from which triple double quotes should be stripped.

    RETURNS
    -------
        (str) return[0]:
            The modified string with triple double quotes replaced or
            removed.

    RAISES
    ------
        None
    """
    import re

    text = re.sub(r'"""', '"', text)
    # Also handle single bare triple-quote on its own
    text = re.sub(r'^\s*"""\s*$', "", text, flags=re.MULTILINE)
    return text


def _try_parse_positional(text: str) -> dict | None:
    """
    Attempts to parse a flattened positional string into a dictionary of
    CSV columns, returning None if fewer than five values are present
    after splitting.

    PARAMETERS
    ----------
        (str) text:
            The raw positional string to parse, typically containing
            comma- or newline-separated values.

    RETURNS
    -------
        (dict | None) return[0]:
            A dictionary mapping CSV column names to parsed values if
            parsing succeeds, otherwise None.

    RAISES
    ------
        None
    """
    flat = text.replace("\n", ",").replace("\r", "")
    parts = [p.strip() for p in flat.split(",", 6)]

    if len(parts) < 5:
        return None

    while len(parts) < 7:
        parts.append("")

    if parts[0].upper() not in {"LOW", "HIGH"}:
        parts = parts[1:8]
    else:
        parts = parts[:7]

    return dict(zip(CSV_COLS, parts))


def _try_parse_freeform(text: str) -> dict | None:
    """
    Attempts to extract explicitly labelled clinical fields from freeform
    text, returning a dictionary of found values or None if no labelled
    values are present.

    PARAMETERS
    ----------
        (str) text:
            The raw freeform text to scan for labelled values such as
            thrombotic risk, bleeding risk, duration, molecule, and
            dosage.

    RETURNS
    -------
        (dict | None) return[0]:
            A dictionary mapping recognised field names to their extracted
            string values, or None if no labelled values were found.

    RAISES
    ------
        None
    """
    result: dict[str, str] = {}

    # Only extract when explicitly labelled, never guess from bare words
    pairs = [
        (
            r"(?:thrombotic[_\s]*risk|risque[_\s]*thrombotique|risque[_\s]*thrombo|thrombotic)[:=]\s*(\w+)",
            "thrombotic_risk",
        ),
        (
            r"(?:bleeding[_\s]*risk|risque[_\s]*hemorragique|bleeding|hemorragique)[:=]\s*(\w+)",
            "bleeding_risk",
        ),
        (r"(?:duree|duration)[:=]\s*(\w+)", "duration"),
        (r"(?:molecule)[:=]\s*(\w+)", "molecule"),
        (r"(?:dosage)[:=]\s*(\w+)", "dosage"),
    ]
    for pattern, key in pairs:
        m = _extract_value(text, pattern)
        if m:
            result[key] = m

    return result if result else None


def _extract_value(text: str, pattern: str) -> str | None:
    """
    Searches the given text for the specified regular expression pattern
    and returns the first capture group, stripped and uppercased, if a
    match is found.

    PARAMETERS
    ----------
        (str) text:
            The string to search within.

        (str) pattern:
            The regular expression pattern to search for; it must contain
            at least one capture group.

    RETURNS
    -------
        (str | None) return[0]:
            The stripped and uppercased content of the first capture group
            if a match is found, otherwise None.

    RAISES
    ------
        None
    """
    import re

    m = re.search(pattern, text, re.IGNORECASE)
    return m.group(1).strip().upper() if m else None


def _try_parse_multiline_kv(text: str) -> dict | None:
    """
    Parses a multiline string of comma-separated key-value pairs into a
    dictionary, normalising keys and resolving aliases, or returns None if
    no valid pairs are found.

    PARAMETERS
    ----------
        (str) text:
            The multiline string to parse, where each non-empty,
            non-code-fence line is expected to contain a key and value
            separated by a comma.

    RETURNS
    -------
        (dict | None) return[0]:
            A dictionary mapping normalised and alias-resolved keys to
            their stripped values, or None if no key-value pairs could be
            extracted.

    RAISES
    ------
        None
    """
    result: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("```"):
            continue
        idx = line.find(",")
        if idx == -1:
            continue
        key = line[:idx].strip()
        value = line[idx + 1 :].strip()
        norm = _normalise_key(key)
        if norm in _KEY_ALIASES:
            result[_KEY_ALIASES[norm]] = value
    return result if result else None


def _skip_header_lines(text: str) -> str:
    """
    Removes header lines from the given text while preserving blank lines
    and code fence markers, returning the remaining lines joined together.

    PARAMETERS
    ----------
        (str) text:
            The raw multi-line text from which header lines should be
            skipped.

    RETURNS
    -------
        (str) return[0]:
            The input text with detected header lines removed, but with
            blank lines and code fence lines preserved.

    RAISES
    ------
        None
    """
    lines = text.splitlines()
    kept = []
    for ln in lines:
        stripped = ln.strip()
        if not stripped or stripped.startswith("```"):
            kept.append(ln)
        elif _is_header_line(stripped):
            continue
        else:
            kept.append(ln)
    return "\n".join(kept)


def parse_llm_output_csv_with_explanation(raw_output: str) -> dict:
    """
    Parses raw LLM output into a structured dictionary of CSV columns,
    using multiple fallback strategies to extract key-value pairs,
    positional fields, and freeform explanations.

    PARAMETERS
    ----------
        (str) raw_output:
            The raw text output from the language model to be parsed.

    RETURNS
    -------
        (dict) return[0]:
            A dictionary mapping CSV column names to extracted values;
            missing fields are set to None.

    RAISES
    ------
        None
    """
    parsed = {col: None for col in CSV_COLS}

    if not raw_output:
        return parsed

    text = _strip_triple_quotes(raw_output.strip())
    text = _skip_header_lines(text)

    first_line = _find_csv_line(text)
    if first_line is None:
        first_line = _first_meaningful_line(text)
    if not first_line:
        return parsed

    # Strategy 1: try key=value parsing on the first line
    kv = _try_parse_kv(first_line)
    if kv:
        parsed.update(kv)

    # Strategy 1a: try key_value (underscore separator) on the first line
    if any(v is None for v in parsed.values()):
        # Only attempt underscore parsing if the first non-empty token looks
        # like it starts with a known key alias — avoids false matches inside
        # positional CSV lines (e.g. "duration_6_months" as a bare field value).
        _tokens = [t.strip() for t in first_line.replace(";", ",").split(",")]
        _first = next((t for t in _tokens if t), "").lower()
        _starts_with_key = any(_first.startswith(a) for a, _ in _UNDERSCORE_ALIASES)
        if _starts_with_key:
            kv_under = _try_parse_kv_underscore(first_line)
            if kv_under:
                for k, v in kv_under.items():
                    if parsed.get(k) is None:
                        parsed[k] = v

    # Strategy 1b: try key,value (no =/: separator) on the first line
    if any(v is None for v in parsed.values()):
        kv_comma = _try_parse_kv_commas(first_line)
        if kv_comma:
            for k, v in kv_comma.items():
                if parsed.get(k) is None:
                    parsed[k] = v

    # Strategy 1c: try multi-line key,value pairs (one pair per line)
    # Handles formats like:
    #   thrombotic_risk,HIGH
    #   bleeding_risk,LOW
    #   duree,continue
    if any(v is None for v in parsed.values()):
        ml_kv = _try_parse_multiline_kv(text)
        if ml_kv:
            for k, v in ml_kv.items():
                if parsed.get(k) is None:
                    parsed[k] = v

    # Strategy 2: fill remaining fields from first line using proper CSV parsing
    def _is_kv_part(part: str) -> bool:
        for sep in ("=", ":"):
            if sep in part:
                k, _ = part.split(sep, 1)
                if _normalise_key(k) in _KEY_ALIASES:
                    return True
        return False

    core_ok = all(
        parsed.get(k) is not None
        for k in ("thrombotic_risk", "bleeding_risk", "duration")
    )
    if not core_ok and any(v is None for v in parsed.values()):
        import csv as _csv
        import io as _io

        try:
            csv_fields = next(_csv.reader(_io.StringIO(first_line)))
        except StopIteration:
            csv_fields = []
        csv_fields = [f.strip() for f in csv_fields]

        bare: list[str] = []
        for p in csv_fields:
            if not p:
                continue
            if not _is_kv_part(p) and _normalise_key(p) not in _KEY_ALIASES:
                bare.append(p)
        if bare:
            if bare[0].isdigit():
                bare = bare[1:]
            remaining = [k for k in CSV_COLS if parsed.get(k) is None]
            for k, v in zip(remaining, bare):
                if _normalise_key(v) not in _KEY_ALIASES or k in (
                    "explanation",
                    "refs",
                ):
                    parsed[k] = v

    # Strategy 2b: extract explanation/refs from text beyond the first line
    # Only applies when explanation is still missing (avoids grabbing thinking/reasoning as refs)
    if parsed.get("explanation") is None:
        lines = text.splitlines()
        if len(lines) > 1:
            rest = "\n".join(lines[1:]).strip()
            if rest:
                parsed["explanation"] = rest

    # Strategy 2c: fallback positional parse on full text (handles one-field-per-line)
    if any(v is None for v in parsed.values()):
        pos = _try_parse_positional(text)
        if pos:
            for k, v in pos.items():
                if parsed.get(k) is None:
                    parsed[k] = v

    # Strategy 3: fallback regex on the entire text
    if any(v is None for v in parsed.values()):
        fb = _try_parse_freeform(text)
        if fb:
            for k, v in fb.items():
                if parsed.get(k) is None:
                    parsed[k] = v

    return parsed
