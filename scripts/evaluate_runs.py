from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "parsed_outputs"
OUT_DIR = REPO_ROOT / "out"
DEFAULT_Y_FILE = "Y_main_analysis.csv"

EXPORT_COLS = [
    "case_id",
    "thrombotic_risk",
    "bleeding_risk",
    "duration",
    "molecule",
    "dosage",
    "explanation",
    "refs",
]


def _safe_text(value) -> str:
    """
    Converts a value to a cleaned non-empty string, treating missing or
    null-like values as empty strings.

    PARAMETERS
    ----------
        (Any) value:
            The value to be converted to a safe text string.

    RETURNS
    -------
        (str) return[0]:
            The cleaned string, or an empty string if value is NaN/None or
            stringifies to 'nan'/'none'.

    RAISES
    ------
        None
    """
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none"}:
        return ""
    return text


def _norm_generic(s):
    """
    Normalizes a generic input value by converting it to a lowercase
    stripped string, or an empty string if the input is NaN.

    PARAMETERS
    ----------
        (Any) s:
            The value to normalize; may be any type, including NaN.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    if pd.isna(s):
        return ""
    return str(s).strip().lower()


def _norm_risk(s):
    """
    Normalizes a raw risk value into a canonical 'high' or 'low' label,
    falling back to the generic normalized text when no risk mapping
    applies.

    PARAMETERS
    ----------
        (Any) s:
            The raw risk value to normalize, typically a string or value
            convertible by _norm_generic.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    t = _norm_generic(s)
    if t in {"high", "h", "1", "true", "yes"}:
        return "high"
    if t in {"low", "l", "0", "false", "no"}:
        return "low"
    if "high" in t:
        return "high"
    if "low" in t:
        return "low"
    if ">" in t:
        return "high"
    if "<" in t:
        return "low"
    return t


def _norm_duration(s):
    """
    Normalizes a raw duration string to a canonical value, mapping
    continuation/indefinite terms to 'continue', discontinuation terms and
    numeric time-unit durations to 'stop', and otherwise returning the
    normalized text.

    PARAMETERS
    ----------
        (Any) s:
            The raw duration value to normalize.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    t = _norm_generic(s)
    if t in {"continue", "indefinite", "ongoing", "yes"}:
        return "continue"
    if t in {"stop", "stopped", "no", "discontinue", "discontinued"}:
        return "stop"
    if re.search(r"\d", t) and re.search(
        r"(month|week|year|day|semaine|mois|jour|an)", t, re.I
    ):
        return "stop"
    return t


def _norm_molecule(s):
    """
    Normalizes a raw molecule or anticoagulant name into a canonical
    category such as 'doac', 'vka', 'lmwh', 'aspirin', or 'none', falling
    back to the cleaned original text when no known category matches.

    PARAMETERS
    ----------
        (Any) s:
            The raw value to normalize, typically a string or other value
            that will be converted to text.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    t = _norm_generic(s)
    if not t:
        return ""
    if t in {"continue", "stop", "stopped", "ongoing", "indefinite"}:
        return "none"
    if any(
        x in t
        for x in ["apix", "rivar", "dabig", "edox", "doac", "naco", "aod", "endoxa"]
    ):
        return "doac"
    if any(
        x in t
        for x in [
            "warfar",
            "fluind",
            "coumad",
            "avk",
            "vka",
            "antivit",
            "previsc",
            "sintrom",
            "acenocoumar",
        ]
    ):
        return "vka"
    if any(
        x in t
        for x in [
            "lmwh",
            "hbpm",
            "enox",
            "daltep",
            "tinzap",
            "hepar",
            "fragmin",
            "nadropar",
            "faxiparin",
        ]
    ):
        return "lmwh"
    if "aspirin" in t or "asa" in t:
        return "aspirin"
    if t in {"none", "no", "na", "n/a", "null", "rien"}:
        return "none"
    return t


def _norm_dosage(s, molecule=None):
    """
    Normalizes a dosage string into a canonical category such as
    half_dose, full_dose, none, or the original normalized text, using
    optional molecule context to interpret numeric doses.

    PARAMETERS
    ----------
        (Any) s:
            The raw dosage string to normalize.

        (Any) molecule:
            (default: None)
            Optional normalized molecule name used to apply
            molecule-specific dose interpretation rules.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    t = _norm_generic(s)
    if not t:
        return ""

    if re.search(
        r"\bhalf\b|demi[-\s_]?dose|moiti[ée][-\s_]?dose|"
        r"dose[-\s_]?r[ée]duite|low[-\s_]?dose|r[ée]duit",
        t,
    ):
        return "half_dose"

    if re.search(
        r"\bfull\b|plein[es]?[-\s_]?dose|standard|complet[ée]?|dose[-\s_]?normale",
        t,
    ):
        return "full_dose"

    mol = _norm_generic(molecule) if molecule else None

    if mol == "doac":
        m = re.search(r"(\d+(?:\.\d+)?)\s*mg", t, re.I)
        if m:
            val = float(m.group(1))
            if val == 2.5:
                return "half_dose"
            if val == 5:
                return "full_dose"
            if val in (10, 15, 20):
                return "full_dose"
            if val == 30:
                return "half_dose"
            if val == 60:
                return "full_dose"
            if val == 110:
                return "half_dose"
            if val == 150:
                return "full_dose"
        if re.search(r"\d+\s*mg", t, re.I):
            return "full_dose"

    if mol == "lmwh" and re.search(r"\d+\s*(?:iu|ui)", t, re.I):
        return "full_dose"

    if mol == "vka" and re.search(r"\d+\s*mg", t, re.I):
        return "full_dose"

    if t in {"none", "no", "na", "n/a", "null", "0", "zero", "aucun"}:
        return "none"

    return t


_DOC_REF_RE = re.compile(r"\[Doc\s*(\d+(?:\s*[,;]\s*(?:Doc\s*)?\d+)*)\]", re.IGNORECASE)
_DOC_REF_CLEAN = re.compile(r"\s*\[Doc[^\]]*\]", re.IGNORECASE)


def _extract_doc_nums(text: str) -> list[int]:
    """
    Finds all document reference numbers contained in the input text and
    returns them as a sorted list of unique integers.

    PARAMETERS
    ----------
        (str) text:
            The raw text to scan for document reference numbers.

    RETURNS
    -------
        (list[int]) return[0]:
            A sorted list of unique integer document numbers extracted
            from the text.

    RAISES
    ------
        None
    """
    nums: set[int] = set()
    for match in _DOC_REF_RE.finditer(text):
        content = match.group(1)
        for part in re.split(r"[,;]\s*", content):
            raw = part.strip().lower().replace("doc", "").strip()
            if raw.isdigit():
                nums.add(int(raw))
    return sorted(nums)


def _strip_doc_refs(text: str) -> str:
    """
    Removes document reference markers from the given text and strips
    surrounding whitespace.

    PARAMETERS
    ----------
        (str) text:
            The raw text from which document references should be removed.

    RETURNS
    -------
        (str) return[0]:
            The cleaned text with document references removed and
            whitespace stripped.

    RAISES
    ------
        None
    """
    return _DOC_REF_CLEAN.sub("", text).strip()


def _parse_raw_output(raw_output: str) -> dict | None:
    """
    Parses a raw CSV-like output string into a structured dictionary with
    normalized risk, duration, molecule, dosage, explanation, and
    references.

    PARAMETERS
    ----------
        (str) raw_output:
            The raw output string to parse; may be empty or whitespace.

    RETURNS
    -------
        (dict | None) return[0]:
            A dictionary containing parsed fields, or None if the input is
            empty or not in expected format.

    RAISES
    ------
        None
    """
    if not raw_output or not raw_output.strip():
        return None

    text = raw_output.strip()

    try:
        reader = csv.reader(io.StringIO(text))
        fields = [f.strip() for f in next(reader)]
    except StopIteration:
        return None

    if not fields:
        return None

    while fields and not fields[0]:
        fields.pop(0)

    if len(fields) < 5:
        return None

    first_up = fields[0].upper()
    if first_up not in ("LOW", "HIGH"):
        return None

    result: dict = {}

    result["thrombotic_risk"] = _norm_risk(fields[0])
    result["bleeding_risk"] = _norm_risk(fields[1])
    result["duration"] = _norm_duration(fields[2])
    mol = _norm_molecule(fields[3]) if len(fields) > 3 else ""
    result["molecule"] = mol
    result["dosage"] = (
        _norm_dosage(fields[4], molecule=mol) if len(fields) > 4 else None
    )

    raw_rest = ", ".join(fields[5:]) if len(fields) > 5 else ""

    doc_nums = _extract_doc_nums(raw_rest)
    clean_explanation = _strip_doc_refs(raw_rest)

    result["explanation"] = clean_explanation
    result["refs"] = ", ".join(f"[Doc {n}]" for n in doc_nums) if doc_nums else ""

    result["explanation"] = re.sub(r"[,;]+$", "", result["explanation"]).strip()
    result["explanation"] = re.sub(r"\s+", " ", result["explanation"]).strip()

    return result


def _try_kv_fallback(raw_output: str) -> dict | None:
    """
    Attempts to parse key-value style fields from raw model output using
    fallback regex patterns, returning the last matched value for each
    recognized key or None if no matches are found.

    PARAMETERS
    ----------
        (str) raw_output:
            The raw text output to scan for key-value patterns.

    RETURNS
    -------
        (dict | None) return[0]:
            A dictionary mapping recognized field names (e.g.,
            thrombotic_risk, bleeding_risk, duration, molecule, dosage) to
            their last matched value, or None if no recognized patterns
            matched.

    RAISES
    ------
        None
    """
    result: dict = {}
    pairs = [
        (
            r"(?:thrombotic[_\s]*risk|risque[_\s]*thrombotique)[:=]\s*(LOW|HIGH)",
            "thrombotic_risk",
        ),
        (
            r"(?:bleeding[_\s]*risk|risque[_\s]*hemorragique)[:=]\s*(LOW|HIGH)",
            "bleeding_risk",
        ),
        (r"(?:duree|duration)[:=]\s*(stop|continue|indefinite)", "duration"),
        (r"(?:molecule)[:=]\s*(\w[\w\-]*)", "molecule"),
        (r"(?:dosage)[:=]\s*(\w[\w\-/]*)", "dosage"),
    ]
    per_key: dict[str, list[str]] = {}
    for pattern, key in pairs:
        for m in re.finditer(pattern, raw_output, re.IGNORECASE):
            per_key.setdefault(key, []).append(m.group(1).strip())
    for key, values in per_key.items():
        result[key] = values[-1]
    return result if result else None


def _canonicalize(pred: dict) -> dict:
    """
    Canonicalizes a prediction dictionary by normalizing its fields
    (thrombotic_risk, bleeding_risk, duration, molecule, dosage) using the
    appropriate normalization functions, filling missing values with empty
    strings.

    PARAMETERS
    ----------
        (dict) pred:
            The raw prediction dictionary to canonicalize.

    RETURNS
    -------
        (dict) return[0]:
            A new dictionary with normalized values for the specified
            keys.

    RAISES
    ------
        None
    """
    p = dict(pred)
    mol = _norm_molecule(p.get("molecule"))
    for key, norm_fn in [
        ("thrombotic_risk", _norm_risk),
        ("bleeding_risk", _norm_risk),
        ("duration", _norm_duration),
        ("molecule", _norm_molecule),
        ("dosage", lambda v: _norm_dosage(v, molecule=mol)),
    ]:
        val = p.get(key)
        p[key] = norm_fn(val) if val is not None else ""
    p["molecule"] = mol
    return p


def _build_source_map(predictions: list[dict]) -> dict[int, dict[int, str]]:
    """
    Builds a mapping from case IDs to a dictionary of document numbers to
    source labels, using the retrieved_docs entries from each prediction.

    PARAMETERS
    ----------
        (list[dict]) predictions:
            A list of prediction dictionaries, each expected to contain
            'case_id' and 'retrieved_docs' keys; retrieved_docs is a list
            of entries with 'doc_num', 'source', and optional 'page'.

    RETURNS
    -------
        (dict[int, dict[int, str]]) return[0]:
            A dictionary keyed by case_id, where each value is a
            dictionary mapping doc_num to a label string like 'source
            (p.page)' or just 'source' if page is absent.

    RAISES
    ------
        None
    """
    mapping: dict[int, dict[int, str]] = {}
    for p in predictions:
        case_id = p.get("case_id")
        retrieved = p.get("retrieved_docs")
        if case_id is None or not retrieved:
            continue
        case_map: dict[int, str] = {}
        for entry in retrieved:
            doc_num = entry.get("doc_num")
            source = entry.get("source", "?")
            page = entry.get("page")
            if doc_num is None:
                continue
            label = source
            if page is not None:
                label += f" (p.{page})"
            case_map[doc_num] = label
        mapping[case_id] = case_map
    return mapping


def reformat_json(json_path: Path, dry_run: bool = False) -> int:
    """
    Reformats a JSON predictions file into a CSV file, parsing raw outputs
    and canonicalizing fields. If dry_run is True, reports what would be
    written instead of writing.

    PARAMETERS
    ----------
        (Path) json_path:
            Path to the JSON file containing predictions to reformat.

        (bool) dry_run:
            (default: False)
            If True, simulate the operation and return the total number of
            predictions without writing the CSV.

    RETURNS
    -------
        (int) return[0]:
            The number of prediction entries processed (and written,
            unless dry_run).

    RAISES
    ------
        None
    """
    if not json_path.exists():
        print(f"  [SKIP] {json_path} n'existe pas")
        return 0

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    predictions = data.get("predictions", [])

    if not predictions:
        print(f"  [SKIP] {json_path} — aucune prédiction")
        return 0

    source_map = _build_source_map(predictions)

    fixed_csv = 0
    fixed_kv = 0
    failed = 0

    for p in predictions:
        raw = p.get("raw_output", "")

        parsed = _parse_raw_output(raw) if raw else None
        if (
            parsed
            and parsed.get("thrombotic_risk")
            and parsed.get("bleeding_risk")
            and parsed.get("duration")
        ):
            doc_nums = _extract_doc_nums(raw)
            case_source_map = source_map.get(p.get("case_id"), {})
            if case_source_map:
                p["refs"] = (
                    " ; ".join(case_source_map.get(n, f"[Doc {n}]") for n in doc_nums)
                    if doc_nums
                    else ""
                )
            else:
                p["refs"] = (
                    "; ".join(f"[Doc {n}]" for n in doc_nums) if doc_nums else ""
                )
            for col in EXPORT_COLS:
                if col != "case_id" and col in parsed:
                    p[col] = parsed[col]
            fixed_csv += 1
            continue

        kv = _try_kv_fallback(raw) if raw else None
        if kv:
            for col in EXPORT_COLS:
                if col != "case_id" and col in kv:
                    p[col] = kv[col]
                elif col in ("explanation", "refs"):
                    p[col] = ""
            p = _canonicalize(p)
            fixed_kv += 1
            continue

        failed += 1
        print(
            f"  [WARN] case {p.get('case_id', '?')}: aucune ligne CSV exploitable dans raw_output"
        )

    for i, p in enumerate(predictions):
        predictions[i] = _canonicalize(p)

    csv_path = json_path.with_suffix(".csv")

    if dry_run:
        total = len(predictions)
        print(
            f"  {json_path.name}: {total} cas — csv={fixed_csv} kv={fixed_kv} failed={failed}"
        )
        print(f"  → écrirait {csv_path.name}")
        return total

    df = pd.DataFrame(predictions)
    for col in EXPORT_COLS:
        if col not in df.columns:
            df[col] = ""
    df[EXPORT_COLS].to_csv(csv_path, index=False)

    total = len(predictions)
    ok = fixed_csv + fixed_kv
    print(
        f"  ✓ {json_path.name} → {csv_path.name} ({total} cas, {ok} ok, {failed} failed)"
    )
    return total


def reformat_directory(dir_path: Path, dry_run: bool = False) -> int:
    """
    Reformats all JSON files in the given directory by delegating each
    file to reformat_json, and returns the total number of files
    processed.

    PARAMETERS
    ----------
        (Path) dir_path:
            The directory in which to search for and reformat JSON files.

        (bool) dry_run:
            (default: False)
            If True, performs a dry run without writing changes; defaults
            to False.

    RETURNS
    -------
        (int) return[0]:
            The total number of JSON files that were processed in the
            directory.

    RAISES
    ------
        None
    """
    json_files = sorted(dir_path.glob("*.json"))
    if not json_files:
        print(f"  Aucun fichier JSON trouvé dans {dir_path}")
        return 0

    total = 0
    for jf in json_files:
        total += reformat_json(jf, dry_run=dry_run)
    return total


REFERENCE_PRED_COLUMNS = [
    "thrombotic_risk",
    "bleeding_risk",
    "duration",
    "molecule",
    "dosage",
]

PREFERRED_CATEGORY_ORDER = {
    "thrombotic_risk": ["low", "high"],
    "bleeding_risk": ["low", "high"],
    "duration": ["stop", "continue"],
    "dosage": ["half", "full"],
}

MISSING_VALUE_LABELS = {"", "nan", "none", "null"}


def _normalize_category(column: str, value) -> str:
    """
    Normalizes a raw category value into a canonical lowercase string,
    applying column-specific mappings for risk, duration, dosage, and
    molecule fields.

    PARAMETERS
    ----------
        (str) column:
            The name of the category column that determines which
            normalization rules apply.

        (Any) value:
            The raw value to normalize; it is converted to text and
            stripped before processing.

    RETURNS
    -------
        (str) return[0]:
            The normalized category string, or an empty string if the
            input value is empty or falsy.

    RAISES
    ------
        None
    """
    text = _safe_text(value)
    if not text:
        return ""

    normalized = text.strip().lower().replace(" ", "_").replace("-", "_")
    normalized = normalized.replace("/", "_")
    normalized = normalized.replace("__", "_")

    if column in {"thrombotic_risk", "bleeding_risk"}:
        if normalized in {"high", "h"}:
            return "high"
        if normalized in {"low", "l"}:
            return "low"
    if column == "duration":
        if normalized in {"stop", "stopped", "discontinue", "discontinued"}:
            return "stop"
        if normalized in {"continue", "continued", "indefinite", "indefinitely"}:
            return "continue"
    if column == "dosage":
        if normalized in {
            "half",
            "half_dose",
            "halfdose",
            "half-dose",
            "demi",
            "demi_dose",
            "low",
            "low_dose",
        }:
            return "half"
        if normalized in {
            "full",
            "full_dose",
            "fulldose",
            "full-dose",
            "plein",
            "pleine_dose",
            "standard",
            "standard_dose",
        }:
            return "full"
        if normalized in {"none", "no_dose", "not_applicable"}:
            return "none"
    if column == "molecule":
        if normalized in {"none", "no_treatment", "nothing", "rien"}:
            return "none"
        if normalized in {"aspirin", "aspirine", "asa"}:
            return "aspirin"
        if normalized in {
            "doac",
            "aod",
            "apixaban",
            "rivaroxaban",
            "edoxaban",
            "dabigatran",
            "endoxaban",
        }:
            return "doac"
        if normalized in {
            "vka",
            "avk",
            "warfarin",
            "coumadin",
            "acenocoumarol",
            "sintrom",
            "fluindione",
            "previscan",
        }:
            return "vka"
        if normalized in {
            "lmwh",
            "hbpm",
            "enoxaparin",
            "lovenox",
            "tinzaparin",
            "dalteparin",
            "fragmin",
            "nadroparin",
            "faxiparine",
        }:
            return "lmwh"

    return normalized


def _y_column_name(column: str, value: str) -> str:
    """
    Constructs a standardized column name for a given category column and
    value, applying special formatting rules for risk, molecule, and other
    columns.

    PARAMETERS
    ----------
        (str) column:
            The category column name, such as 'thrombotic_risk',
            'bleeding_risk', 'duration', 'molecule', or 'dosage'.

        (str) value:
            The category value to be formatted into the column name, with
            case adjustments depending on the column.

    RETURNS
    -------
        (str) return[0]:
            The formatted column name string, typically combining the
            column and value with an underscore and applying uppercase or
            special-case transformations.

    RAISES
    ------
        None
    """
    if column in ("thrombotic_risk", "bleeding_risk"):
        return f"{column}_{value.upper()}"
    if column == "duration":
        return f"{column}_{value}"
    if column == "molecule":
        if value == "aspirin":
            return f"{column}_Aspirin"
        if value == "none":
            return f"{column}_none"
        return f"{column}_{value.upper()}"
    if column == "dosage":
        return f"{column}_{value}"
    return f"{column}_{value}"


def _load_run_csv(path: Path, case_col: str) -> pd.DataFrame:
    """
    Loads a run CSV file, validates that it is non-empty, contains the
    specified case column, and has no duplicate case identifiers, then
    annotates the DataFrame with run_file and run_name columns.

    PARAMETERS
    ----------
        (Path) path:
            The filesystem path to the CSV file to load.

        (str) case_col:
            The name of the column that uniquely identifies each case in
            the CSV.

    RETURNS
    -------
        (DataFrame) return[0]:
            A copy of the loaded DataFrame with added 'run_file' and
            'run_name' columns.

    RAISES
    ------
        RuntimeError:
            Raised if the CSV is empty, if the case column is missing, or
            if the case column contains duplicate values.
    """
    df = pd.read_csv(path)
    if df.empty:
        raise RuntimeError(f"CSV vide: {path}")
    if case_col not in df.columns:
        raise RuntimeError(f"Colonne '{case_col}' manquante dans {path}")

    if df[case_col].duplicated().any():
        duplicated = df.loc[df[case_col].duplicated(), case_col].tolist()
        raise RuntimeError(f"Doublons '{case_col}' dans {path}: {duplicated[:10]}")

    df = df.copy()
    df["run_file"] = path.name
    df["run_name"] = path.stem
    return df


def _load_and_validate_runs(csv_files: list[Path], case_col: str) -> list[pd.DataFrame]:
    """
    Loads each CSV file into a DataFrame and validates that all required
    prediction columns are present, returning the list of loaded runs.

    PARAMETERS
    ----------
        (list[Path]) csv_files:
            The list of paths to CSV files to load and validate.

        (str) case_col:
            The name of the column used as the case identifier when
            loading each run.

    RETURNS
    -------
        (list[pd.DataFrame]) return[0]:
            A list of DataFrames, one per input CSV file, each containing
            the loaded run data with required prediction columns.

    RAISES
    ------
        RuntimeError:
            If any CSV file is missing one or more of the required
            prediction columns (REFERENCE_PRED_COLUMNS).
    """
    runs: list[pd.DataFrame] = []
    for path in csv_files:
        df = _load_run_csv(path, case_col=case_col)
        missing_pred_cols = [
            column for column in REFERENCE_PRED_COLUMNS if column not in df.columns
        ]
        if missing_pred_cols:
            raise RuntimeError(
                f"Colonnes prédiction manquantes dans {path}: {missing_pred_cols}"
            )
        runs.append(df)
    return runs


def _collect_categories(
    long_df: pd.DataFrame, pred_cols: list[str]
) -> dict[str, list[str]]:
    """
    Collects the normalized category values for each prediction column,
    excluding missing-value labels and ordering them with preferred
    categories first followed by the remaining categories sorted
    alphabetically.

    PARAMETERS
    ----------
        (DataFrame) long_df:
            The long-format DataFrame containing the prediction columns
            from which categories are collected.

        (list[str]) pred_cols:
            The list of column names in long_df whose normalized category
            values should be collected.

    RETURNS
    -------
        (dict[str, list[str]]) return[0]:
            A dictionary mapping each prediction column to an ordered list
            of its unique normalized category values, with preferred
            categories first and the rest sorted.

    RAISES
    ------
        None
    """
    categories: dict[str, list[str]] = {}
    for column in pred_cols:
        values = []
        seen = set()
        for value in long_df[column].map(lambda x: _normalize_category(column, x)):
            if value in MISSING_VALUE_LABELS:
                continue
            if value not in seen:
                seen.add(value)
                values.append(value)

        preferred = PREFERRED_CATEGORY_ORDER.get(column, [])
        preferred = [value for value in preferred if value in seen]
        remainder = sorted([value for value in values if value not in preferred])
        categories[column] = preferred + remainder
    return categories


def _build_wide_probability_table(
    long_df: pd.DataFrame,
    case_col: str,
    pred_cols: list[str],
) -> pd.DataFrame:
    """
    Builds a wide-format probability table from long-format prediction
    data, computing the empirical probability of each category for each
    case.

    PARAMETERS
    ----------
        (DataFrame) long_df:
            The long-format DataFrame containing one row per prediction
            per case, with columns for case identifiers and prediction
            categories.

        (str) case_col:
            The name of the column in long_df that identifies each case.

        (list[str]) pred_cols:
            A list of column names in long_df whose categorical values are
            used to compute per-case probabilities.

    RETURNS
    -------
        (DataFrame) return[0]:
            A DataFrame with one row per case and one column per
            prediction category, containing the probability of that
            category for the case; missing combinations are filled with
            0.0.

    RAISES
    ------
        None
    """
    categories = _collect_categories(long_df, pred_cols)
    output = pd.DataFrame(
        {case_col: sorted(long_df[case_col].dropna().unique().tolist())}
    )

    run_counts = long_df.groupby(case_col).size().rename("n_runs")

    for column in pred_cols:
        normalized = long_df[column].map(
            lambda value: _normalize_category(column, value)
        )
        tmp = long_df[[case_col]].copy()
        tmp["category"] = normalized
        tmp = tmp[~tmp["category"].isin(MISSING_VALUE_LABELS)].copy()

        if tmp.empty:
            continue

        counts = (
            tmp.groupby([case_col, "category"]).size().rename("count").reset_index()
        )
        counts["probability"] = counts["count"] / counts[case_col].map(run_counts)

        pivot = counts.pivot(index=case_col, columns="category", values="probability")
        pivot = pivot.reindex(columns=categories[column], fill_value=0.0)
        pivot.columns = [_y_column_name(column, c) for c in pivot.columns]
        pivot = pivot.reset_index()
        output = output.merge(pivot, on=case_col, how="left")

        for category in categories[column]:
            col_name = _y_column_name(column, category)
            if col_name not in output.columns:
                output[col_name] = 0.0

    prob_cols = [c for c in output.columns if c != case_col]
    output[prob_cols] = output[prob_cols].fillna(0.0)

    ordered_cols = [case_col]
    for column in pred_cols:
        for category in categories.get(column, []):
            ordered_cols.append(_y_column_name(column, category))
    remaining = [c for c in output.columns if c not in ordered_cols]
    ordered_cols.extend(remaining)

    return output[ordered_cols]


def _build_majority_table(
    prob_df: pd.DataFrame,
    case_col: str,
    pred_cols: list[str],
    categories: dict[str, list[str]],
) -> pd.DataFrame:
    """
    Builds a majority-vote table by converting per-category probability
    columns into binary one-hot predictions for each prediction column.

    PARAMETERS
    ----------
        (DataFrame) prob_df:
            DataFrame containing the case identifier column and
            probability columns for each category.

        (str) case_col:
            Name of the column in prob_df that uniquely identifies each
            case.

        (list[str]) pred_cols:
            List of prediction column prefixes; each prefix is expanded
            into category-specific probability columns using categories.

        (dict[str, list[str]]) categories:
            Dictionary mapping each prediction column prefix to a list of
            category labels used to construct the probability column
            names.

    RETURNS
    -------
        (DataFrame) return[0]:
            DataFrame with the case column and binary indicator columns
            for each category of each prediction column, marking the
            predicted category when its probability is the maximum and
            positive.

    RAISES
    ------
        None
    """
    out = prob_df[[case_col]].copy()
    for column in pred_cols:
        cat_list = categories.get(column, [])
        y_cols = [_y_column_name(column, c) for c in cat_list]
        y_cols = [c for c in y_cols if c in prob_df.columns]
        if not y_cols:
            continue
        values = prob_df[y_cols].to_numpy(dtype=float)
        max_idx = values.argmax(axis=1)
        binary = pd.DataFrame(
            0,
            index=out.index,
            columns=y_cols,
            dtype=int,
        )
        for i, idx in enumerate(max_idx):
            if values[i, idx] > 0:
                binary.iloc[i, idx] = 1
        out = pd.concat([out, binary], axis=1)
    return out


def aggregate_run_folder(
    input_dir: Path,
    pattern: str,
    recursive: bool,
    case_col: str,
    expected_runs: int | None,
    output_dir: Path,
    proba_name: str = "aggregated_probabilities.csv",
    majority_name: str = "aggregated_majority.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    """
    Aggregates prediction CSVs from run folders into combined probability
    and majority tables, saving them under output_dir.

    PARAMETERS
    ----------
        (Path) input_dir:
            The directory to search for run CSV files.

        (str) pattern:
            Glob or file pattern used to discover CSV files.

        (bool) recursive:
            Whether to search recursively through subdirectories for
            matching files.

        (str) case_col:
            Column name identifying cases in the run CSVs.

        (int | None) expected_runs:
            Optional expected number of run CSV files; prints a warning if
            mismatch.

        (Path) output_dir:
            Directory where the aggregated CSV files are written.

        (str) proba_name:
            (default: aggregated_probabilities.csv)
            Filename for the output aggregated probabilities CSV, default
            aggregated_probabilities.csv.

        (str) majority_name:
            (default: aggregated_majority.csv)
            Filename for the output aggregated majority CSV, default
            aggregated_majority.csv.

    RETURNS
    -------
        (pd.DataFrame) return[0]:
            A tuple containing the aggregated probability DataFrame, the
            aggregated majority DataFrame, and the list of discovered run
            CSV paths.

        (pd.DataFrame) return[1]:
            A tuple containing the aggregated probability DataFrame, the
            aggregated majority DataFrame, and the list of discovered run
            CSV paths.

        (list[Path]) return[2]:
            A tuple containing the aggregated probability DataFrame, the
            aggregated majority DataFrame, and the list of discovered run
            CSV paths.

    RAISES
    ------
        RuntimeError:
            Raised when no CSV files are found using the given pattern.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    proba_path = (output_dir / proba_name).resolve()
    majority_path = (output_dir / majority_name).resolve()
    output_paths = {proba_path, majority_path}

    normalized_pattern = pattern.replace("\\", "/").strip()
    discovered: dict[Path, Path] = {}

    direct_candidate = Path(pattern)
    if direct_candidate.is_file():
        discovered[direct_candidate.resolve()] = direct_candidate

    search_roots = [Path.cwd(), input_dir]
    for base_dir in search_roots:
        try:
            iterator = (
                base_dir.rglob(normalized_pattern)
                if recursive
                else base_dir.glob(normalized_pattern)
            )
        except (NotImplementedError, ValueError):
            continue
        for path in iterator:
            if not path.is_file():
                continue
            discovered[path.resolve()] = path

    csv_files = []
    for resolved_path, path in sorted(discovered.items(), key=lambda item: item[1]):
        if not path.is_file():
            continue
        if resolved_path in output_paths:
            continue
        csv_files.append(path)

    if not csv_files:
        raise RuntimeError(
            f"Aucun CSV trouvé dans {input_dir} avec le pattern '{pattern}'"
        )

    if expected_runs is not None and len(csv_files) != expected_runs:
        print(f"Warning: {expected_runs} fichiers attendus, {len(csv_files)} trouvés")

    runs = _load_and_validate_runs(csv_files, case_col=case_col)
    long_df = pd.concat(runs, ignore_index=True, sort=False)
    long_df = long_df.sort_values([case_col, "run_name"]).reset_index(drop=True)

    proba_df = (
        _build_wide_probability_table(
            long_df=long_df, case_col=case_col, pred_cols=REFERENCE_PRED_COLUMNS
        )
        .sort_values(case_col)
        .reset_index(drop=True)
    )

    categories = _collect_categories(long_df, REFERENCE_PRED_COLUMNS)

    majority_df = _build_majority_table(
        prob_df=proba_df,
        case_col=case_col,
        pred_cols=REFERENCE_PRED_COLUMNS,
        categories=categories,
    )

    proba_df.to_csv(proba_path, index=False)
    majority_df.to_csv(majority_path, index=False)

    return proba_df, majority_df, csv_files


CATEGORY_COLS = {
    "thrombotic_risk": ["thrombotic_risk_LOW", "thrombotic_risk_HIGH"],
    "bleeding_risk": ["bleeding_risk_LOW", "bleeding_risk_HIGH"],
    "duration": ["duration_stop", "duration_continue"],
    "molecule": [
        "molecule_DOAC",
        "molecule_VKA",
        "molecule_LMWH",
        "molecule_Aspirin",
        "molecule_none",
    ],
    "dosage": ["dosage_half", "dosage_full", "dosage_none"],
}

MAIN_CATEGORIES = ["thrombotic_risk", "bleeding_risk", "duration", "molecule"]

TOTAL_CATEGORIES = ["thrombotic_risk", "bleeding_risk", "duration"]


def find_gold(gt_df: pd.DataFrame, cat_cols: list[str]) -> pd.Series:
    """
    Determines the gold category label for each row by selecting the
    category column with the highest value, or an empty string when no
    category has a positive value.

    PARAMETERS
    ----------
        (DataFrame) gt_df:
            DataFrame containing ground-truth category columns and the
            index to align the returned labels.

        (list[str]) cat_cols:
            List of candidate category column names to consider; only
            those present in gt_df are used.

    RETURNS
    -------
        (Series) return[0]:
            A pandas Series with the same index as gt_df, containing the
            name of the winning category column for each row or an empty
            string if no category value is positive.

    RAISES
    ------
        None
    """
    present = [c for c in cat_cols if c in gt_df.columns]
    if not present:
        return pd.Series("", index=gt_df.index)
    arr = gt_df[present].to_numpy(dtype=float)
    idx = arr.argmax(axis=1)
    has_positive = arr.max(axis=1) > 0
    return pd.Series(
        [present[i] if hp else "" for i, hp in zip(idx, has_positive)],
        index=gt_df.index,
    )


def compute_scores(
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    verbose: bool = False,
) -> dict:
    """
    Computes per-category and overall accuracy scores by comparing
    predicted one-hot category columns against ground truth, returning raw
    sums, maxima, case counts, and percentages.

    PARAMETERS
    ----------
        (DataFrame) pred_df:
            DataFrame containing predicted labels with a case_id column
            and one-hot columns for each category.

        (DataFrame) gt_df:
            DataFrame containing ground truth labels with a case_id column
            and one-hot columns for each category.

        (bool) verbose:
            (default: False)
            If True, prints per-case scoring details for each category.

    RETURNS
    -------
        (dict) return[0]:
            Dictionary with keys like '<category>', '<category>_max',
            '<category>_n_cases', '<category>_pct', 'total', and
            'total_pct' summarizing prediction accuracy.

    RAISES
    ------
        None
    """
    common_ids = sorted(set(pred_df["case_id"]) & set(gt_df["case_id"]))
    if len(common_ids) != len(pred_df) or len(common_ids) != len(gt_df):
        print(
            f"  Warning: pred={len(pred_df)} rows, gt={len(gt_df)} rows, aligned={len(common_ids)}"
        )
    pred = pred_df.set_index("case_id").loc[common_ids].reset_index()
    gt = gt_df.set_index("case_id").loc[common_ids].reset_index()

    for cat, cat_cols in CATEGORY_COLS.items():
        for col in cat_cols:
            if col.endswith("_none") and col not in gt.columns:
                gt[col] = 0.0
            if col.endswith("_none") and col not in pred.columns:
                pred[col] = 0

    dur_cols = CATEGORY_COLS["duration"]
    dur_present = [c for c in dur_cols if c in pred.columns and c in gt.columns]
    gold_dur = find_gold(gt, dur_cols) if dur_present else pd.Series("", index=gt.index)
    gold_continue = gold_dur == "duration_continue"
    results: dict[str, float] = {}
    for cat, cat_cols in CATEGORY_COLS.items():
        present = [c for c in cat_cols if c in gt.columns]
        if not present:
            results[cat] = 0.0
            results[f"{cat}_max"] = 0.0
            results[f"{cat}_n_cases"] = 0
            continue
        for col in present:
            if col not in pred.columns:
                pred[col] = 0

        gold_col = find_gold(gt, cat_cols)
        score = pd.Series(0.0, index=gt.index)
        ceiling = pd.Series(0.0, index=gt.index)

        if cat in ("molecule", "dosage"):
            none_col = f"{cat}_none"
            has_no_gold = gold_col == ""
            gold_col = gold_col.where(~has_no_gold, none_col).where(gold_continue, "")

        for col in present:
            pred_positive = pred[col].astype(bool)
            is_gold = gold_col == col
            score += gt[col].where(pred_positive & is_gold, 0.0)
            ceiling += gt[col].where(is_gold, 0.0)

        results[cat] = score.sum()
        results[f"{cat}_max"] = ceiling.sum()
        n_eval = int((ceiling > 0).sum())
        if cat in ("molecule", "dosage"):
            n_total = int(gold_continue.sum())
            results[f"{cat}_n_cases"] = n_total
        else:
            results[f"{cat}_n_cases"] = n_eval

        if verbose:
            case_ids = gt["case_id"]
            for i in range(len(score)):
                if score.iloc[i] > 0:
                    ce = ceiling.iloc[i]
                    pct = f"{score.iloc[i] / ce * 100:.0f}%" if ce > 0 else "—"
                    print(
                        f"    Case {int(case_ids.iloc[i]):>3d} | {cat:<16s} +{score.iloc[i]:.0f} / {ce:.0f} ({pct})"
                    )
                elif gold_col.iloc[i]:
                    print(
                        f"    Case {int(case_ids.iloc[i]):>3d} | {cat:<16s}  0 (gold={gold_col.iloc[i]})"
                    )

    total_flat = sum(results[cat] for cat in TOTAL_CATEGORIES)
    results["total"] = total_flat

    for cat in CATEGORY_COLS:
        max_possible = results.get(f"{cat}_max", 0.0)
        if max_possible == 0:
            max_possible = 1.0
        results[f"{cat}_pct"] = (results[cat] / max_possible) * 100
    total_max = sum(results.get(f"{c}_max", 0.0) for c in TOTAL_CATEGORIES)
    results["total_pct"] = (total_flat / total_max * 100) if total_max else 0.0

    return results


def _wide_col_name(column: str, value: str) -> str | None:
    """
    Constructs a wide-format column name for a given category column and
    value, or returns None if the combination is not recognized.

    PARAMETERS
    ----------
        (str) column:
            The category column name (e.g., 'thrombotic_risk',
            'bleeding_risk', 'duration', 'molecule', 'dosage').

        (str) value:
            The category value to map (e.g., 'low', 'high', 'stop',
            'continue', 'doac', 'vka', 'lmwh', 'aspirin', 'none', 'half',
            'full').

    RETURNS
    -------
        (str | None) return[0]:
            The formatted wide column name as a string, or None if the
            column/value pair is not supported.

    RAISES
    ------
        None
    """
    if column in ("thrombotic_risk", "bleeding_risk"):
        if value in ("low", "high"):
            return f"{column}_{value.upper()}"
    if column == "duration":
        if value in ("stop", "continue"):
            return f"{column}_{value}"
    if column == "molecule":
        mapping = {
            "doac": "molecule_DOAC",
            "vka": "molecule_VKA",
            "lmwh": "molecule_LMWH",
            "aspirin": "molecule_Aspirin",
            "none": "molecule_none",
        }
        return mapping.get(value)
    if column == "dosage":
        if value in ("half", "full", "none"):
            return f"{column}_{value}"
    return None


def run_to_wide(run_csv: Path) -> pd.DataFrame | None:
    """
    Converts a run CSV with reference prediction columns into a
    wide-format DataFrame with binary indicator columns for each category,
    or None if the CSV cannot be read or required columns are missing.

    PARAMETERS
    ----------
        (Path) run_csv:
            Path to the run CSV file to convert.

    RETURNS
    -------
        (DataFrame | None) return[0]:
            A wide DataFrame with one row per case and binary category
            columns, or None if conversion fails.

    RAISES
    ------
        None
    """
    try:
        df = pd.read_csv(run_csv)
    except Exception:
        return None
    if "case_id" not in df.columns:
        return None
    missing = [c for c in REFERENCE_PRED_COLUMNS if c not in df.columns]
    if missing:
        return None
    wide = pd.DataFrame({"case_id": df["case_id"]})
    for col in REFERENCE_PRED_COLUMNS:
        cat_cols = CATEGORY_COLS.get(col, [])
        for cc in cat_cols:
            wide[cc] = 0
        for i, raw_val in enumerate(df[col]):
            norm = _normalize_category(col, raw_val)
            wcn = _wide_col_name(col, norm)
            if wcn and wcn in wide.columns:
                wide.at[i, wcn] = 1
    return wide


def find_leaf_dirs(root: Path) -> list[Path]:
    """
    Finds all directories under root that contain at least one JSON file,
    excluding directories whose names start with an underscore.

    PARAMETERS
    ----------
        (Path) root:
            The root directory to search for leaf directories containing
            JSON files.

    RETURNS
    -------
        (list[Path]) return[0]:
            A list of Path objects for directories that contain at least
            one JSON file.

    RAISES
    ------
        None
    """
    leaf_dirs: list[Path] = []
    candidates = [root] if list(root.glob("*.json")) else []
    candidates.extend(d for d in sorted(root.rglob("*")) if d.is_dir())
    for d in sorted(set(candidates)):
        if d.name.startswith("_"):
            continue
        jsons = list(d.glob("*.json"))
        if jsons:
            leaf_dirs.append(d)
    return leaf_dirs


def parse_path_components(leaf: Path, root: Path) -> dict[str, str]:
    """
    Parses a leaf path relative to a root path into a dictionary of run
    configuration components.

    PARAMETERS
    ----------
        (Path) leaf:
            The path to the file or directory to parse.

        (Path) root:
            The base path used to compute the relative path from leaf.

    RETURNS
    -------
        (dict[str, str]) return[0]:
            A dictionary with keys 'model', 'rag', 'agents', and
            'thinking' containing the corresponding path components, using
            'default' for missing components.

    RAISES
    ------
        None
    """
    rel = leaf.relative_to(root)
    parts = rel.parts
    if len(parts) >= 4:
        return {
            "model": parts[0],
            "rag": parts[1],
            "agents": parts[2],
            "thinking": parts[3],
        }
    if len(parts) == 3:
        return {
            "model": parts[0],
            "rag": "default",
            "agents": parts[1],
            "thinking": parts[2],
        }
    if len(parts) == 2:
        return {
            "model": parts[0],
            "rag": "default",
            "agents": parts[1],
            "thinking": "default",
        }
    if len(parts) == 1:
        return {
            "model": parts[0],
            "rag": "default",
            "agents": "default",
            "thinking": "default",
        }
    if parts:
        return {
            "model": str(rel),
            "rag": "default",
            "agents": "default",
            "thinking": "default",
        }
    return {
        "model": root.name,
        "rag": "default",
        "agents": "default",
        "thinking": "default",
    }


def render_results(results: dict) -> str:
    """
    Renders a formatted text table of scoring results for main categories,
    a total row, and an optional dosage category.

    PARAMETERS
    ----------
        (dict) results:
            Dictionary containing per-category scores, max values,
            percentages, and case counts, plus an optional 'dosage' entry.

    RETURNS
    -------
        (str) return[0]:
            Multi-line string with a fixed-width formatted results table.

    RAISES
    ------
        None
    """
    lines = []
    header = f"  {'Category':<20s} {'Score':>10s} {'Max':>10s} {'%':>8s} {'#Cases':>7s}"
    lines.append(f"{'=' * 58}")
    lines.append("  Results")
    lines.append(f"{'=' * 58}")
    lines.append(header)
    lines.append(f"  {'-' * 56}")
    display_cats = list(MAIN_CATEGORIES) + ["total"]
    for cat in display_cats + (["dosage"] if "dosage" in results else []):
        score = results[cat]
        if cat == "total":
            max_val = sum(results.get(f"{c}_max", 0.0) for c in TOTAL_CATEGORIES)
            n_cases = ""
        else:
            max_val = results.get(f"{cat}_max", 0.0)
            n_cases = results.get(f"{cat}_n_cases", "")
        pct = results.get(f"{cat}_pct", 0.0)
        note = "  *hors total" if cat == "dosage" else ""
        line = f"  {cat:<20s} {score:>10.1f} {max_val:>10.1f} {pct:>7.1f}% {str(n_cases):>7s}{note}"
        lines.append(line)
    return "\n".join(lines)


def eval_majority(
    agg_dir: Path, y_df: pd.DataFrame, verbose: bool = False
) -> dict | None:
    """
    Evaluates the aggregated majority predictions against the ground truth
    labels, writes the evaluation report to eval_results.txt, prints the
    report, and returns the computed scores.

    PARAMETERS
    ----------
        (Path) agg_dir:
            Path to the directory that should contain the
            aggregated_majority.csv file to evaluate.

        (DataFrame) y_df:
            DataFrame containing the ground truth labels used for scoring
            the predictions.

        (bool) verbose:
            (default: False)
            Whether to print detailed progress or scoring information
            during evaluation.

    RETURNS
    -------
        (dict | None) return[0]:
            Dictionary of computed evaluation scores, or None if the
            aggregated_majority.csv file does not exist.

    RAISES
    ------
        None
    """
    majority_csv = agg_dir / "aggregated_majority.csv"
    if not majority_csv.exists():
        return None
    pred = pd.read_csv(majority_csv)
    results = compute_scores(pred, y_df, verbose=verbose)
    out = render_results(results)
    output_path = agg_dir / "eval_results.txt"
    output_path.write_text(out + "\n", encoding="utf-8")
    print(out)
    print(f"\nSaved to: {output_path.resolve()}")
    return results


def eval_single_run(
    wide_pred: pd.DataFrame, y_df: pd.DataFrame
) -> dict[str, float] | None:
    """
    Evaluates a single run's wide-format predictions against ground truth
    labels, returning computed scores or None if the prediction frame is
    empty or score computation fails.

    PARAMETERS
    ----------
        (DataFrame) wide_pred:
            A pandas DataFrame containing predictions in wide format, with
            one column per category or outcome.

        (DataFrame) y_df:
            A pandas DataFrame containing the ground truth labels or
            outcomes for the same samples.

    RETURNS
    -------
        (dict[str, float] | None) return[0]:
            A dictionary mapping metric names to float scores, or None if
            wide_pred is None/empty or an exception occurs during scoring.

    RAISES
    ------
        None
    """
    if wide_pred is None or wide_pred.empty:
        return None
    try:
        results = compute_scores(wide_pred, y_df)
    except Exception:
        return None
    return results


def eval_single_run_subcats(
    wide_pred: pd.DataFrame, y_df: pd.DataFrame
) -> dict[str, float]:
    """
    Computes per-subcategory raw scores and maximum possible scores by
    comparing predicted positive flags against effective gold labels for
    each category column.

    PARAMETERS
    ----------
        (DataFrame) wide_pred:
            DataFrame of predictions in wide format, containing case_id
            and one column per subcategory with boolean or numeric values.

        (DataFrame) y_df:
            DataFrame of ground truth labels in wide format, containing
            case_id and gold category columns used to determine the
            effective gold subcategory and weights.

    RETURNS
    -------
        (dict[str, float]) return[0]:
            Dictionary mapping each evaluated subcategory to its achieved
            score under the key '<category>__<sub>' and its maximum
            possible score under the key '<category>__<sub>_max'.

    RAISES
    ------
        None
    """
    results: dict[str, float] = {}
    common_ids = sorted(set(wide_pred["case_id"]) & set(y_df["case_id"]))
    if not common_ids:
        return results
    pred = wide_pred.set_index("case_id").loc[common_ids]
    gt = y_df.set_index("case_id").loc[common_ids]
    for cat, cat_cols in CATEGORY_COLS.items():
        present = [c for c in cat_cols if c in gt.columns and c in pred.columns]
        if not present:
            continue
        for col in present:
            if col not in pred.columns:
                pred[col] = 0
        gold_col = find_gold(gt, cat_cols)
        gold_continue = gold_col == "duration_continue"
        for col in present:
            pred_positive = pred[col].astype(bool)
            is_gold = gold_col == col
            effective_gold = gold_col.copy()
            if cat in ("molecule", "dosage"):
                none_col = f"{cat}_none"
                has_no_gold = gold_col == ""
                effective_gold = gold_col.where(~has_no_gold, none_col).where(
                    gold_continue, ""
                )
            is_gold_effective = effective_gold == col
            sub_score = gt[col].where(pred_positive & is_gold_effective, 0.0).sum()
            sub_ceiling = gt[col].where(is_gold_effective, 0.0).sum()
            col_short = col.replace(f"{cat}_", "")
            results[f"{cat}__{col_short}"] = round(sub_score, 1)
            results[f"{cat}__{col_short}_max"] = round(sub_ceiling, 1)
    return results


def run_per_run_eval(
    leaf: Path,
    y_df: pd.DataFrame,
) -> pd.DataFrame | None:
    """
    Evaluates each CSV run in a leaf directory against the gold labels,
    aggregates per-run scores into a CSV, and returns summary statistics
    across runs.

    PARAMETERS
    ----------
        (Path) leaf:
            Path to the leaf directory containing per-run CSV files to
            evaluate.

        (DataFrame) y_df:
            DataFrame with gold/reference labels used for scoring.

    RETURNS
    -------
        (DataFrame | None) return[0]:
            DataFrame with one row per metric containing mean, std, and n
            across runs, or None if no valid CSV files were found.

    RAISES
    ------
        None
    """
    agg_dir = leaf / "_aggregated"
    agg_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(leaf.glob("*.csv"))
    csv_files = [f for f in csv_files if not f.name.startswith("_")]
    if not csv_files:
        print(f"  [SKIP per-run] aucun CSV dans {leaf}")
        return None

    rows: list[dict] = []
    for csv_path in csv_files:
        wide = run_to_wide(csv_path)
        if wide is None:
            print(f"  [SKIP] {csv_path.name} format incompatible")
            continue
        row: dict = {"run": csv_path.stem}
        scores = eval_single_run(wide, y_df)
        if scores is not None:
            for k, v in scores.items():
                row[k] = v
        sub_scores = eval_single_run_subcats(wide, y_df)
        row.update(sub_scores)
        rows.append(row)

    if not rows:
        return None

    df = pd.DataFrame(rows)
    out_path = agg_dir / "per_run_scores.csv"
    df.to_csv(out_path, index=False)
    print(f"  {len(rows)} runs evalues -> {out_path.name}")

    score_cols = [c for c in df.columns if c not in ("run",)]
    stats_rows = []
    for col in score_cols:
        vals = df[col].dropna()
        if len(vals) == 0:
            continue
        mean_val = vals.mean()
        std_val = vals.std(ddof=0)
        stats_rows.append(
            {
                "metric": col,
                "mean": round(mean_val, 2),
                "std": round(std_val, 2),
                "n": len(vals),
            }
        )
    stats_df = pd.DataFrame(stats_rows)
    stats_path = agg_dir / "per_run_stats.csv"
    stats_df.to_csv(stats_path, index=False)
    print(f"  stats -> {stats_path.name}")
    return stats_df


def flatten_stats(stats_df: pd.DataFrame) -> dict[str, float]:
    """
    Flattens a statistics DataFrame into a flat dictionary of per-run
    metric aggregates.

    PARAMETERS
    ----------
        (DataFrame) stats_df:
            DataFrame containing columns 'metric', 'mean', 'std', and
            optionally 'n'.

    RETURNS
    -------
        (dict[str, float]) return[0]:
            Dictionary mapping flattened metric names to their numeric
            values.

    RAISES
    ------
        None
    """
    flat: dict[str, float] = {}
    for _, row in stats_df.iterrows():
        metric = row["metric"]
        flat[f"per_run_{metric}_mean"] = row["mean"]
        flat[f"per_run_{metric}_std"] = row["std"]
        flat[f"per_run_{metric}_n"] = float(row.get("n", 0))
    return flat


CAT_SHEETS = [
    ("Total", "total_pct"),
    ("Thrombotic", "thrombotic_risk_pct"),
    ("Bleeding", "bleeding_risk_pct"),
    ("Duration", "duration_pct"),
    ("Molecule", "molecule_pct"),
]


def _merge_groups(ws, id_cols: int, data: list[list], offset: int = 2):
    """
    Merges cells in the leading identifier columns for contiguous rows
    that share the same values in those columns, grouping visually similar
    rows.

    PARAMETERS
    ----------
        (Any) ws:
            The target openpyxl worksheet to modify.

        (int) id_cols:
            Number of leading columns to consider when merging.

        (list[list]) data:
            The data rows as a list of lists; data[r][c] gives the value
            at row r (0-based) and column c.

        (int) offset:
            (default: 2)
            The 1-indexed worksheet row number where the first data row
            appears; defaults to 2.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    n = len(data)
    if n < 2:
        return
    for c in range(id_cols):
        start = 0
        for r in range(1, n):
            if data[r][: c + 1] != data[r - 1][: c + 1]:
                if r - 1 > start:
                    ws.merge_cells(
                        start_row=start + offset,
                        start_column=c + 1,
                        end_row=r + offset - 1,
                        end_column=c + 1,
                    )
                start = r
        if n - 1 > start:
            ws.merge_cells(
                start_row=start + offset,
                start_column=c + 1,
                end_row=n + offset - 1,
                end_column=c + 1,
            )


def _pivot_sheet(ws, all_rows, label, row_start, val_fn):
    """
    Builds a pivot-style summary table in the given worksheet, using
    model/rag as rows and agents/thinking as columns, and populates each
    cell with the value returned by val_fn for the matching row.

    PARAMETERS
    ----------
        (Any) ws:
            The openpyxl worksheet where the pivot table will be written.

        (Any) all_rows:
            List of dictionaries containing the run data; each dict must
            have keys model, rag, agents, thinking and any fields used by
            val_fn.

        (Any) label:
            Text placed in the first cell of the table header row to label
            the table.

        (Any) row_start:
            The row index (1-based) where the table header begins.

        (Any) val_fn:
            A callable that takes a single row dictionary and returns the
            value to display in the corresponding cell; called only for
            rows that exist.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    row_keys = sorted(set((r.get("model", ""), r.get("rag", "")) for r in all_rows))
    col_pairs = sorted(
        set((r.get("agents", ""), r.get("thinking", "")) for r in all_rows)
    )

    col_headers = [f"{a}_{t}" for a, t in col_pairs]
    ws.cell(row_start, 1, label)
    ws.cell(row_start + 1, 1, "model")
    ws.cell(row_start + 1, 2, "rag")
    for j, ch in enumerate(col_headers):
        ws.cell(row_start + 1, j + 3, ch)

    lookup = {}
    for r in all_rows:
        mk = (
            r.get("model", ""),
            r.get("rag", ""),
            r.get("agents", ""),
            r.get("thinking", ""),
        )
        lookup[mk] = r

    data_start = row_start + 2
    for i, (model, rag) in enumerate(row_keys):
        ws.cell(data_start + i, 1, model)
        ws.cell(data_start + i, 2, rag)
        for j, (a, t) in enumerate(col_pairs):
            r = lookup.get((model, rag, a, t))
            val = val_fn(r) if r else ""
            ws.cell(data_start + i, j + 3, val)

    idata = [[m, rag] for m, rag in row_keys]
    _merge_groups(ws, 2, idata, offset=data_start)


def _write_pivot_category(ws, all_rows, cat_key):
    """
    Writes two pivot tables for the given category into the worksheet: one
    for majority percentages and one for per-run mean (standard
    deviation).

    PARAMETERS
    ----------
        (Any) ws:
            The openpyxl worksheet to which the pivot tables are written.

        (Any) all_rows:
            List of result row dictionaries; each row contains model, rag,
            and category-specific majority and per-run statistics.

        (Any) cat_key:
            The category identifier used to select the majority and
            per-run mean/std columns from each row.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    def maj_fn(r):
        v = r.get(f"majority_{cat_key}")
        return round(v, 1) if v is not None else ""

    def meanstd_fn(r):
        m = r.get(f"per_run_{cat_key}_mean")
        s = r.get(f"per_run_{cat_key}_std")
        if m is not None and s is not None:
            return f"{m:.1f} ({s:.1f})"
        if m is not None:
            return f"{m:.1f}"
        return ""

    n_row_keys = len(set((r.get("model", ""), r.get("rag", "")) for r in all_rows))
    table_h = 2 + n_row_keys + 1
    _pivot_sheet(ws, all_rows, "Majorité %", 1, maj_fn)
    _pivot_sheet(ws, all_rows, "Per-run Ø (σ)", 1 + table_h, meanstd_fn)


def _table_h(all_rows: list[dict]) -> int:
    """
    Computes the total table height by adding two fixed header rows to the
    number of unique model/rag combinations found in the input rows.

    PARAMETERS
    ----------
        (list[dict]) all_rows:
            The list of row dictionaries whose model and rag fields are
            used to count unique combinations.

    RETURNS
    -------
        (int) return[0]:
            The table height as an integer: 2 plus the count of distinct
            (model, rag) pairs in all_rows.

    RAISES
    ------
        None
    """
    return 2 + len(set((r.get("model", ""), r.get("rag", "")) for r in all_rows))


def build_excel(all_rows: list[dict], output_path: Path) -> None:
    """
    Builds an Excel workbook summarizing evaluation results, with
    per-category pivot sheets, molecule detail, and all-categories sheets,
    and saves it to output_path.

    PARAMETERS
    ----------
        (list[dict]) all_rows:
            List of result dictionaries containing majority and per-run
            statistics to summarize.

        (Path) output_path:
            Destination file path for the generated Excel workbook.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    import openpyxl

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    th = _table_h(all_rows)

    for sheet_name, cat_key in CAT_SHEETS:
        ws = wb.create_sheet(sheet_name)
        _write_pivot_category(ws, all_rows, cat_key)

    ws_mol = wb.create_sheet("Molecule_detail")
    mol_cols_outer = ["DOAC", "VKA", "LMWH", "Aspirin", "none"]
    for si, sc in enumerate(mol_cols_outer):
        base = si * (2 * th + 1) + 1

        def mk_ms(r, sc=sc):
            m = r.get(f"per_run_molecule__{sc}_mean")
            s = r.get(f"per_run_molecule__{sc}_std")
            if m is not None and s is not None:
                return f"{m:.1f} ({s:.1f})"
            if m is not None:
                return f"{m:.1f}"
            return ""

        _pivot_sheet(
            ws_mol,
            all_rows,
            f"{sc} – Majorité %",
            base,
            lambda r: (
                round(r.get("majority_molecule_pct"), 1)
                if r.get("majority_molecule_pct") is not None
                else ""
            ),
        )
        _pivot_sheet(ws_mol, all_rows, f"{sc} – Per-run Ø (σ)", base + th, mk_ms)

    ws_all = wb.create_sheet("Toutes_categories")
    cat_names = [
        ("total_pct", "Total"),
        ("thrombotic_risk_pct", "Thrombotic"),
        ("bleeding_risk_pct", "Bleeding"),
        ("duration_pct", "Duration"),
        ("molecule_pct", "Molecule"),
        ("dosage_pct", "Dosage"),
    ]
    for si, (ck, cl) in enumerate(cat_names):
        base = si * (2 * th + 1) + 1

        def mk_ms(r, ck=ck):
            m = r.get(f"per_run_{ck}_mean")
            s = r.get(f"per_run_{ck}_std")
            if m is not None and s is not None:
                return f"{m:.1f} ({s:.1f})"
            if m is not None:
                return f"{m:.1f}"
            return ""

        _pivot_sheet(
            ws_all,
            all_rows,
            f"{cl} – Majorité %",
            base,
            lambda r, ck=ck: (
                round(r.get(f"majority_{ck}"), 1)
                if r.get(f"majority_{ck}") is not None
                else ""
            ),
        )
        _pivot_sheet(ws_all, all_rows, f"{cl} – Per-run Ø (σ)", base + th, mk_ms)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(output_path))

    print(f"\nExcel : {output_path}")
    print(f"  Sheets individuelles : Total, Thrombotic, Bleeding, Duration, Molecule")
    print(f"  Molecule_detail       : sous-categories molecule")
    print(f"  Toutes_categories     : toutes les categories (dont dosage)")


def main() -> None:
    """
    Runs the batch evaluation pipeline: parses command-line arguments,
    reformats and aggregates run outputs, computes majority and per-run
    evaluation scores, and writes the results to an Excel workbook.

    PARAMETERS
    ----------
        None

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    ap = argparse.ArgumentParser(
        description="Batch pipeline : reformat + aggregate + eval -> texte + Excel"
    )
    ap.add_argument(
        "root",
        type=Path,
        help="Dossier racine (models/{model}/{rag}/{agents}/{thinking}/)",
    )
    ap.add_argument(
        "--y-dir",
        type=Path,
        default=DATA_DIR,
        help="Dossier des fichiers Y ground truth",
    )
    ap.add_argument(
        "--y-file",
        type=str,
        default=DEFAULT_Y_FILE,
        help="Nom du fichier Y ground truth",
    )
    ap.add_argument("--output-dir", type=Path, default=None, help="Dossier de sortie")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-reformat", action="store_true")
    args = ap.parse_args()

    root = args.root.resolve()
    y_dir = args.y_dir.resolve()
    if not root.is_dir():
        print(f"ERREUR: {root} n'est pas un dossier")
        sys.exit(1)
    if not y_dir.is_dir():
        print(f"ERREUR: {y_dir} n'est pas un dossier")
        sys.exit(1)

    y_path = y_dir / args.y_file
    if not y_path.exists():
        print(f"ERREUR: {y_path} introuvable")
        sys.exit(1)

    output_dir = (
        args.output_dir.resolve() if args.output_dir else root.parent / "batch_results"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    leaf_dirs = find_leaf_dirs(root)
    if not leaf_dirs:
        print(f"Aucun dossier avec JSONs dans {root}")
        sys.exit(0)

    print(f"Trouve {len(leaf_dirs)} dossiers:\n")
    for ld in leaf_dirs:
        comp = parse_path_components(ld, root)
        n_json = len(list(ld.glob("*.json")))
        print(
            f"  model={comp['model']:20s} rag={comp['rag']:10s} agents={comp['agents']:10s} thinking={comp['thinking']:15s} ({n_json} JSONs)"
        )

    if args.dry_run:
        print("\n[Dry-run]")
        return

    y_df = pd.read_csv(y_path)
    all_results: list[dict] = []

    for i, leaf in enumerate(leaf_dirs, 1):
        comp = parse_path_components(leaf, root)
        print(f"\n{'=' * 60}")
        print(
            f"  [{i}/{len(leaf_dirs)}] {comp['model']} / {comp['rag']} / {comp['agents']} / {comp['thinking']}"
        )
        print(f"{'=' * 60}")

        if not args.skip_reformat:
            print(f"\n  REFORMAT+AGGREGATE : {leaf}")
            reformat_directory(leaf)
            agg_dir = leaf / "_aggregated"
            try:
                proba_df, majority_df, csv_files = aggregate_run_folder(
                    input_dir=leaf,
                    pattern="*.csv",
                    recursive=False,
                    case_col="case_id",
                    expected_runs=None,
                    output_dir=agg_dir,
                )
            except RuntimeError as exc:
                print(f"  [ECHEC] aggregate: {exc}")
                continue
        else:
            agg_dir = leaf / "_aggregated"
            print("  [SKIP] reformat+aggregate")

        row: dict = {
            "model": comp["model"],
            "rag": comp["rag"],
            "agents": comp["agents"],
            "thinking": comp["thinking"],
        }

        maj_scores = eval_majority(agg_dir, y_df, verbose=args.verbose)
        if maj_scores:
            for k, v in maj_scores.items():
                row[f"majority_{k}"] = v

        stats_df = run_per_run_eval(leaf, y_df)
        if stats_df is not None:
            row.update(flatten_stats(stats_df))

        all_results.append(row)
        print(f"  {comp['model']}/{comp['agents']}/{comp['thinking']} termine")

    if all_results:
        xlsx_path = output_dir / "resultats.xlsx"
        build_excel(all_results, xlsx_path)
        print(f"\nResultats : {xlsx_path}")
        print(
            f"  7 sheets : Total, Thrombotic, Bleeding, Duration, Molecule, Molecule_detail, Toutes_categories"
        )
        print(f"  Chaque sheet : tableau Majorité % + tableau Per-run Ø (σ)")
        print(f"  Lignes = model/rag | Colonnes = agents/thinking")
    else:
        print("\nAucun resultat.")


if __name__ == "__main__":
    main()
