import json
import re
from pathlib import Path

import pandas as pd


def canonicalize_y_true(y_true: pd.DataFrame) -> pd.DataFrame:
    """
    Canonicalizes a raw ground-truth DataFrame by converting one-hot
    indicator columns into standardized categorical labels for thrombotic
    risk, bleeding risk, treatment duration, molecule, and dosage, then
    returns the relevant columns.

    PARAMETERS
    ----------
        (DataFrame) y_true:
            The input DataFrame containing raw indicator columns such as
            thrombotic_risk_HIGH, bleeding_risk_HIGH, duration_continue,
            molecule_*, and dosage_* to be transformed.

    RETURNS
    -------
        (DataFrame) return[0]:
            A new DataFrame with canonical columns case_id,
            thrombotic_risk, bleeding_risk, duration, molecule, dosage,
            and optionally cohort.

    RAISES
    ------
        None
    """
    df = y_true.copy()

    def _is_positive(col):
        return (
            col.fillna(0).gt(0)
            if col.name in df.columns
            else pd.Series(False, index=df.index)
        )

    # Risk: pick the column with positive gt50 value
    if "thrombotic_risk_HIGH" in df.columns:
        df["thrombotic_risk"] = df["thrombotic_risk_HIGH"].apply(
            lambda v: "HIGH" if float(v) > 0 else "LOW"
        )
    else:
        df["thrombotic_risk"] = "LOW"

    if "bleeding_risk_HIGH" in df.columns:
        df["bleeding_risk"] = df["bleeding_risk_HIGH"].apply(
            lambda v: "HIGH" if float(v) > 0 else "LOW"
        )
    else:
        df["bleeding_risk"] = "LOW"

    # Duration
    if "duration_continue" in df.columns:
        df["duration"] = df["duration_continue"].apply(
            lambda v: "continue" if float(v) > 0 else "stop"
        )
    else:
        df["duration"] = "stop"

    def gold_molecule(row):
        if row["duration"] != "continue":
            return "none"
        for col, val in [
            ("molecule_DOAC", "doac"),
            ("molecule_VKA", "vka"),
            ("molecule_LMWH", "lmwh"),
            ("molecule_Aspirin", "aspirin"),
        ]:
            if col in row and float(row[col]) > 0:
                return val
        return "none"

    df["molecule"] = df.apply(gold_molecule, axis=1)

    def gold_dosage(row):
        if row["duration"] != "continue":
            return "none"
        if "dosage_full" in row and float(row["dosage_full"]) > 0:
            return "full_dose"
        if "dosage_half" in row and float(row["dosage_half"]) > 0:
            return "half_dose"
        return "none"

    df["dosage"] = df.apply(gold_dosage, axis=1)

    keep = [
        "case_id",
        "thrombotic_risk",
        "bleeding_risk",
        "duration",
        "molecule",
        "dosage",
    ]
    if "cohort" in df.columns:
        keep.append("cohort")
    return df[keep].copy()


def _norm_generic(s):
    """
    Normalizes a generic value to a lowercase stripped string, converting
    missing values to an empty string.

    PARAMETERS
    ----------
        (Any) s:
            The value to normalize; may be any type, including missing
            values.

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
    Normalizes a raw risk-level input into a canonical 'high' or 'low'
    value, falling back to the generically normalized string when no risk
    level can be inferred.

    PARAMETERS
    ----------
        (Any) s:
            The raw risk-level value to normalize, typically a string but
            may be any type accepted by _norm_generic.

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
    # Descriptions like "AGE_>75" or "CHONS": the model is giving a risk factor
    # instead of a level. Try to infer from directionality.
    if ">" in t:
        return "high"
    if "<" in t:
        return "low"
    return t


def _norm_duration(s):
    """
    Normalizes a duration expression by mapping common continuation or
    cessation phrases to 'continue' or 'stop', and treating any numeric
    duration with a time unit as 'stop'; otherwise returns the generically
    normalized value.

    PARAMETERS
    ----------
        (Any) s:
            The raw duration value to normalize, typically a string or
            other value accepted by _norm_generic.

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
    if t in {"stop", "stopped", "no"}:
        return "stop"
    if re.search(r"\d", t) and re.search(
        r"(month|week|year|day|semaine|mois|jour|an)", t, re.I
    ):
        return "stop"
    return t


def _norm_molecule(s):
    """
    Normalizes a molecule or anticoagulant mention into a canonical
    category string, mapping known drug families and negations to
    standardized labels.

    PARAMETERS
    ----------
        (Any) s:
            The raw value to normalize, typically a string or value
            accepted by _norm_generic.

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
        for x in [
            "apix",
            "rivar",
            "dabig",
            "edox",
            "doac",
            "naco",
            "aod",
        ]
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
        ]
    ):
        return "lmwh"
    if "aspirin" in t or "asa" in t:
        return "aspirin"
    if t in {"none", "no", "na", "n/a", "null"}:
        return "none"
    return t


def _norm_dosage(s):
    """
    Normalizes a dosage string by applying generic normalization and then
    mapping common dosage modifiers to canonical tokens.

    PARAMETERS
    ----------
        (Any) s:
            The dosage string to normalize.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    t = _norm_generic(s)
    if "half" in t or "demi" in t:
        return "half_dose"
    if "full" in t or "pleine" in t:
        return "full_dose"
    if t in {"none", "no", "na", "n/a", "null"}:
        return "none"
    return t


def evaluate_llm_predictions(
    y_true_wide: pd.DataFrame,
    y_pred: pd.DataFrame,
    id_col: str = "case_id",
    cohort_col: str | None = "cohort",
) -> pd.DataFrame:
    """
    Evaluates LLM predictions against ground truth by canonicalizing the
    true labels, merging predictions on case ID, and computing per-case
    correctness flags and scores for thrombotic risk, bleeding risk,
    duration, molecule, and dosage.

    PARAMETERS
    ----------
        (DataFrame) y_true_wide:
            DataFrame containing ground truth labels in wide format; it is
            canonicalized internally and must include the id column and
            true values for thrombotic_risk, bleeding_risk, duration,
            molecule, and dosage, plus optionally the cohort column.

        (DataFrame) y_pred:
            DataFrame of model predictions containing the id column,
            required prediction columns (thrombotic_risk, bleeding_risk,
            duration, molecule, dosage), and optionally a cohort_name
            column.

        (str) id_col:
            (default: case_id)
            Name of the column that uniquely identifies each case in both
            DataFrames and is used as the merge key; defaults to
            'case_id'.

        (str | None) cohort_col:
            (default: cohort)
            Name of the column in y_true_wide that indicates the cohort
            for each case; if present, it is included in the output
            DataFrame; defaults to 'cohort'. If None, no cohort column is
            used.

    RETURNS
    -------
        (DataFrame) return[0]:
            A DataFrame with one row per case, containing the id column,
            optional cohort and cohort_name columns, and evaluation flags
            and scores: thrombotic_ok, bleeding_ok, duration_ok,
            molecule_ok, dosage_ok, base_score, extra_molecule,
            extra_dosage, and total_score.

    RAISES
    ------
        ValueError:
            If any of the required prediction columns (id_col,
            thrombotic_risk, bleeding_risk, duration, molecule, dosage)
            are missing from y_pred.
    """
    y_true = canonicalize_y_true(y_true_wide)

    required_cols = [
        id_col,
        "thrombotic_risk",
        "bleeding_risk",
        "duration",
        "molecule",
        "dosage",
    ]
    for col in required_cols:
        if col not in y_pred.columns:
            raise ValueError(f"Missing '{col}' in y_pred")

    cols_true = required_cols.copy()
    if cohort_col and cohort_col in y_true.columns:
        cols_true.append(cohort_col)

    merge_cols = required_cols.copy()
    extra_pred_cols = []
    if "cohort_name" in y_pred.columns:
        extra_pred_cols.append("cohort_name")

    df = y_true[cols_true].merge(
        y_pred[merge_cols + extra_pred_cols],
        on=id_col,
        how="inner",
        suffixes=("_true", "_pred"),
    )

    df["thrombotic_ok"] = (
        df["thrombotic_risk_true"].map(_norm_risk)
        == df["thrombotic_risk_pred"].map(_norm_risk)
    ).astype(int)
    df["bleeding_ok"] = (
        df["bleeding_risk_true"].map(_norm_risk)
        == df["bleeding_risk_pred"].map(_norm_risk)
    ).astype(int)
    df["duration_ok"] = (
        df["duration_true"].map(_norm_duration)
        == df["duration_pred"].map(_norm_duration)
    ).astype(int)

    df["molecule_ok_raw"] = (
        df["molecule_true"].map(_norm_molecule)
        == df["molecule_pred"].map(_norm_molecule)
    ).astype(int)
    df["dosage_ok_raw"] = (
        df["dosage_true"].map(_norm_dosage) == df["dosage_pred"].map(_norm_dosage)
    ).astype(int)

    df["molecule_ok"] = (df["duration_ok"] * df["molecule_ok_raw"]).astype(int)
    df["dosage_ok"] = (df["duration_ok"] * df["dosage_ok_raw"]).astype(int)

    df["base_score"] = df["thrombotic_ok"] + df["bleeding_ok"] + df["duration_ok"]
    df["extra_molecule"] = df["molecule_ok"]
    df["extra_dosage"] = df["dosage_ok"]
    df["total_score"] = df["base_score"] + df["extra_molecule"] + df["extra_dosage"]

    keep = [id_col]
    if cohort_col and cohort_col in df.columns:
        keep.append(cohort_col)
    if "cohort_name" in df.columns:
        keep.append("cohort_name")

    keep += [
        "thrombotic_ok",
        "bleeding_ok",
        "duration_ok",
        "molecule_ok",
        "dosage_ok",
        "base_score",
        "extra_molecule",
        "extra_dosage",
        "total_score",
    ]
    return df[keep].copy()


def save_run_output(
    out_path: str | Path,
    predictions: list[dict],
    export_cols: list[str],
    run_metadata: dict | None = None,
) -> Path:
    """
    Saves evaluation predictions to a CSV file and a companion JSON file
    containing metadata and full predictions, returning the CSV path.

    PARAMETERS
    ----------
        (str | Path) out_path:
            Destination file path for the CSV output; a sibling .json file
            is also created.

        (list[dict]) predictions:
            List of prediction dictionaries to be sorted by case_id and
            exported.

        (list[str]) export_cols:
            Column names to include in the CSV output.

        (dict | None) run_metadata:
            (default: None)
            Optional metadata dictionary stored in the JSON output;
            defaults to None.

    RETURNS
    -------
        (Path) return[0]:
            The resolved Path of the written CSV file.

    RAISES
    ------
        None
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    predictions = sorted(predictions, key=lambda p: int(p.get("case_id", 0)))
    df = pd.DataFrame(predictions)
    df[export_cols].to_csv(out_path, index=False)

    json_path = out_path.with_suffix(".json")
    _EXCLUDE = {
        "thrombotic_ok",
        "bleeding_ok",
        "duration_ok",
        "molecule_ok",
        "dosage_ok",
        "base_score",
        "extra_molecule",
        "extra_dosage",
        "total_score",
        "gold_thrombotic_risk",
        "gold_bleeding_risk",
        "gold_duration",
        "gold_molecule",
        "gold_dosage",
    }
    json_predictions = [
        {k: v for k, v in p.items() if k not in _EXCLUDE} for p in predictions
    ]
    json_data: dict = {
        "metadata": run_metadata or {},
        "predictions": json_predictions,
    }
    json_path.write_text(
        json.dumps(json_data, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print(f"  CSV: {out_path}")
    print(f"  JSON: {json_path}  ({len(predictions)} cases)")
    return out_path
