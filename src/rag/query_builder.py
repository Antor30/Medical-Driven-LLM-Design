"""Construction et réécriture des requêtes RAG depuis les données structurées patient.

Deux stratégies :
1. `_row_to_deterministic_rag_query` : query déterministe basée sur les colonnes du dataset.
2. `_rewrite_query_with_llm` : réécriture LLM pour optimiser la récupération (avec cache disque).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from .config import _RAG_QUERY_REWRITE_PROMPT_VERSION, DATADIR
from .utils import _hash, _safe_name

# ---------------------------------------------------------------------------
# Helpers de normalisation des valeurs du dataset
# ---------------------------------------------------------------------------


def _yn(v: Any) -> bool:
    """
    Coerces a value into a boolean yes/no indicator, treating None, NaN,
    and non-1 values as false.

    PARAMETERS
    ----------
        (Any) v:
            The value to interpret as a boolean.

    RETURNS
    -------
        (bool) return[0]:
            True if the value represents yes/1, otherwise False.

    RAISES
    ------
        None
    """
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return False
    if isinstance(v, bool):
        return bool(v)
    try:
        return int(float(v)) == 1
    except Exception:
        t = str(v).strip().lower()
        return t in {"1", "true", "yes", "y"}


def _bucket_age(age: Any) -> str | None:
    """
    Converts an age value into a predefined age bucket string, or returns
    None if the value cannot be interpreted as a number.

    PARAMETERS
    ----------
        (Any) age:
            The age value to bucket; may be a number or a string
            convertible to a float.

    RETURNS
    -------
        (str | None) return[0]:
            The age bucket as one of '<50', '50-64', '65-74', or '75+', or
            None if the age cannot be converted to a float.

    RAISES
    ------
        None
    """
    try:
        a = float(age)
    except Exception:
        return None
    if a < 50:
        return "<50"
    if a < 65:
        return "50-64"
    if a < 75:
        return "65-74"
    return "75+"


def _bucket_bmi(bmi: Any) -> str | None:
    """
    Categorizes a BMI value into a weight category, or returns None if the
    value cannot be interpreted as a number.

    PARAMETERS
    ----------
        (Any) bmi:
            The BMI value to bucket, expected to be convertible to a
            float.

    RETURNS
    -------
        (str | None) return[0]:
            The weight category as one of 'underweight', 'normal',
            'overweight', or 'obesity', or None if the input is invalid.

    RAISES
    ------
        None
    """
    try:
        b = float(bmi)
    except Exception:
        return None
    if b < 18.5:
        return "underweight"
    if b < 25:
        return "normal"
    if b < 30:
        return "overweight"
    return "obesity"


# ---------------------------------------------------------------------------
# Extraction partagée des signaux structurés
# ---------------------------------------------------------------------------


def _extract_row_signals(row: pd.Series) -> dict:
    """
    Extracts clinically relevant signals from a patient data row into a
    structured dictionary.

    PARAMETERS
    ----------
        (Series) row:
            A pandas Series representing a single patient record with
            columns for vignette, case_id, clinical events, risk factors,
            demographics, etc.

    RETURNS
    -------
        (dict) return[0]:
            A dictionary containing extracted signals: case_id, vignette,
            events, provokers, thrombosis_risk, bleeding_risk, sex_label,
            age_bucket, and bmi_bucket.

    RAISES
    ------
        None
    """
    vignette = str(row.get("english_vignette", "") or "").strip()
    case_id = row.get("case_id", "?")

    events: list[str] = []
    if _yn(row.get("Uncomplicated pulmonary embolism (type I)")):
        events.append("non-severe pulmonary embolism")
    if _yn(row.get("Pulmonary embolism type IIa / IIb / III")):
        events.append("more severe pulmonary embolism")
    if _yn(row.get("Proximal deep vein thrombosis")):
        events.append("proximal DVT")
    if _yn(row.get("Distal deep vein thrombosis")):
        events.append("distal DVT")
    if _yn(row.get("Proximal recurrence")):
        events.append("recurrent VTE")

    provokers: list[str] = []
    if _yn(row.get("Cancer")):
        provokers.append("active cancer")
    if _yn(row.get("Surgery / trauma")):
        provokers.append("recent surgery/trauma")
    if _yn(row.get("Acute medical condition")):
        provokers.append("acute medical illness")
    if _yn(row.get("Pregnancy and postpartum")):
        provokers.append("pregnancy/postpartum")
    if _yn(row.get("Hormonal contraception")):
        provokers.append("hormonal contraception")
    if _yn(row.get("Long-haul air travel")):
        provokers.append("long-haul travel")

    thrombosis_risk: list[str] = []
    if _yn(row.get("APS: Anti-B2GP1 and anticardiolipin antibodies > 5")):
        thrombosis_risk.append("antiphospholipid syndrome / APS")
    if _yn(
        row.get(
            "Mild inherited thrombophilia: isolated Factor V Leiden, isolated F2 G20210A, moderate protein C/S deficiency"
        )
    ):
        thrombosis_risk.append("mild inherited thrombophilia")
    if _yn(
        row.get(
            "Severe inherited thrombophilia: protein S deficiency + factor II mutation"
        )
    ):
        thrombosis_risk.append("severe inherited thrombophilia")
    if _yn(row.get("First-degree family history of VTE (parents, siblings)")):
        thrombosis_risk.append("family history of VTE")

    bleeding_risk: list[str] = []
    if _yn(row.get("Chronic kidney disease (GFR < 30)")):
        bleeding_risk.append("severe chronic kidney disease")
    if _yn(row.get("Low body weight")):
        bleeding_risk.append("low body weight")

    sex = row.get("Sex (female = 1)")
    sex_label = None
    if sex is not None and not (isinstance(sex, float) and pd.isna(sex)):
        sex_label = "female" if _yn(sex) else "male"

    age_bucket = _bucket_age(row.get("Age"))
    bmi_bucket = _bucket_bmi(row.get("BMI"))

    return {
        "case_id": case_id,
        "vignette": vignette,
        "events": events,
        "provokers": provokers,
        "thrombosis_risk": thrombosis_risk,
        "bleeding_risk": bleeding_risk,
        "sex_label": sex_label,
        "age_bucket": age_bucket,
        "bmi_bucket": bmi_bucket,
    }


def _format_demo(sig: dict) -> str:
    """
    Formats a patient's demographic information into a human-readable
    profile string, including sex, age bucket, and BMI bucket when
    available.

    PARAMETERS
    ----------
        (dict) sig:
            Dictionary containing patient demographic fields, including
            'sex_label', 'age_bucket', and 'bmi_bucket'.

    RETURNS
    -------
        (str) return[0]:
            A formatted patient profile string, or an empty string if no
            demographic signals are present.

    RAISES
    ------
        None
    """
    bits = [
        x
        for x in [
            sig["sex_label"],
            f"age {sig['age_bucket']}" if sig["age_bucket"] else None,
            f"BMI {sig['bmi_bucket']}" if sig["bmi_bucket"] else None,
        ]
        if x
    ]
    return "Patient profile: " + ", ".join(bits) + "." if bits else ""


def _has_structured_signal(sig: dict) -> bool:
    """
    Determines whether the given signal dictionary contains any structured
    signal fields with non-empty values.

    PARAMETERS
    ----------
        (dict) sig:
            The signal dictionary to inspect for structured signal fields.

    RETURNS
    -------
        (bool) return[0]:
            True if any of the structured signal fields (events,
            provokers, thrombosis_risk, bleeding_risk, sex_label,
            age_bucket, bmi_bucket) is truthy; False otherwise.

    RAISES
    ------
        None
    """
    return any(
        [
            bool(sig["events"]),
            bool(sig["provokers"]),
            bool(sig["thrombosis_risk"]),
            bool(sig["bleeding_risk"]),
            bool(sig["sex_label"]),
            bool(sig["age_bucket"]),
            bool(sig["bmi_bucket"]),
        ]
    )


# ---------------------------------------------------------------------------
# Construction de la requête unique déterministe
# ---------------------------------------------------------------------------


def _row_to_deterministic_rag_query(row: pd.Series) -> str:
    """
    Builds a deterministic RAG query string from a patient row, using
    structured signals when available and falling back to the raw
    vignette.

    PARAMETERS
    ----------
        (Series) row:
            A pandas Series containing patient data, including case_id,
            vignette, and extracted signals.

    RETURNS
    -------
        (str) return[0]:
            A formatted string query for retrieval-augmented generation,
            including clinical topic, case details, and reference needs.

    RAISES
    ------
        None
    """
    sig = _extract_row_signals(row)

    topic = (
        "Clinical topic: venous thromboembolism (VTE) management; "
        + "anticoagulation duration and extended-treatment drug/dose selection; "
        + "thrombotic vs bleeding risk assessment."
    )

    if _has_structured_signal(sig):
        parts: list[str] = [topic]
        parts.append(f"Case id: {sig['case_id']}.")

        if sig["events"]:
            parts.append("Event: " + ", ".join(sig["events"]) + ".")
        if sig["provokers"]:
            parts.append(
                "Context/provoking factors: " + ", ".join(sig["provokers"]) + "."
            )
        else:
            parts.append(
                "Context: consider unprovoked vs provoked VTE and recurrence risk."
            )

        demo = _format_demo(sig)
        if demo:
            parts.append(demo)
        if sig["thrombosis_risk"]:
            parts.append(
                "Thrombotic risk factors: " + ", ".join(sig["thrombosis_risk"]) + "."
            )
        if sig["bleeding_risk"]:
            parts.append(
                "Bleeding risk factors: " + ", ".join(sig["bleeding_risk"]) + "."
            )
        parts.append(
            "Need references on: thrombotic risk stratification, bleeding risk, duration (stop vs continue), and anticoagulant choice/dose."
        )
        return "\n".join(parts).strip()

    vignette_clean = re.sub(r"\s+", " ", sig["vignette"]).strip()
    if not vignette_clean:
        vignette_clean = "(no vignette provided)"

    return (
        topic
        + "\n"
        + f"Case id: {sig['case_id']}.\n"
        + "Patient vignette (verbatim): "
        + vignette_clean
        + "\nNeed references on: thrombotic risk, bleeding risk, anticoagulation duration, and drug/dose selection."
    ).strip()


# ---------------------------------------------------------------------------
# Multi-queries : une requête focalisée par dimension clinique
# ---------------------------------------------------------------------------


def build_multi_queries_from_row(row: pd.Series) -> dict[str, str]:
    """
    Builds a dictionary of four domain-specific query strings (thrombotic,
    bleeding, duration, drug_dose) for a patient row, using structured
    signals when available and falling back to the vignette text.

    PARAMETERS
    ----------
        (Series) row:
            A pandas Series containing patient data, typically one row
            from a dataframe, with fields used to extract signals such as
            events, provokers, demographics, and risk factors.

    RETURNS
    -------
        (dict[str, str]) return[0]:
            A dictionary mapping query keys ('thrombotic', 'bleeding',
            'duration', 'drug_dose') to formatted query strings for
            retrieval.

    RAISES
    ------
        None
    """
    sig = _extract_row_signals(row)

    if not _has_structured_signal(sig):
        v = re.sub(r"\s+", " ", sig["vignette"]).strip() or sig["vignette"]
        return {
            "thrombotic": f"Thrombotic risk & recurrence assessment. Vignette: {v}",
            "bleeding": f"Bleeding risk assessment. Vignette: {v}",
            "duration": f"Anticoagulation duration — stop vs continue. Vignette: {v}",
            "drug_dose": f"Anticoagulant choice & dosing. Vignette: {v}",
        }

    demo = _format_demo(sig)

    # --- 1. Thrombotic risk ---
    t_parts = [
        "Thrombotic risk assessment and recurrence risk stratification for venous thromboembolism."
    ]
    if sig["events"]:
        t_parts.append("Index VTE event: " + ", ".join(sig["events"]) + ".")
    else:
        t_parts.append("Index VTE event type must be extracted from the vignette.")
    if sig["provokers"]:
        t_parts.append(
            "Provoking/triggering factors: " + ", ".join(sig["provokers"]) + "."
        )
    else:
        t_parts.append(
            "Unprovoked VTE — no transient provoking factor identified; assess long-term recurrence risk."
        )
    if demo:
        t_parts.append(demo)
    if sig["thrombosis_risk"]:
        t_parts.append(
            "Persistent thrombotic risk factors: "
            + ", ".join(sig["thrombosis_risk"])
            + "."
        )
    t_parts.append(
        "Medical question: Is this patient at HIGH or LOW risk of VTE recurrence? "
        "What clinical features, risk scores, and guideline criteria determine recurrence risk? "
        "Provide references that define high-risk vs low-risk categories for thrombotic recurrence."
    )

    # --- 2. Bleeding risk ---
    b_parts = [
        "Bleeding risk assessment for anticoagulation: advanced age (>65, >75), renal impairment (CrCl, creatinine clearance, eGFR, CKD), low body weight (<50kg), antiplatelet therapy, prior bleeding or history of bleeding, active cancer, concomitant NSAID, uncontrolled hypertension."
    ]
    if demo:
        b_parts.append(demo)
    if sig["bleeding_risk"]:
        b_parts.append(
            "Bleeding risk factors present: " + ", ".join(sig["bleeding_risk"]) + "."
        )
    else:
        b_parts.append(
            "No major bleeding risk factors identified from structured data; check vignette for age-related risk, renal function, body weight, concomitant medications."
        )
    b_parts.append(
        "Medical question: Is this patient at HIGH or LOW bleeding risk? "
        "What clinical features, risk factors (age, renal function, antiplatelet therapy, history of bleeding), and guideline criteria determine bleeding risk? "
        "Provide references that define high-risk vs low-risk categories for anticoagulation-related bleeding."
    )

    # --- 3. Duration (stop vs continue) ---
    d_parts = [
        "Venous thromboembolism: anticoagulation duration — stop versus continue (extended) therapy."
    ]
    if sig["events"]:
        d_parts.append("Index event: " + ", ".join(sig["events"]) + ".")
    if sig["provokers"]:
        d_parts.append("Provoked by: " + ", ".join(sig["provokers"]) + ".")
    else:
        d_parts.append("Unprovoked VTE — consider extended anticoagulation.")
    d_parts.append(
        "Need guidelines on: duration of anticoagulation for VTE, when to stop vs continue, criteria for extended/indefinite therapy, risk-stratified duration recommendations."
    )

    # --- 4. Drug / dose ---
    m_parts = [
        "Venous thromboembolism: anticoagulant choice (DOAC, VKA, LMWH, aspirin) and dosing (full vs half)."
    ]
    if sig["events"]:
        m_parts.append("Event: " + ", ".join(sig["events"]) + ".")
    if sig["provokers"]:
        m_parts.append("Context: " + ", ".join(sig["provokers"]) + ".")
    if demo:
        m_parts.append(demo)
    if sig["bleeding_risk"]:
        m_parts.append(
            "Bleeding risk factors affecting dose: "
            + ", ".join(sig["bleeding_risk"])
            + "."
        )
    m_parts.append(
        "Need references on: anticoagulant choice, dosing (full dose vs half dose), drug-specific recommendations."
    )

    return {
        "thrombotic": "\n".join(t_parts).strip(),
        "bleeding": "\n".join(b_parts).strip(),
        "duration": "\n".join(d_parts).strip(),
        "drug_dose": "\n".join(m_parts).strip(),
    }


# ---------------------------------------------------------------------------
# Supplement queries for role-biased retrieval (optimist / pessimist)
# ---------------------------------------------------------------------------
# Design principle: these are EMBBEDING queries, NOT LLM instructions.
# They use real guideline vocabulary for directional bias, anchored on
# the patient's actual signals from _extract_row_signals().
# ---------------------------------------------------------------------------


def _format_signals(sig: dict) -> str:
    """
    Formats a signal dictionary into a single human-readable string by
    joining event, provoker, risk, and demographic components with a pipe
    separator.

    PARAMETERS
    ----------
        (dict) sig:
            A dictionary containing signal data with keys such as
            'events', 'provokers', 'thrombosis_risk', 'bleeding_risk', and
            any fields expected by _format_demo.

    RETURNS
    -------
        (str) return[0]:
            The formatted signal string, or an empty string if no
            components are present.

    RAISES
    ------
        None
    """
    parts = []
    if sig["events"]:
        parts.append("event: " + ", ".join(sig["events"]))
    if sig["provokers"]:
        parts.append("provoked by: " + ", ".join(sig["provokers"]))
    else:
        parts.append("unprovoked")
    if sig["thrombosis_risk"]:
        parts.append("thrombophilia risk: " + ", ".join(sig["thrombosis_risk"]))
    if sig["bleeding_risk"]:
        parts.append("bleeding risk: " + ", ".join(sig["bleeding_risk"]))
    demo = _format_demo(sig)
    if demo:
        parts.append(demo)
    return " | ".join(parts)


def build_optimist_supplement_query(row: pd.Series) -> str:
    """
    Builds a supplementary query string for an optimist RAG scenario by
    combining the patient's structured signals with a predefined
    optimistic direction prompt.

    PARAMETERS
    ----------
        (Series) row:
            A pandas Series containing patient data fields used to extract
            and format structured signals.

    RETURNS
    -------
        (str) return[0]:
            The formatted optimist supplement query string.

    RAISES
    ------
        None
    """
    sig = _extract_row_signals(row)
    factual = _format_signals(sig)

    direction = (
        "low thrombotic risk low bleeding risk favorable prognosis "
        "low recurrence risk outpatient management eligible "
        "short-term anticoagulation protective factors "
        "low-risk VTE stratification criteria"
    )

    return f"{factual} {direction}"


def build_pessimist_supplement_query(row: pd.Series) -> str:
    """
    Builds a pessimistic supplement query string by combining formatted
    patient signals with a fixed set of high-risk VTE stratification
    terms.

    PARAMETERS
    ----------
        (Series) row:
            A pandas Series containing patient data from which structured
            signals are extracted and formatted.

    RETURNS
    -------
        (str) return[0]:
            The composed query string consisting of the formatted signals
            followed by the pessimistic direction phrase.

    RAISES
    ------
        None
    """
    sig = _extract_row_signals(row)
    factual = _format_signals(sig)

    direction = (
        "high thrombotic risk high bleeding risk recurrence risk "
        "extended anticoagulation high-risk features "
        "mortality risk dose reduction required "
        "high-risk VTE stratification criteria"
    )

    return f"{factual} {direction}"


# ---------------------------------------------------------------------------
# Réécriture LLM avec cache disque
# ---------------------------------------------------------------------------


def _rewrite_query_with_llm(
    *,
    llm_client: Any,
    model: str,
    row: dict,
    temperature: float = 0.0,
) -> str:
    """
    Rewrites the English vignette from the given row into a compact
    clinical retrieval query using the provided LLM client, falling back
    to the original vignette if the model returns empty or whitespace.

    PARAMETERS
    ----------
        (Any) llm_client:
            An object with a completion method that accepts model,
            messages, and temperature, returning a response with a string
            or similar.

        (str) model:
            The identifier of the language model to use for the rewrite.

        (dict) row:
            A dictionary that must contain an 'english_vignette' key whose
            value is the source text to rewrite.

        (float) temperature:
            (default: 0.0)
            Sampling temperature for the LLM call; defaults to 0.0 for
            deterministic output.

    RETURNS
    -------
        (str) return[0]:
            The rewritten clinical retrieval query as a string, or the
            original english_vignette if the LLM output is empty or
            whitespace.

    RAISES
    ------
        None
    """
    sys_msg = (
        "You are a careful medical librarian. "
        "Rewrite the input into a short retrieval query for medical guideline search. "
        "Do NOT add new facts. Prefer qualitative clinical concepts over raw numbers. "
        "Return plain text only (no bullet numbering required, no code fences)."
    )
    user_msg = (
        "Rewrite this into a compact clinical retrieval query (3-8 lines):\n\n"
        + row["english_vignette"]
    )

    out = llm_client.completion(
        model=model,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=temperature,
    )
    return (out or "").strip() or row["english_vignette"]


def _default_query_cache_dir() -> Path:
    """
    Returns the default directory path used for caching RAG queries.

    PARAMETERS
    ----------
        None

    RETURNS
    -------
        (Path) return[0]:
            A Path object pointing to the default query cache directory.

    RAISES
    ------
        None
    """
    return Path(DATADIR) / "rag_query_cache"


def _query_cache_key(
    *,
    deterministic_query: str,
    model: str,
    prompt_version: str = _RAG_QUERY_REWRITE_PROMPT_VERSION,
) -> str:
    """
    Builds a deterministic cache key from the prompt version, model name,
    and deterministic query by hashing their combined payload.

    PARAMETERS
    ----------
        (str) deterministic_query:
            The deterministic query string used as part of the cache key
            payload.

        (str) model:
            The model identifier used as part of the cache key payload.

        (str) prompt_version:
            (default: _RAG_QUERY_REWRITE_PROMPT_VERSION)
            The prompt version string used as part of the cache key
            payload; defaults to _RAG_QUERY_REWRITE_PROMPT_VERSION.

    RETURNS
    -------
        (str) return[0]:
            A 12-character hash string uniquely identifying the given
            prompt version, model, and deterministic query.

    RAISES
    ------
        None
    """
    payload = f"{prompt_version}\n{model}\n{deterministic_query}"
    return _hash(payload, n=12)


def get_formatted_rag_input(
    row: pd.Series,
    *,
    llm_client: Any | None = None,
    llm_model: str | None = None,
    rewrite_temperature: float = 0.0,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    refresh_cache: bool = False,
    cache_namespace: str = "default",
) -> str:
    """
    Generates the formatted RAG input for a patient row, optionally
    rewriting it with an LLM and caching the result.

    PARAMETERS
    ----------
        (Series) row:
            The patient row containing clinical and demographic data used
            to build the RAG query.

        (Any | None) llm_client:
            (default: None)
            Optional client used to rewrite the query; if None, the
            deterministic query is returned unchanged.

        (str | None) llm_model:
            (default: None)
            Model identifier required when llm_client is provided; raises
            ValueError if missing.

        (float) rewrite_temperature:
            (default: 0.0)
            Sampling temperature for the LLM rewrite; lower values make
            output more deterministic.

        (str | Path | None) cache_dir:
            (default: None)
            Directory for caching rewritten queries; defaults to a
            system-appropriate cache directory.

        (bool) use_cache:
            (default: True)
            Whether to read and write the rewritten query from/to the
            cache.

        (bool) refresh_cache:
            (default: False)
            If True, ignores any existing cached query and rewrites again.

        (str) cache_namespace:
            (default: default)
            Subdirectory name under cache_dir to scope cached queries.

    RETURNS
    -------
        (str) return[0]:
            The final formatted RAG input string, either deterministic or
            LLM-rewritten.

    RAISES
    ------
        ValueError:
            Raised when llm_client is set but llm_model is not provided.
    """
    deterministic = _row_to_deterministic_rag_query(row)

    if llm_client is None:
        return deterministic

    if not llm_model:
        raise ValueError("llm_model must be provided when llm_client is set")

    # Caching only matters for rewritten queries
    base_dir = Path(cache_dir) if cache_dir is not None else _default_query_cache_dir()
    ns = _safe_name(cache_namespace)
    case_id = row.get("case_id", "?")
    key = _query_cache_key(deterministic_query=deterministic, model=llm_model)
    path = base_dir / ns / f"case_{case_id}_{key}.txt"

    if use_cache and not refresh_cache and path.exists():
        try:
            return path.read_text(encoding="utf-8").strip() or deterministic
        except Exception:
            # If cache is unreadable for any reason, fall back gracefully.
            pass

    rewritten = _rewrite_query_with_llm(
        llm_client=llm_client,
        model=llm_model,
        row=row,
        temperature=rewrite_temperature,
    )

    if use_cache:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(rewritten + "\n", encoding="utf-8")
        except Exception:
            # Cache write failures should not break the pipeline.
            pass

    return rewritten
