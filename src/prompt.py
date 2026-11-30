import pandas as pd
from pathlib import Path

# Just to remember the column names in df_x after renaming
FEATURE_COLS = [
    "case_id",
    "Uncomplicated pulmonary embolism (type I)",
    "Pulmonary embolism type IIa / IIb / III",
    "Proximal deep vein thrombosis",
    "Proximal recurrence",
    "Distal deep vein thrombosis",
    "BMI",
    "Low body weight",
    "Chronic kidney disease (GFR < 30)",
    "APS: Anti-B2GP1 and anticardiolipin antibodies > 5",
    "Mild inherited thrombophilia: isolated Factor V Leiden, isolated F2 G20210A, moderate protein C/S deficiency",
    "Severe inherited thrombophilia: protein S deficiency + factor II mutation",
    "First-degree family history of VTE (parents, siblings)",
    "Cancer",
    "Post-thrombotic syndrome: leg heaviness/pain after thrombosis",
    "Hormonal contraception",
    "Pregnancy and postpartum",
    "Long-haul air travel",
    "Surgery / trauma",
    "Acute medical condition",
    "Sex (female = 1)",
    "Age",
    "cohort",
]

# Load prompt templates once at import time
_PROMPTS_DIR = Path(__file__).parent / "prompts"

SYSTEM_PROMPT: str = (
    (_PROMPTS_DIR / "one_prompt_system.txt").read_text(encoding="utf-8").strip()
)
SYSTEM_PROMPT_RAG: str = (
    (_PROMPTS_DIR / "one_prompt_rag_system.txt").read_text(encoding="utf-8").strip()
)
USER_PROMPT_TEMPLATE: str = (
    (_PROMPTS_DIR / "one_prompt.txt").read_text(encoding="utf-8").strip()
)


def row_to_clinical_vignette(row: pd.Series) -> str:
    # In the parsed dataset, we store the vignette directly
    """
    Extracts and returns the clinical vignette text stored in the row's
    'english_vignette' field as a string.

    PARAMETERS
    ----------
        (Series) row:
            A pandas Series representing a parsed dataset row that
            contains an 'english_vignette' column.

    RETURNS
    -------
        (str) return[0]:
            The value of the 'english_vignette' column converted to a
            string.

    RAISES
    ------
        None
    """
    vignette = str(row.get("english_vignette"))
    return vignette


def build_llm_prompt_from_row(row: pd.Series) -> str:
    """
    Builds an LLM user prompt by converting a data row into a clinical
    vignette and inserting it into the prompt template.

    PARAMETERS
    ----------
        (Series) row:
            A pandas Series containing the data fields needed to construct
            the clinical vignette.

    RETURNS
    -------
        (str) return[0]:
            The formatted user prompt string with the clinical vignette
            substituted into the template.

    RAISES
    ------
        None
    """
    vignette = row_to_clinical_vignette(row)
    return USER_PROMPT_TEMPLATE.format(vignette=vignette)


def build_rag_prompt_from_row(row: pd.Series, ctx_block: str) -> str:
    """
    Builds a RAG prompt string that combines a clinical vignette derived
    from the given row with a block of medical references, instructing the
    model to base its recommendation on those references.

    PARAMETERS
    ----------
        (Series) row:
            The pandas Series containing patient or case data used to
            generate the clinical vignette.

        (str) ctx_block:
            A string containing medical reference text to be included as
            the primary evidence in the prompt.

    RETURNS
    -------
        (str) return[0]:
            The formatted prompt string with medical references, clinical
            vignette, and instructions for the model.

    RAISES
    ------
        None
    """
    vignette = row_to_clinical_vignette(row)

    return f"""--- Medical references ---
{ctx_block}

--- Clinical vignette ---
{vignette}

Base your recommendation on the references above. They are the primary evidence.
Cite which reference(s) support each part of your decision using [nom_du_doc.pdf] format.
If the references partially cover the case, extrapolate from the closest matching evidence."""
