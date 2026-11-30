from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

import logging

from .llm import ApiLLMClient
from .prompt import build_llm_prompt_from_row, row_to_clinical_vignette

PROMPTS_DIR = Path(__file__).parent / "prompts"

# Token budget for the two upstream debater agents (optimist / pessimist).
# These outputs are only intermediate evidence feeding the arbiter, so they
# don't need a huge ceiling. Keeping them small cuts cost a lot (the old
# code forced max_tokens=12288 per agent on API calls) while still leaving
# enough headroom to return a full response.
DEFAULT_AGENT_MAX_TOKENS = 3000
# Cheap reasoning level for the intermediate agents. The global config may
# request an expensive level (e.g. "xhigh"); clamp the *debaters'* hidden
# thinking so we don't burn tokens before the arbiter ever sees them.
DEFAULT_AGENT_REASONING_EFFORT = "medium"


def _load(agent_name: str, kind: str, rag: bool = False) -> str:
    """
    Loads and returns the text content of a prompt file, optionally using
    the RAG variant.

    PARAMETERS
    ----------
        (str) agent_name:
            The base name of the prompt file without extension.

        (str) kind:
            The prompt variant suffix (e.g., 'system' or 'user').

        (bool) rag:
            (default: False)
            If True, inserts '_rag' before the kind suffix in the
            filename.

    RETURNS
    -------
        (str) return[0]:
            The trimmed text content of the prompt file.

    RAISES
    ------
        None
    """
    infix = "_rag" if rag else ""
    return (PROMPTS_DIR / f"{agent_name}{infix}_{kind}.txt").read_text().strip()


def _build_references_suffix(ctx_block: str | None) -> str:
    """
    Builds a formatted references suffix from the given context block, or
    an empty string if the block is missing or blank.

    PARAMETERS
    ----------
        (str | None) ctx_block:
            The medical references context block to include in the suffix;
            may be None or whitespace-only.

    RETURNS
    -------
        (str) return[0]:
            The formatted references suffix string, or an empty string
            when ctx_block is absent or blank.

    RAISES
    ------
        None
    """
    if not ctx_block or not str(ctx_block).strip():
        return ""

    return f"""

--- Medical references ---
{ctx_block}
""".rstrip()


def build_agent_optimist_prompt_from_row(
    row: pd.Series,
    ctx_block: str | None = None,
    rag: bool = False,
) -> str:
    """
    Builds the optimist agent prompt for a given patient row by converting
    the row into a clinical vignette and appending optional reference
    context.

    PARAMETERS
    ----------
        (Series) row:
            A pandas Series containing patient or case data used to
            generate the clinical vignette.

        (str | None) ctx_block:
            (default: None)
            An optional string of reference context appended as a suffix
            to the prompt; defaults to None.

        (bool) rag:
            (default: False)
            A boolean flag indicating whether retrieval-augmented
            generation mode should be used when loading the prompt
            template; defaults to False.

    RETURNS
    -------
        (str) return[0]:
            The formatted optimist agent prompt as a string.

    RAISES
    ------
        None
    """
    vignette = row_to_clinical_vignette(row)
    refs = _build_references_suffix(ctx_block)
    return _load("agent_optimist", "prompt", rag=rag).format(
        vignette=vignette, refs=refs
    )


def build_agent_pessimist_prompt_from_row(
    row: pd.Series,
    ctx_block: str | None = None,
    rag: bool = False,
) -> str:
    """
    Builds the pessimist agent prompt from a patient row, optionally
    including a context block and retrieval-augmented generation
    formatting.

    PARAMETERS
    ----------
        (Series) row:
            The pandas Series containing patient data used to generate the
            clinical vignette.

        (str | None) ctx_block:
            (default: None)
            An optional context block string appended as references in the
            prompt; defaults to None.

        (bool) rag:
            (default: False)
            A boolean flag indicating whether to use the
            retrieval-augmented generation prompt template; defaults to
            False.

    RETURNS
    -------
        (str) return[0]:
            The formatted pessimist agent prompt string.

    RAISES
    ------
        None
    """
    vignette = row_to_clinical_vignette(row)
    refs = _build_references_suffix(ctx_block)
    return _load("agent_pessimist", "prompt", rag=rag).format(
        vignette=vignette, refs=refs
    )


def build_final_arbiter_prompt_from_row(
    row: pd.Series,
    *,
    agent1_response: str,
    agent2_response: str,
    ctx_block: str | None = None,
) -> str:
    """
    Builds the final arbiter prompt by combining a clinical vignette
    derived from the row, optional reference context, and the two agent
    responses into a formatted template.

    PARAMETERS
    ----------
        (Series) row:
            The pandas Series containing patient or case data used to
            generate the clinical vignette for the prompt.

        (str) agent1_response:
            The response text from the first agent, inserted into the
            arbiter prompt for evaluation.

        (str) agent2_response:
            The response text from the second agent, inserted into the
            arbiter prompt for evaluation.

        (str | None) ctx_block:
            (default: None)
            An optional context block string used to build the references
            suffix; when None, no reference suffix is included.

    RETURNS
    -------
        (str) return[0]:
            The fully formatted arbiter prompt as a string, ready to be
            sent to the arbiter model.

    RAISES
    ------
        None
    """
    vignette = row_to_clinical_vignette(row)
    refs = _build_references_suffix(ctx_block)
    return _load("agent_arbiter", "prompt").format(
        vignette=vignette,
        refs=refs,
        agent1_response=agent1_response,
        agent2_response=agent2_response,
    )


def _merge_arbiter_context(
    decision_ctx_block: str | None,
    risks_ctx_block: str | None = None,
    optimist_supplement_block: str | None = None,
    pessimist_supplement_block: str | None = None,
) -> str | None:
    """
    Merges the provided context blocks into a single formatted string,
    including only non-empty blocks with appropriate section headers.

    PARAMETERS
    ----------
        (str | None) decision_ctx_block:
            The core decision evidence block to include under the
            'DECISION EVIDENCE' header if non-empty.

        (str | None) risks_ctx_block:
            (default: None)
            The neutral risk evidence block to include under the 'NEUTRAL
            RISK EVIDENCE' header if non-empty.

        (str | None) optimist_supplement_block:
            (default: None)
            The optimist supplement block to include under the 'OPTIMIST
            SUPPLEMENT' header if non-empty.

        (str | None) pessimist_supplement_block:
            (default: None)
            The pessimist supplement block to include under the 'PESSIMIST
            SUPPLEMENT' header if non-empty.

    RETURNS
    -------
        (str | None) return[0]:
            The combined context string with sections separated by blank
            lines, or None if no non-empty blocks are provided.

    RAISES
    ------
        None
    """
    blocks: list[str] = []

    if risks_ctx_block and str(risks_ctx_block).strip():
        blocks.append(
            "### NEUTRAL RISK EVIDENCE (thrombotic + bleeding)\n" + risks_ctx_block
        )
    if optimist_supplement_block and str(optimist_supplement_block).strip():
        blocks.append(
            "### OPTIMIST SUPPLEMENT (low-risk oriented retrieval)\n"
            + optimist_supplement_block
        )
    if pessimist_supplement_block and str(pessimist_supplement_block).strip():
        blocks.append(
            "### PESSIMIST SUPPLEMENT (high-risk oriented retrieval)\n"
            + pessimist_supplement_block
        )

    # Decision context is always included (it's the core arbiter domain)
    if decision_ctx_block and str(decision_ctx_block).strip():
        blocks.append(
            "### DECISION EVIDENCE (duration + drug/dose)\n" + decision_ctx_block
        )

    if not blocks:
        return None
    return "\n\n".join(blocks)


def build_prompt_with_optional_agents(
    *,
    row: pd.Series,
    use_pre_agents: bool,
    llm_client,
    model: str,
    temperature: float,
    seed: int | None,
    risks_ctx_block: str | None = None,
    optimist_ctx_block: str | None = None,
    pessimist_ctx_block: str | None = None,
    decision_ctx_block: str | None = None,
    optimist_supplement_block: str | None = None,
    pessimist_supplement_block: str | None = None,
    extra_gen: dict | None = None,
    agent_max_tokens: int | None = None,
    agent_reasoning_effort: str | None = None,
) -> tuple[str, dict[str, str]]:
    """
    Builds the final LLM prompt for a row, optionally generating optimist
    and pessimist agent responses first and merging them into an arbiter
    prompt.

    PARAMETERS
    ----------
        (Series) row:
            The data row containing the case to be analyzed and used to
            construct the prompt.

        (bool) use_pre_agents:
            Whether to run the optimist and pessimist agents before
            building the final arbiter prompt.

        (Any) llm_client:
            The client object used to call the LLM for agent completions.

        (str) model:
            The model identifier to use for agent completions.

        (float) temperature:
            The sampling temperature to use for agent completions.

        (int | None) seed:
            An optional seed to make agent completions reproducible; if
            None, no seed is passed.

        (str | None) risks_ctx_block:
            (default: None)
            Optional context block describing risks; used as fallback for
            agent-specific blocks.

        (str | None) optimist_ctx_block:
            (default: None)
            Optional context block for the optimist agent; overrides
            risks_ctx_block when provided.

        (str | None) pessimist_ctx_block:
            (default: None)
            Optional context block for the pessimist agent; overrides
            risks_ctx_block when provided.

        (str | None) decision_ctx_block:
            (default: None)
            Optional context block for the final arbiter decision.

        (str | None) optimist_supplement_block:
            (default: None)
            Optional supplementary search text focused on low-risk
            information for the optimist agent.

        (str | None) pessimist_supplement_block:
            (default: None)
            Optional supplementary search text focused on high-risk
            information for the pessimist agent.

        (dict | None) extra_gen:
            (default: None)
            Optional dictionary of extra generation parameters to pass to
            the LLM client.

        (int | None) agent_max_tokens:
            (default: None)
            Optional maximum token limit for agent responses; defaults to
            a preset value when not provided.

        (str | None) agent_reasoning_effort:
            (default: None)
            Optional reasoning effort level for agent completions; clamps
            high global settings to a default.

    RETURNS
    -------
        (str) return[0]:
            A tuple containing the final arbiter prompt string and a
            dictionary of agent response traces.

        (dict[str, str]) return[1]:
            A tuple containing the final arbiter prompt string and a
            dictionary of agent response traces.

    RAISES
    ------
        None
    """
    if not use_pre_agents:
        return build_llm_prompt_from_row(row), {}

    def _extra(base_seed: int) -> dict | None:
        extra = dict(extra_gen) if extra_gen else {}
        if seed is not None:
            extra["seed"] = base_seed
        if isinstance(llm_client, ApiLLMClient):
            # Cap the output ceiling for the intermediate agents. The debaters
            # only need to produce a concise, focused analysis — not a 12k
            # token essay. This bounds both the completion size and the
            # reasoning budget for API models that bill thinking tokens.
            extra["max_tokens"] = agent_max_tokens or DEFAULT_AGENT_MAX_TOKENS
            # Clamp the debaters' thinking effort so their hidden reasoning
            # doesn't burn the whole budget (e.g. global reasoning_effort=xhigh).
            # The arbiter still gets the full, expensive reasoning pass.
            if agent_reasoning_effort is not None:
                extra["reasoning_effort"] = agent_reasoning_effort
            elif extra.get("reasoning_effort") in ("high", "xhigh", "max"):
                extra["reasoning_effort"] = DEFAULT_AGENT_REASONING_EFFORT
        return extra or None

    # Resolve agent-specific context blocks (backward compat)
    opt_block = (
        optimist_ctx_block if optimist_ctx_block is not None else risks_ctx_block
    )
    pes_block = (
        pessimist_ctx_block if pessimist_ctx_block is not None else risks_ctx_block
    )
    has_rag = bool(opt_block and str(opt_block).strip())

    # Build optimist prompt: role-specific block + supplement
    opt_parts = [opt_block] if opt_block else []
    if optimist_supplement_block and str(optimist_supplement_block).strip():
        opt_parts.append(
            f"--- Supplementary search (low-risk oriented) ---\n{optimist_supplement_block}"
        )
    opt_combined = "\n\n".join(p for p in opt_parts if p) or None
    agent1_prompt = build_agent_optimist_prompt_from_row(
        row, ctx_block=opt_combined, rag=has_rag
    )
    try:
        agent1_response = llm_client.completion(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": _load("agent_optimist", "system", rag=has_rag),
                },
                {"role": "user", "content": agent1_prompt},
            ],
            temperature=temperature,
            extra=_extra(seed + 101 if seed else 0),
        )
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.warning("Optimist agent failed: %s — using fallback", e)
        agent1_response = ""
    if not agent1_response or not str(agent1_response).strip():
        agent1_response = ""

    # Build pessimist prompt: role-specific block + supplement
    pes_parts = [pes_block] if pes_block else []
    if pessimist_supplement_block and str(pessimist_supplement_block).strip():
        pes_parts.append(
            f"--- Supplementary search (high-risk oriented) ---\n{pessimist_supplement_block}"
        )
    pes_combined = "\n\n".join(p for p in pes_parts if p) or None
    agent2_prompt = build_agent_pessimist_prompt_from_row(
        row, ctx_block=pes_combined, rag=has_rag
    )
    try:
        agent2_response = llm_client.completion(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": _load("agent_pessimist", "system", rag=has_rag),
                },
                {"role": "user", "content": agent2_prompt},
            ],
            temperature=temperature,
            extra=_extra(seed + 202 if seed else 0),
        )
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.warning("Pessimist agent failed: %s — using fallback", e)
        agent2_response = ""
    if not agent2_response or not str(agent2_response).strip():
        agent2_response = ""

    # Build arbiter context: neutral risks + decision + both supplements
    arbiter_ctx = _merge_arbiter_context(
        decision_ctx_block=decision_ctx_block,
        risks_ctx_block=risks_ctx_block,
        optimist_supplement_block=optimist_supplement_block,
        pessimist_supplement_block=pessimist_supplement_block,
    )

    final_prompt = build_final_arbiter_prompt_from_row(
        row,
        agent1_response=agent1_response,
        agent2_response=agent2_response,
        ctx_block=arbiter_ctx,
    )

    traces = {
        "agent1_response": agent1_response,
        "agent2_response": agent2_response,
    }
    return final_prompt, traces
