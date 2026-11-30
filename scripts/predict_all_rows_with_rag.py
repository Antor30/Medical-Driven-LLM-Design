"""Batch run: predict all main_analysis cases with local RAG.

This script reuses the existing prompt, retrieval, and parsing helpers.
It keeps the current smoke-test scripts unchanged and writes one CSV with one
row per case.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

import sys

sys.path.append(os.path.join(os.path.dirname(__file__), os.path.pardir))

from src.config import ModelConfig
from src.llm import get_llm_client
from src.parser import clean_raw_output, parse_llm_output_csv_with_explanation
from src.agent_pipeline import build_prompt_with_optional_agents
from src.seed_utils import generate_seed_list
from src.prompt import build_rag_prompt_from_row, SYSTEM_PROMPT_RAG
from src.rag import (
    build_multi_queries_from_row,
    build_optimist_supplement_query,
    build_pessimist_supplement_query,
    build_or_load_index_for_docset,
    format_context_block,
    format_diagnostic_report,
    get_formatted_rag_input,
    multi_query_retrieve,
    retrieve_context,
)
from src.rag.config import MIN_SUPPLEMENT_SCORE, SUPPLEMENT_TOP_K
from src.score import save_run_output


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "parsed_outputs"
OUT_DIR = REPO_ROOT / "out"


def _checkpoint_path(out_path: Path) -> Path:
    """
    Constructs the checkpoint file path by replacing the suffix of the
    given output path with '.checkpoint.json'.

    PARAMETERS
    ----------
        (Path) out_path:
            The original output path whose suffix will be replaced.

    RETURNS
    -------
        (Path) return[0]:
            The corresponding checkpoint path with a '.checkpoint.json'
            suffix.

    RAISES
    ------
        None
    """
    return out_path.with_suffix(".checkpoint.json")


def _load_checkpoint(cp_path: Path) -> list[dict] | None:
    """
    Loads a checkpoint file from the given path and returns its stored
    predictions, or None if the file does not exist.

    PARAMETERS
    ----------
        (Path) cp_path:
            The filesystem path to the checkpoint JSON file to load.

    RETURNS
    -------
        (list[dict] | None) return[0]:
            The list of prediction records stored under the 'predictions'
            key, an empty list if the key is missing, or None if the
            checkpoint file does not exist.

    RAISES
    ------
        None
    """
    if not cp_path.exists():
        return None
    with open(cp_path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("predictions", [])


def _save_checkpoint(cp_path: Path, predictions: list[dict], metadata: dict) -> None:
    """
    Saves the predictions and metadata to a JSON checkpoint file at the
    given path, creating parent directories if necessary.

    PARAMETERS
    ----------
        (Path) cp_path:
            The path where the checkpoint JSON file will be written.

        (list[dict]) predictions:
            The list of prediction dictionaries to persist in the
            checkpoint.

        (dict) metadata:
            The metadata dictionary to persist alongside the predictions.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    cp_path.parent.mkdir(parents=True, exist_ok=True)
    data = {"metadata": metadata, "predictions": predictions}
    cp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )


def _load_csv(path: Path) -> pd.DataFrame:
    """
    Loads a CSV file into a pandas DataFrame and verifies that the
    resulting DataFrame is not empty.

    PARAMETERS
    ----------
        (Path) path:
            The path to the CSV file to load.

    RETURNS
    -------
        (DataFrame) return[0]:
            A pandas DataFrame containing the data from the CSV file.

    RAISES
    ------
        RuntimeError:
            If the CSV file is empty, indicating no rows were read.
    """
    df = pd.read_csv(path)
    if df.empty:
        raise RuntimeError(f"Empty CSV: {path}")
    return df


def _safe_text(value) -> str:
    """
    Converts an arbitrary value into a clean, non-null text string,
    replacing missing or placeholder values with an empty string.

    PARAMETERS
    ----------
        (Any) value:
            The value to be converted into safe text; may be any type
            including null-like values.

    RETURNS
    -------
        (str) return[0]:
            The trimmed string representation of the value, or an empty
            string if the value is missing or represents NaN/None.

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


def _first_meaningful_line(text: str) -> str:
    """
    Returns the first non-empty line from the input text that is not a
    code fence marker, falling back to the first stripped line if no such
    line exists, or an empty string if the text is blank.

    PARAMETERS
    ----------
        (str) text:
            The multi-line text to scan for the first meaningful line.

    RETURNS
    -------
        (str) return[0]:
            The first stripped line that is non-empty and does not start
            with triple backticks; if none exists, the first stripped line
            of the original text, or an empty string when the text is
            blank.

    RAISES
    ------
        None
    """
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("```"):
            continue
        return stripped
    return text.strip().splitlines()[0].strip() if text.strip() else ""


def _strip_code_fences(text: str) -> str:
    """
    Removes lines that start with triple backticks (```) from the input
    text, joins the remaining lines with newlines, and strips
    leading/trailing whitespace.

    PARAMETERS
    ----------
        (str) text:
            The input string from which code fence markers should be
            removed.

    RETURNS
    -------
        (str) return[0]:
            The cleaned string with code fence lines removed and
            surrounding whitespace stripped.

    RAISES
    ------
        None
    """
    return "\n".join(
        line for line in text.splitlines() if not line.strip().startswith("```")
    ).strip()


def _resolve_model_name(
    cli_value: str | None,
    default: str,
    config: ModelConfig | None = None,
) -> str:
    """
    Resolves the model name to use by prioritizing the CLI value, then the
    config model, then the default.

    PARAMETERS
    ----------
        (str | None) cli_value:
            The model name provided on the command line, if any.

        (str) default:
            The fallback model name used when no CLI value or config model
            is available.

        (ModelConfig | None) config:
            (default: None)
            Optional model configuration whose model field is used as the
            second priority.

    RETURNS
    -------
        (str) return[0]:
            The resolved model name as a string.

    RAISES
    ------
        None
    """
    if cli_value:
        return cli_value
    if config is not None and config.model:
        return config.model
    return default


def _resolve_generation_seeds(
    args: argparse.Namespace,
    config: ModelConfig | None = None,
) -> list[int]:
    """
    Resolves the list of random seeds for generation, preferring the
    explicit CLI seed, then the configuration seed, and defaulting to 42
    when neither is provided.

    PARAMETERS
    ----------
        (Namespace) args:
            The parsed command-line arguments; its 'seed' attribute is
            used if set.

        (ModelConfig | None) config:
            (default: None)
            An optional model configuration whose 'seed' attribute is used
            when the CLI seed is absent; it may be a single integer or a
            list of integers.

    RETURNS
    -------
        (list[int]) return[0]:
            The list of integer seeds to use for generation.

    RAISES
    ------
        None
    """
    if args.seed is not None:
        return [args.seed]
    if config is not None and config.seed is not None:
        if isinstance(config.seed, list):
            return config.seed
        return [config.seed]
    return [42]


def _output_path_for_seed(
    output_csv: str | Path, seed: int, multiple_seeds: bool
) -> Path:
    """
    Computes the output file path for a given seed, optionally embedding
    the seed into the filename when multiple seeds are being processed.

    PARAMETERS
    ----------
        (str | Path) output_csv:
            The original output CSV path or path-like object to base the
            result on.

        (int) seed:
            The seed value to embed into the filename when multiple seeds
            are enabled.

        (bool) multiple_seeds:
            Whether multiple seeds are being processed; if false, the
            original path is returned unchanged.

    RETURNS
    -------
        (Path) return[0]:
            The resolved output path, either the original path or a
            modified path containing the seed.

    RAISES
    ------
        None
    """
    out_path = Path(output_csv)
    if not multiple_seeds:
        return out_path

    return out_path.with_name(f"{out_path.stem}_{seed}{out_path.suffix}")


def _use_pre_agents(args: argparse.Namespace) -> bool:
    """
    Determines whether to use pre-agents based on the provided
    arguments, returning True if the pre_agents flag is set.

    PARAMETERS
    ----------
        (Namespace) args:
            The parsed command-line arguments containing the
            pre_agents flag.

    RETURNS
    -------
        (bool) return[0]:
            True if pre-agents should be used, False otherwise.

    RAISES
    ------
        None
    """
    return bool(args.pre_agents)


def _resolve_agent_budget(
    args: argparse.Namespace,
    cfg,
) -> tuple[int | None, str | None]:
    """
    Resolves the agent token budget and reasoning effort from the raw
    configuration, then overrides them with any explicit command-line
    arguments, returning the effective values.

    PARAMETERS
    ----------
        (Namespace) args:
            The parsed command-line arguments containing optional
            agent_max_tokens and agent_reasoning_effort attributes used to
            override configuration values.

        (Any) cfg:
            The configuration object whose _raw dictionary may contain
            agent_max_tokens and agent_reasoning_effort values; may be
            None.

    RETURNS
    -------
        (int | None) return[0]:
            A tuple containing the resolved maximum token count or None,
            and the resolved reasoning effort string or None.

        (str | None) return[1]:
            A tuple containing the resolved maximum token count or None,
            and the resolved reasoning effort string or None.

    RAISES
    ------
        None
    """
    max_tokens: int | None = None
    reasoning: str | None = None
    raw = getattr(cfg, "_raw", {}) if cfg is not None else {}
    if isinstance(raw, dict) and raw:
        max_tokens = raw.get("agent_max_tokens")
        reasoning = raw.get("agent_reasoning_effort")
    if args.agent_max_tokens is not None:
        max_tokens = args.agent_max_tokens
    if args.agent_reasoning_effort is not None:
        reasoning = args.agent_reasoning_effort
    return max_tokens, reasoning


def _resolve_rag_config(args: argparse.Namespace, cfg) -> dict:
    """
    Resolves the RAG configuration by combining the raw 'rag' section from
    the supplied config object with any explicitly provided command-line
    argument overrides.

    PARAMETERS
    ----------
        (Namespace) args:
            The parsed command-line arguments containing optional RAG
            settings such as top_k, hybrid_search, reranker, multi_query,
            and supplement.

        (Any) cfg:
            A configuration object that may expose a raw dictionary via
            its _raw attribute; used to retrieve default RAG settings.

    RETURNS
    -------
        (dict) return[0]:
            A dictionary containing the resolved RAG configuration
            settings.

    RAISES
    ------
        None
    """
    rag_cfg: dict = {}
    if cfg is not None and hasattr(cfg, "_raw"):
        raw = getattr(cfg, "_raw", {})
        if isinstance(raw, dict):
            rag_cfg = raw.get("rag", {}) or {}
    if args.top_k is not None:
        rag_cfg["top_k"] = args.top_k
    if args.hybrid_search is not None:
        rag_cfg["hybrid_search"] = args.hybrid_search
    if args.reranker is not None:
        rag_cfg["reranker"] = args.reranker
    if args.multi_query is not None:
        rag_cfg["multi_query"] = args.multi_query
    if args.supplement is not None:
        rag_cfg["supplement"] = args.supplement
    return rag_cfg


def run_all_rows_with_rag(args: argparse.Namespace) -> pd.DataFrame:
    """
    Processes every row in the main analysis CSV through the RAG pipeline,
    optionally using pre-agent debate and multi-query retrieval, and
    returns a DataFrame of the final predictions for the last seed run.

    PARAMETERS
    ----------
        (Namespace) args:
            Namespace containing configuration options such as llm_model,
            doc_set, limit, provider, temperature, timeout_sec,
            output_csv, diagnostic, enable_thinking, reasoning_effort, and
            RAG-related settings.

    RETURNS
    -------
        (DataFrame) return[0]:
            DataFrame with prediction columns including case_id,
            thrombotic_risk, bleeding_risk, duration, molecule, dosage,
            explanation, and refs for the last processed seed.

    RAISES
    ------
        None
    """
    cfg = ModelConfig.discover()

    llm_model = args.llm_model or (cfg.model if cfg else None) or "gpt-5.4-nano"
    rag_opts = _resolve_rag_config(args, cfg)

    seed_values = _resolve_generation_seeds(args, config=cfg)
    use_pre_agents = _use_pre_agents(args)
    agent_max_tokens, agent_reasoning_effort = _resolve_agent_budget(args, cfg)

    x_csv = DATA_DIR / "X_main_analysis.csv"

    x_df = _load_csv(x_csv)
    if args.limit is not None:
        x_df = x_df.head(args.limit)

    index = build_or_load_index_for_docset(
        args.doc_set,
        force_rebuild=args.force_rebuild,
        db_dir=None,
        embedding_model_name=rag_opts.get("embedding_model"),
    )

    client = get_llm_client(provider=args.provider)
    client.timeout_sec = float(args.timeout_sec)

    top_k = rag_opts.get("top_k", 12)
    use_hybrid = rag_opts.get("hybrid_search", True)
    use_reranker = rag_opts.get("reranker", True)
    reranker_model = rag_opts.get(
        "reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    rrf_k = rag_opts.get("rrf_k", 60)
    retrieval_k_factor = rag_opts.get("retrieval_k_factor", 3)
    use_multi_query = rag_opts.get("multi_query", True)
    rerank_min_score = rag_opts.get("rerank_min_score", 0.0)
    use_supplement = rag_opts.get("supplement", False) and use_pre_agents
    min_supplement_score = rag_opts.get("min_supplement_score", MIN_SUPPLEMENT_SCORE)
    supplement_top_k = rag_opts.get("supplement_top_k", SUPPLEMENT_TOP_K)

    print(f"llm_model: {llm_model}")
    print(f"seed_values: {seed_values}")
    print(f"prompt_mode: {'agents' if use_pre_agents else 'single'}")
    print(f"supplement: {use_supplement}")
    print(f"top_k: {top_k}")
    print(f"hybrid_search: {use_hybrid}")
    print(f"reranker: {use_reranker}")
    print(f"multi_query: {use_multi_query}")
    print(f"diagnostic: {args.diagnostic}")
    if args.enable_thinking is not None:
        enable_thinking = args.enable_thinking == "true"
    elif cfg is not None and cfg.enable_thinking is not None:
        enable_thinking = cfg.enable_thinking
    else:
        enable_thinking = False
    if enable_thinking:
        print("thinking: enabled")
    if args.reasoning_effort is not None:
        reasoning_effort = args.reasoning_effort
    elif cfg is not None and cfg.reasoning_effort is not None:
        reasoning_effort = cfg.reasoning_effort
    else:
        reasoning_effort = None
    if reasoning_effort is not None:
        print(f"reasoning_effort: {reasoning_effort}")

    predictions: list[dict] = []
    export_cols = [
        "case_id",
        "thrombotic_risk",
        "bleeding_risk",
        "duration",
        "molecule",
        "dosage",
        "explanation",
        "refs",
    ]

    last_out_df = pd.DataFrame()
    multiple_seeds = len(seed_values) > 1
    for seed_index, base_seed in enumerate(seed_values, start=1):
        gen_seeds = generate_seed_list(base_seed, x_df)
        out_path = _output_path_for_seed(args.output_csv, base_seed, multiple_seeds)

        print(
            f"\n=== Run {seed_index}/{len(seed_values)} base_seed={base_seed} output={out_path} ==="
        )
        print(f"generation_seed_count: {len(gen_seeds)}")

        cp_path = _checkpoint_path(out_path)
        existing = _load_checkpoint(cp_path)
        predictions = existing or []
        completed_ids = {r["case_id"] for r in predictions}

        run_metadata = {
            "model": llm_model,
            "provider": args.provider,
            "temperature": args.temperature,
            "seed": base_seed,
            "doc_set": args.doc_set,
            "top_k": args.top_k,
            "prompt_mode": "agents" if use_pre_agents else "single",
            "limit": args.limit,
        }

        for idx, x_row in x_df.iterrows():
            case_id = int(x_row["case_id"])
            if case_id in completed_ids:
                print(
                    f"[{idx + 1}/{len(x_df)}] case_id={case_id} already done, skipping"
                )
                continue
            gen_seed = gen_seeds[idx]
            print(
                f"[{idx + 1}/{len(x_df)}] case_id={case_id} generation_seed={gen_seed}"
            )

            # Shared state across retrieval strategies (for traceability)
            retrieved_docs = []

            if use_multi_query:
                rag_queries = build_multi_queries_from_row(x_row)
                if use_pre_agents:
                    # Neutral risk retrieval (shared factual basis for both debaters + arbiter)
                    risks_queries = {
                        k: rag_queries[k] for k in ("thrombotic", "bleeding")
                    }
                    risks_ctx = multi_query_retrieve(
                        index,
                        risks_queries,
                        top_k=top_k,
                        use_hybrid=use_hybrid,
                        use_reranker=use_reranker,
                        reranker_model=reranker_model,
                        rerank_min_score=rerank_min_score,
                        rrf_k=rrf_k,
                        retrieval_k_factor=retrieval_k_factor,
                    )
                    for c in risks_ctx:
                        c["_query_dim"] = "risks_neutral"
                    if args.diagnostic:
                        print(
                            format_diagnostic_report(
                                case_id, risks_queries, risks_ctx, multi_query=True
                            )
                        )

                    # Decision retrieval (for arbiter)
                    decision_queries = {
                        k: rag_queries[k] for k in ("duration", "drug_dose")
                    }
                    decision_ctx = multi_query_retrieve(
                        index,
                        decision_queries,
                        top_k=top_k,
                        use_hybrid=use_hybrid,
                        use_reranker=use_reranker,
                        reranker_model=reranker_model,
                        rerank_min_score=rerank_min_score,
                        rrf_k=rrf_k,
                        retrieval_k_factor=retrieval_k_factor,
                    )
                    for c in decision_ctx:
                        c["_query_dim"] = "decision_neutral"
                    if args.diagnostic:
                        print(
                            format_diagnostic_report(
                                case_id,
                                decision_queries,
                                decision_ctx,
                                multi_query=True,
                            )
                        )

                    # Role-specific supplement retrievals
                    optimist_supplement_ctx: list[dict] = []
                    pessimist_supplement_ctx: list[dict] = []
                    if use_supplement:
                        opt_query = build_optimist_supplement_query(x_row)
                        pes_query = build_pessimist_supplement_query(x_row)
                        # Disable reranker for supplements (small top_k, fast path)
                        opt_supp = retrieve_context(
                            index,
                            opt_query,
                            top_k=supplement_top_k,
                            use_hybrid=use_hybrid,
                            use_reranker=False,
                            rrf_k=rrf_k,
                            retrieval_k_factor=retrieval_k_factor,
                        )
                        pes_supp = retrieve_context(
                            index,
                            pes_query,
                            top_k=supplement_top_k,
                            use_hybrid=use_hybrid,
                            use_reranker=False,
                            rrf_k=rrf_k,
                            retrieval_k_factor=retrieval_k_factor,
                        )
                        # Filter by minimum similarity score
                        optimist_supplement_ctx = [
                            c
                            for c in opt_supp
                            if c.get("score", 0.0) >= min_supplement_score
                        ]
                        pessimist_supplement_ctx = [
                            c
                            for c in pes_supp
                            if c.get("score", 0.0) >= min_supplement_score
                        ]
                        for c in optimist_supplement_ctx:
                            c["_query_dim"] = "supplement_optimist"
                        for c in pessimist_supplement_ctx:
                            c["_query_dim"] = "supplement_pessimist"
                        if args.diagnostic:
                            print(
                                format_diagnostic_report(
                                    case_id,
                                    opt_query,
                                    optimist_supplement_ctx,
                                    multi_query=False,
                                )
                            )
                            print(
                                format_diagnostic_report(
                                    case_id,
                                    pes_query,
                                    pessimist_supplement_ctx,
                                    multi_query=False,
                                )
                            )
                            print(
                                f"  supplement: opt={len(optimist_supplement_ctx)} pes={len(pessimist_supplement_ctx)} (threshold={min_supplement_score})"
                            )

                    # Collect all retrieved docs for traceability
                    all_ctx = (
                        risks_ctx
                        + decision_ctx
                        + optimist_supplement_ctx
                        + pessimist_supplement_ctx
                    )
                    for i, c in enumerate(all_ctx):
                        retrieved_docs.append(
                            {
                                "doc_num": i + 1,
                                "source": c.get("source", "?"),
                                "page": c.get("page"),
                                "section_path": c.get("section_path"),
                                "query_dim": c.get("_query_dim", "unknown"),
                                "score": round(c.get("score", 0.0), 4),
                            }
                        )

                    # Format context blocks for agents
                    risks_ctx_block = format_context_block(
                        risks_ctx,
                        max_chars_per_chunk=args.max_chars,
                    )
                    decision_ctx_block = format_context_block(
                        decision_ctx,
                        max_chars_per_chunk=args.max_chars,
                    )
                    optimist_supp_block = (
                        format_context_block(
                            optimist_supplement_ctx,
                            max_chars_per_chunk=min(args.max_chars, 800),
                        )
                        if optimist_supplement_ctx
                        else None
                    )
                    pessimist_supp_block = (
                        format_context_block(
                            pessimist_supplement_ctx,
                            max_chars_per_chunk=min(args.max_chars, 800),
                        )
                        if pessimist_supplement_ctx
                        else None
                    )

                    ctx_block = (
                        None  # not used in agent mode (uses agent-specific blocks)
                    )
                else:
                    ctx = multi_query_retrieve(
                        index,
                        rag_queries,
                        top_k=top_k,
                        use_hybrid=use_hybrid,
                        use_reranker=use_reranker,
                        reranker_model=reranker_model,
                        rerank_min_score=rerank_min_score,
                        rrf_k=rrf_k,
                        retrieval_k_factor=retrieval_k_factor,
                    )
                    if args.diagnostic:
                        print(
                            format_diagnostic_report(
                                case_id, rag_queries, ctx, multi_query=True
                            )
                        )
                    ctx_block = format_context_block(
                        ctx,
                        max_chars_per_chunk=args.max_chars,
                    )
                    for i, c in enumerate(ctx):
                        retrieved_docs.append(
                            {
                                "doc_num": i + 1,
                                "source": c.get("source", "?"),
                                "page": c.get("page"),
                                "section_path": c.get("section_path"),
                                "query_dim": c.get("_query_dim", "single"),
                                "score": round(c.get("score", 0.0), 4),
                            }
                        )
            else:
                rag_query = get_formatted_rag_input(
                    x_row,
                    llm_client=client if args.rewrite_query else None,
                    llm_model=llm_model if args.rewrite_query else None,
                    cache_dir=args.query_cache_dir,
                    use_cache=not args.no_query_cache,
                    refresh_cache=args.refresh_query_cache,
                    cache_namespace=f"doc_set={args.doc_set}",
                )
                ctx = retrieve_context(
                    index,
                    rag_query,
                    top_k=top_k,
                    use_hybrid=use_hybrid,
                    use_reranker=use_reranker,
                    reranker_model=reranker_model,
                    rerank_min_score=rerank_min_score,
                    rrf_k=rrf_k,
                    retrieval_k_factor=retrieval_k_factor,
                )
                if args.diagnostic:
                    print(
                        format_diagnostic_report(
                            case_id, rag_query, ctx, multi_query=False
                        )
                    )
                ctx_block = format_context_block(
                    ctx,
                    max_chars_per_chunk=args.max_chars,
                )
                for i, c in enumerate(ctx):
                    retrieved_docs.append(
                        {
                            "doc_num": i + 1,
                            "source": c.get("source", "?"),
                            "page": c.get("page"),
                            "section_path": c.get("section_path"),
                            "query_dim": c.get("_query_dim", "single"),
                            "score": round(c.get("score", 0.0), 4),
                        }
                    )
            if use_pre_agents:
                extra_gen = {}
                if enable_thinking:
                    extra_gen["enable_thinking"] = True
                if reasoning_effort is not None:
                    extra_gen["reasoning_effort"] = reasoning_effort

                if use_multi_query:
                    # Pass each debater its role-specific context + supplement
                    prompt, traces = build_prompt_with_optional_agents(
                        row=x_row,
                        use_pre_agents=use_pre_agents,
                        llm_client=client,
                        model=llm_model,
                        temperature=args.temperature,
                        seed=gen_seed,
                        risks_ctx_block=risks_ctx_block,
                        decision_ctx_block=decision_ctx_block,
                        optimist_supplement_block=optimist_supp_block,
                        pessimist_supplement_block=pessimist_supp_block,
                        extra_gen=extra_gen or None,
                        agent_max_tokens=agent_max_tokens,
                        agent_reasoning_effort=agent_reasoning_effort,
                    )
                else:
                    # Non-multi-query path: use ctx_block as the single source
                    prompt, traces = build_prompt_with_optional_agents(
                        row=x_row,
                        use_pre_agents=use_pre_agents,
                        llm_client=client,
                        model=llm_model,
                        temperature=args.temperature,
                        seed=gen_seed,
                        risks_ctx_block=ctx_block,
                        decision_ctx_block=None,  # avoid duplication — arbiter gets merged ctx
                        extra_gen=extra_gen or None,
                        agent_max_tokens=agent_max_tokens,
                        agent_reasoning_effort=agent_reasoning_effort,
                    )
                agent1 = traces.get("agent1_response", "")
                agent2 = traces.get("agent2_response", "")
                print(f"[{case_id}] pre-agent-1 raw:\n{agent1}")
                print(f"[{case_id}] pre-agent-2 raw:\n{agent2}")
            else:
                prompt = build_rag_prompt_from_row(x_row, ctx_block)

            extra = {}
            if gen_seed is not None:
                extra["seed"] = gen_seed
            if enable_thinking:
                extra["enable_thinking"] = True
            if reasoning_effort is not None:
                extra["reasoning_effort"] = reasoning_effort

            raw = client.completion(
                model=llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT_RAG,
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=args.temperature,
                extra=extra or None,
            )

            full_raw = _strip_code_fences(_safe_text(raw))
            final_raw_output = clean_raw_output(full_raw)

            # Save full output (reasoning + response) to out/
            sortie_dir = OUT_DIR / "temp_raw"
            sortie_dir.mkdir(parents=True, exist_ok=True)
            reasoning = getattr(client, "last_reasoning", None)
            if reasoning:
                full_output = (
                    f"=== REASONING ===\n{reasoning}\n\n=== RESPONSE ===\n{full_raw}"
                )
            else:
                full_output = full_raw
            (sortie_dir / f"case_{case_id:03d}.txt").write_text(
                full_output, encoding="utf-8"
            )

            print(f"[{case_id}] final raw output:")
            print(final_raw_output)

            parsed = parse_llm_output_csv_with_explanation(final_raw_output)

            y_pred = pd.DataFrame(
                [
                    {
                        "case_id": case_id,
                        "thrombotic_risk": parsed.get("thrombotic_risk"),
                        "bleeding_risk": parsed.get("bleeding_risk"),
                        "duration": parsed.get("duration"),
                        "molecule": parsed.get("molecule"),
                        "dosage": parsed.get("dosage"),
                        "cohort_name": f"rag:{args.doc_set}",
                    }
                ]
            )

            # Build retrieved_docs mapping already done inline in retrieval block above

            result_row = {
                "case_id": case_id,
                "raw_output": final_raw_output,
                "thrombotic_risk": parsed.get("thrombotic_risk"),
                "bleeding_risk": parsed.get("bleeding_risk"),
                "duration": parsed.get("duration"),
                "molecule": parsed.get("molecule"),
                "dosage": parsed.get("dosage"),
                "explanation": parsed.get("explanation"),
                "refs": parsed.get("refs"),
                "retrieved_docs": retrieved_docs,
            }

            predictions.append(result_row)

            print(f"[{idx + 1}/{len(x_df)}] case_id={case_id} done")
            _save_checkpoint(cp_path, predictions, run_metadata)

        save_run_output(out_path, predictions, export_cols, run_metadata=run_metadata)
        if cp_path.exists():
            cp_path.unlink()
        last_out_df = pd.DataFrame(predictions)

    return last_out_df


def main() -> None:
    """
    Entry point for the RAG prediction script. Parses command-line
    arguments and delegates to run_all_rows_with_rag to process all rows.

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
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--provider",
        default=None,
        help='Provider: "api" or "local" (default: from config.json, fallback "api")',
    )
    ap.add_argument(
        "--llm-model",
        default=None,
        help=(
            "LLM model name for both generation and query rewrite. "
            "Resolution order: --llm-model, config.json model, fallback gpt-5.4-nano."
        ),
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Generation seed for the final answer. "
            "Resolution order: --seed, config.json seed, default 42."
        ),
    )
    ap.add_argument(
        "--doc-set",
        default="sample",
        help="Doc set folder name under data/docs/<doc-set>/ (default: sample)",
    )
    ap.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Retriever top_k: number of distinct documents (default: from config.json rag.top_k, or 12)",
    )
    ap.add_argument(
        "--max-chars",
        type=int,
        default=1200,
        help="Max chars per retrieved excerpt in prompt (default: 1200)",
    )
    ap.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force rebuilding the Chroma collection for this doc set",
    )
    ap.add_argument(
        "--rewrite-query",
        action="store_true",
        help="Rewrite the deterministic retrieval query using the LLM before retrieval.",
    )
    ap.add_argument(
        "--hybrid-search",
        action="store_true",
        default=None,
        help="Enable hybrid search (BM25 + dense, default: from config.json rag.hybrid_search)",
    )
    ap.add_argument(
        "--no-hybrid-search",
        action="store_false",
        dest="hybrid_search",
        default=None,
        help="Disable hybrid search",
    )
    ap.add_argument(
        "--reranker",
        action="store_true",
        default=None,
        help="Enable cross-encoder reranker (default: from config.json rag.reranker)",
    )
    ap.add_argument(
        "--no-reranker",
        action="store_false",
        dest="reranker",
        default=None,
        help="Disable reranker",
    )
    ap.add_argument(
        "--multi-query",
        action="store_true",
        default=None,
        help="Enable multi-query retrieval (one query per clinical dimension, default: from config.json)",
    )
    ap.add_argument(
        "--no-multi-query",
        action="store_false",
        dest="multi_query",
        default=None,
        help="Disable multi-query (use single deterministic query instead)",
    )
    ap.add_argument(
        "--supplement",
        action="store_true",
        default=None,
        help="[Agent mode] Enable role-specific supplementary retrieval (optimist biased low-risk, pessimist biased high-risk). Requires --pre-agents.",
    )
    ap.add_argument(
        "--no-supplement",
        action="store_false",
        dest="supplement",
        default=None,
        help="[Agent mode] Disable supplementary retrieval. Debaters share the same neutral context.",
    )
    ap.add_argument(
        "--diagnostic",
        action="store_true",
        default=False,
        help="Print detailed retrieval diagnostic for each case (chunks, scores, sources)",
    )
    ap.add_argument(
        "--query-cache-dir",
        default=None,
        help="Directory for rewritten-query cache (default: data/rag_query_cache/)",
    )
    ap.add_argument(
        "--no-query-cache",
        action="store_true",
        help="Disable rewritten-query cache (only used with --rewrite-query).",
    )
    ap.add_argument(
        "--refresh-query-cache",
        action="store_true",
        help="Force refreshing the rewritten-query cache entry (only used with --rewrite-query).",
    )
    ap.add_argument(
        "--enable-thinking",
        type=str,
        default=None,
        choices=("true", "false"),
        help="Enable reasoning tokens for local models (default: from config.json).",
    )
    ap.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        choices=("none", "low", "medium", "high", "max"),
        help="Reasoning effort for API models that support it (OpenAI o-series, DeepSeek). 'none' disables thinking.",
    )
    ap.add_argument(
        "--agent-max-tokens",
        type=int,
        default=None,
        help="Max output tokens for the two intermediate debater agents (default: from config.json agent_max_tokens, or 3000).",
    )
    ap.add_argument(
        "--agent-reasoning-effort",
        type=str,
        default=None,
        choices=("none", "low", "medium", "high", "max"),
        help="Reasoning effort for the two intermediate debater agents only (default: from config.json agent_reasoning_effort, or medium).",
    )
    ap.add_argument(
        "--timeout-sec",
        type=float,
        default=300.0,
        help="HTTP timeout for each LLM request in seconds (default: 300).",
    )
    ap.add_argument(
        "--output-csv",
        "--output",
        default=str(OUT_DIR / "runs" / "main_analysis_rag.csv"),
        help="Where to write the predictions CSV.",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of rows to process.",
    )
    ap.add_argument(
        "--pre-agents",
        action="store_true",
        help="Run the two upstream debater prompts before the final arbiter prompt.",
    )
    args = ap.parse_args()

    run_all_rows_with_rag(args)


if __name__ == "__main__":
    main()
