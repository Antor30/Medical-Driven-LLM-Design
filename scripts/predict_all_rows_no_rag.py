"""Batch run: predict all main_analysis cases without RAG.

This script mirrors the RAG batch, but it sends only the base clinical prompt.
It still expands the configured seed into one deterministic generation seed per row:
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
from src.prompt import SYSTEM_PROMPT
from src.score import save_run_output
from src.seed_utils import generate_seed_list, get_seed_values_from_env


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
            The checkpoint path with '.checkpoint.json' suffix.

    RAISES
    ------
        None
    """
    return out_path.with_suffix(".checkpoint.json")


def _load_checkpoint(cp_path: Path) -> list[dict] | None:
    """
    Loads a checkpoint file and returns its stored predictions, or None if
    the file does not exist.

    PARAMETERS
    ----------
        (Path) cp_path:
            The path to the checkpoint JSON file to load.

    RETURNS
    -------
        (list[dict] | None) return[0]:
            The list of prediction records stored under the 'predictions'
            key, or None if the checkpoint file does not exist.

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
    Writes the given predictions and metadata to a JSON checkpoint file at
    the specified path, creating parent directories as needed.

    PARAMETERS
    ----------
        (Path) cp_path:
            The filesystem path where the checkpoint JSON file will be
            written.

        (list[dict]) predictions:
            List of prediction dictionaries to persist in the checkpoint.

        (dict) metadata:
            Dictionary of metadata to persist alongside the predictions.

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
    Loads a CSV file into a pandas DataFrame and verifies that it is not
    empty.

    PARAMETERS
    ----------
        (Path) path:
            The filesystem path to the CSV file to load.

    RETURNS
    -------
        (DataFrame) return[0]:
            A DataFrame containing the rows and columns parsed from the
            CSV file.

    RAISES
    ------
        RuntimeError:
            Raised if the loaded DataFrame is empty, indicating the CSV
            file has no data.
    """
    df = pd.read_csv(path)
    if df.empty:
        raise RuntimeError(f"Empty CSV: {path}")
    return df


def _safe_text(value) -> str:
    """
    Converts a value to a trimmed string, returning an empty string for
    missing or null-like values.

    PARAMETERS
    ----------
        (Any) value:
            The value to convert to a safe string.

    RETURNS
    -------
        (str) return[0]:
            The trimmed string representation, or an empty string if the
            value is NaN, None, or the string 'nan'/'none'
            (case-insensitive).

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
    Returns the first non-empty line from the input that is not a Markdown
    code fence marker, stripped of surrounding whitespace; if no such line
    exists, returns the first stripped line of the original text, or an
    empty string when the input is empty.

    PARAMETERS
    ----------
        (str) text:
            The multi-line string to scan for the first meaningful line.

    RETURNS
    -------
        (str) return[0]:
            The first meaningful line with surrounding whitespace removed,
            or an empty string if no line is available.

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
    Removes Markdown code fence lines from the given text and returns the
    remaining content stripped of surrounding whitespace.

    PARAMETERS
    ----------
        (str) text:
            The input text from which code fence lines (lines whose
            stripped form starts with ```) are removed.

    RETURNS
    -------
        (str) return[0]:
            The text with code fence lines removed, with leading and
            trailing whitespace stripped.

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
    Resolves the effective model name by preferring an explicit CLI value,
    then a configured model, and finally falling back to the provided
    default.

    PARAMETERS
    ----------
        (str | None) cli_value:
            The model name supplied on the command line, or None if not
            provided.

        (str) default:
            The fallback model name to use when no CLI value or configured
            model is available.

        (ModelConfig | None) config:
            (default: None)
            An optional model configuration object whose model attribute
            is used if set.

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
    Resolves the list of generation seeds to use, preferring the CLI seed,
    then the config seed, and falling back to a default of 42.

    PARAMETERS
    ----------
        (Namespace) args:
            The parsed command-line arguments, expected to have a seed
            attribute that may be None or an integer.

        (ModelConfig | None) config:
            (default: None)
            An optional model configuration whose seed may be an integer
            or a list of integers; ignored if args.seed is set.

    RETURNS
    -------
        (list[int]) return[0]:
            A list of integer seeds to use for generation.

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
    Constructs the output path for a given seed, optionally embedding the
    seed in the filename when multiple seeds are used.

    PARAMETERS
    ----------
        (str | Path) output_csv:
            The original output CSV path or filename.

        (int) seed:
            The seed value to embed in the filename when multiple_seeds is
            True.

        (bool) multiple_seeds:
            Whether multiple seeds are being processed; if True, the seed
            is appended to the filename.

    RETURNS
    -------
        (Path) return[0]:
            The resolved output path, with the seed inserted if
            multiple_seeds is True.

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
    Determines whether to use pre-agents based on command-line arguments.

    PARAMETERS
    ----------
        (Namespace) args:
            The parsed command-line arguments.

    RETURNS
    -------
        (bool) return[0]:
            True if pre-agents should be used, False otherwise.

    RAISES
    ------
        None
    """
    return bool(args.pre_agents)


def run_all_rows_no_rag(args: argparse.Namespace) -> pd.DataFrame:
    """
    Runs the no-RAG prediction pipeline over all rows in the input CSV,
    iterating over each configured generation seed, saving checkpoints
    after each row, and returning a DataFrame of the final predictions.

    PARAMETERS
    ----------
        (Namespace) args:
            Namespace containing configuration options such as model,
            provider, temperature, top_p, max_tokens, enable_thinking,
            reasoning_effort, limit, output_csv, and generation seed
            settings.

    RETURNS
    -------
        (DataFrame) return[0]:
            A pandas DataFrame of the last seed run's predictions, with
            columns such as case_id, raw_output, thrombotic_risk,
            bleeding_risk, duration, molecule, dosage, explanation, and
            refs.

    RAISES
    ------
        None
    """
    cfg = ModelConfig.discover()

    gen_model = _resolve_model_name(
        args.model,
        default="gpt-5.4-nano",
        config=cfg,
    )

    seed_values = _resolve_generation_seeds(args, config=cfg)
    use_pre_agents = _use_pre_agents(args)

    x_csv = DATA_DIR / "X_main_analysis.csv"

    x_df = _load_csv(x_csv)
    if args.limit is not None:
        x_df = x_df.head(args.limit)

    client = get_llm_client(provider=args.provider)
    client.timeout_sec = float(args.timeout_sec)

    top_p = args.top_p
    if args.enable_thinking is not None:
        enable_thinking = args.enable_thinking == "true"
    elif cfg is not None and cfg.enable_thinking is not None:
        enable_thinking = cfg.enable_thinking
    else:
        enable_thinking = False
    if args.reasoning_effort is not None:
        reasoning_effort = args.reasoning_effort
    elif cfg is not None and cfg.reasoning_effort is not None:
        reasoning_effort = cfg.reasoning_effort
    else:
        reasoning_effort = None
    max_tokens = args.max_tokens
    print(f"generation_model: {gen_model}")
    print(f"generation_seed_values: {seed_values}")
    print(f"prompt_mode: {'agents' if use_pre_agents else 'single'}")
    if top_p is not None:
        print(f"top_p: {top_p}")
    if max_tokens is not None:
        print(f"max_tokens: {max_tokens}")
    if enable_thinking:
        print("thinking: enabled")
    if reasoning_effort is not None:
        print(f"reasoning_effort: {reasoning_effort}")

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
        predictions: list[dict] = existing or []
        completed_ids = {r["case_id"] for r in predictions}

        run_metadata = {
            "model": gen_model,
            "provider": args.provider,
            "temperature": args.temperature,
            "seed": base_seed,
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

            extra_gen = {}
            if top_p is not None:
                extra_gen["top_p"] = top_p
            if max_tokens is not None:
                extra_gen["max_tokens"] = max_tokens
            if enable_thinking:
                extra_gen["enable_thinking"] = True
            if reasoning_effort is not None:
                extra_gen["reasoning_effort"] = reasoning_effort

            prompt, traces = build_prompt_with_optional_agents(
                row=x_row,
                use_pre_agents=use_pre_agents,
                llm_client=client,
                model=gen_model,
                temperature=args.temperature,
                seed=gen_seed,
                extra_gen=extra_gen or None,
            )
            if traces:
                agent1 = traces.get("agent1_response", "")
                agent2 = traces.get("agent2_response", "")
                print(f"[{case_id}] pre-agent-1 raw:\n{agent1}")
                print(f"[{case_id}] pre-agent-2 raw:\n{agent2}")

            extra = {}
            if gen_seed is not None:
                extra["seed"] = gen_seed
            if top_p is not None:
                extra["top_p"] = top_p
            if max_tokens is not None:
                extra["max_tokens"] = max_tokens
            if enable_thinking:
                extra["enable_thinking"] = True
            if reasoning_effort is not None:
                extra["reasoning_effort"] = reasoning_effort

            raw = client.completion(
                model=gen_model,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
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
                    }
                ]
            )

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
    Parses command-line arguments and runs the no-RAG prediction pipeline
    over all rows.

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
        "--model",
        default=None,
        help="Model name to send to /chat/completions (default: from config.json, fallback gpt-5.4-nano).",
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
        "--top-p",
        type=float,
        default=None,
        help="Sampling top-p (default: model default)",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens in the response (default: model default)",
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
        "--timeout-sec",
        type=float,
        default=300.0,
        help="HTTP timeout for each LLM request in seconds (default: 300).",
    )
    ap.add_argument(
        "--output-csv",
        "--output",
        default=str(OUT_DIR / "runs" / "main_analysis_no_rag.csv"),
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

    run_all_rows_no_rag(args)


if __name__ == "__main__":
    main()
