from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv


CONFIG_ENV = "LLM_CONFIG"
DEFAULT_CONFIG_PATHS = [
    Path("local/config.json"),
    Path("config.json"),
]

# Model/provider settings live in .env (single source of truth).
MODEL_ENV = "LLM_MODEL"
PROVIDER_ENV = "LLM_PROVIDER"
API_BASE_URL_ENV = "LLM_API_BASE_URL"
SERVICE_TIER_ENV = "LLM_SERVICE_TIER"

_REPO_ROOT = Path(__file__).resolve().parents[1]


def load_env() -> None:
    """
    Loads environment variables from the repository root .env file without
    overriding existing variables.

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
    load_dotenv(_REPO_ROOT / ".env", override=False)


@dataclass
class ModelConfig:
    # Raw JSON (captures extra sections like "rag")
    _raw: dict | None = None

    # Model & provider (configured via .env, see .env-template)
    model: str | None = None
    provider: str | None = None
    api_base_url: str | None = None  # base URL for the API provider (.env)

    # --- llama.cpp init params (passed to Llama() constructor) ---
    n_ctx: int = 4096
    n_batch: int = 512
    n_gpu_layers: int | None = None
    flash_attn: bool | None = None
    chat_format: str | None = None
    rope_freq_base: float | None = None
    rope_freq_scale: float | None = None
    n_threads: int | None = None
    n_buf: int | None = None
    main_gpu: int = 0
    tensor_split: list[float] | None = None
    split_mode: str | None = None  # "none" | "row" | "layer"
    mul_mat_q: bool | None = None
    offload_kqv: bool | None = None
    vocab_only: bool | None = None
    use_mmap: bool | None = None
    use_mlock: bool | None = None
    type_k: str | None = None  # "f16" | "q8_0" | ...
    type_v: str | None = None  # "f16" | "q8_0" | ...

    # --- Sampling params (applied to both local and API) ---
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    seed: int | list[int] | None = None
    max_tokens: int | None = None
    n_reasoning_tokens: int | None = None
    tfs_z: float | None = None
    typical_p: float | None = None
    mirostat_mode: int | None = None  # 0=off, 1=v1, 2=v2
    mirostat_tau: float | None = None
    mirostat_eta: float | None = None
    dynatemp_range: float | None = None
    dynatemp_exponent: float | None = None
    xtc_threshold: float | None = None
    xtc_probability: float | None = None
    stop: list[str] | None = None
    logit_bias: dict | None = None

    # Reasoning / thinking
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None  # "none" | "low" | "medium" | "high" | "max"

    # API service tier (OpenAI: "auto" | "flex", OpenRouter: extra_body)
    service_tier: str | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        """
        Constructs a ModelConfig instance from a JSON file, retaining only
        recognized dataclass fields, storing the raw data, and applying
        environment variable overrides.

        PARAMETERS
        ----------
            (Any) cls:
                The ModelConfig class itself, used to instantiate the
                configuration from the loaded JSON data.

            (str | Path) path:
                The filesystem path (as a string or Path) to the JSON
                configuration file.

        RETURNS
        -------
            (ModelConfig) return[0]:
                The populated ModelConfig instance built from the JSON file.

        RAISES
        ------
            FileNotFoundError:
                Raised when the specified path does not point to an existing
                file.
        """
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Config not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        cfg = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        cfg._raw = data
        cfg._apply_env()
        return cfg

    def _apply_env(self) -> None:
        """
        Reads environment variables for model, provider, API base URL, and
        service tier, and updates the corresponding configuration attributes
        when those variables are set.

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
        model = os.getenv(MODEL_ENV)
        if model:
            self.model = model

        provider = os.getenv(PROVIDER_ENV)
        if provider:
            self.provider = provider

        api_base_url = os.getenv(API_BASE_URL_ENV)
        if api_base_url:
            self.api_base_url = api_base_url

        service_tier = os.getenv(SERVICE_TIER_ENV)
        if service_tier is not None:
            service_tier = service_tier.strip()
            self.service_tier = service_tier or None

    @classmethod
    def _candidates(cls) -> list[Path]:
        """
        Yields candidate configuration file paths from the environment and
        common project locations.

        PARAMETERS
        ----------
            (Any) cls:
                The class on which this generator is called; unused but
                required for classmethod binding.

        RETURNS
        -------
            (list[Path]) return[0]:
                A generator of Path objects representing candidate config file
                locations.

        RAISES
        ------
            None
        """
        env = os.getenv(CONFIG_ENV)
        if env:
            yield Path(env)

        here = Path(__file__).resolve().parents[1]  # repo root
        for base in (here, here.parent, Path.cwd()):
            for name in ("config.json", "local/config.json"):
                yield base / name

    @classmethod
    def discover(cls, path: str | Path | None = None) -> ModelConfig | None:
        """
        Discovers and returns a ModelConfig by loading from an explicit path,
        searching candidate file locations, or falling back to environment
        variables.

        PARAMETERS
        ----------
            (Any) cls:
                The class on which this classmethod is called; used to access
                candidate paths and construct the config.

            (str | Path | None) path:
                (default: None)
                An optional explicit path to a JSON config file; if provided,
                it takes precedence over automatic discovery.

        RETURNS
        -------
            (ModelConfig | None) return[0]:
                The discovered ModelConfig instance, either loaded from the
                explicit path, a found candidate file, or constructed from
                environment variables.

        RAISES
        ------
            None
        """
        load_env()
        if path:
            return cls.from_json(path)
        seen: set[Path] = set()
        for p in cls._candidates():
            resolved = p.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if resolved.is_file():
                return cls.from_json(resolved)
        # No config.json found: build from .env only so model/provider stay usable.
        cfg = cls()
        cfg._apply_env()
        return cfg

    def init_kwargs(self) -> dict:
        """
        Builds a dictionary of initialization keyword arguments from the model
        configuration, omitting any attributes that are None.

        PARAMETERS
        ----------
            None

        RETURNS
        -------
            (dict) return[0]:
                A dictionary mapping configuration attribute names to their
                values, excluding those set to None.

        RAISES
        ------
            None
        """
        keys = (
            "n_ctx",
            "n_batch",
            "n_gpu_layers",
            "flash_attn",
            "chat_format",
            "rope_freq_base",
            "rope_freq_scale",
            "n_threads",
            "n_buf",
            "main_gpu",
            "tensor_split",
            "split_mode",
            "mul_mat_q",
            "offload_kqv",
            "vocab_only",
            "use_mmap",
            "use_mlock",
            "type_k",
            "type_v",
        )
        return {k: v for k in keys if (v := getattr(self, k, None)) is not None}

    def sample_kwargs(self) -> dict:
        """
        Collects the sampling-related configuration attributes that are
        currently set on this ModelConfig instance, returning them as a
        dictionary keyed by attribute name.

        PARAMETERS
        ----------
            None

        RETURNS
        -------
            (dict) return[0]:
                A dictionary containing only the sampling parameters whose
                value is not None.

        RAISES
        ------
            None
        """
        keys = (
            "temperature",
            "top_k",
            "top_p",
            "min_p",
            "repeat_penalty",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "max_tokens",
            "n_reasoning_tokens",
            "tfs_z",
            "typical_p",
            "mirostat_mode",
            "mirostat_tau",
            "mirostat_eta",
            "dynatemp_range",
            "dynatemp_exponent",
            "xtc_threshold",
            "xtc_probability",
            "stop",
            "logit_bias",
            "enable_thinking",
            "reasoning_effort",
            "service_tier",
        )
        return {k: v for k in keys if (v := getattr(self, k, None)) is not None}
