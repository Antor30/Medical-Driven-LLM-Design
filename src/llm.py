from __future__ import annotations

import os
import platform
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv

from .config import ModelConfig


def _is_loopback(host: str) -> bool:
    """
    Determines whether the given host is a loopback address.

    PARAMETERS
    ----------
        (str) host:
            The hostname or IP address to check.

    RETURNS
    -------
        (bool) return[0]:
            True if the host is a loopback address, False otherwise.

    RAISES
    ------
        None
    """
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    if host.startswith("127."):
        return True
    return host in ("::1", "0.0.0.0")


def _parse_error(resp: requests.Response) -> dict | None:
    """
    Parses an API error response to extract the offending parameter and,
    if applicable, a suggested replacement parameter.

    PARAMETERS
    ----------
        (Response) resp:
            The HTTP response object from the API request to parse for
            error details.

    RETURNS
    -------
        (dict | None) return[0]:
            A dictionary containing the error parameter and optionally a
            replacement parameter, or None if the response has no error
            parameter or cannot be parsed.

    RAISES
    ------
        None
    """
    try:
        err = resp.json().get("error", {})
    except Exception:
        return None

    param = err.get("param")
    if not param:
        return None

    result: dict = {"param": param}
    msg = err.get("message", "")
    if param == "max_tokens" and "max_completion_tokens" in msg:
        result["replacement"] = "max_completion_tokens"
    return result


class LLMClient(ABC):
    """Abstract base class for all LLM backends (API or local)."""

    timeout_sec: float = 60.0

    @abstractmethod
    def completion(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Completes a chat conversation using the specified model and returns
        the assistant's reply text.

        PARAMETERS
        ----------
            (str) model:
                The name or identifier of the language model to use for
                completion.

            (list[dict[str, str]]) messages:
                The conversation history as a list of message dicts, each
                containing role and content keys.

            (float) temperature:
                (default: 0.0)
                Sampling temperature controlling randomness; lower values
                produce more deterministic output. Defaults to 0.0.

            (dict[str, Any] | None) extra:
                (default: None)
                Optional dictionary of additional model-specific parameters to
                pass to the completion call. Defaults to None.

        RETURNS
        -------
            (str) return[0]:
                The generated completion text as a string.

        RAISES
        ------
            None
        """
        pass


class ApiLLMClient(LLMClient):
    """OpenAI-compatible HTTP API client (OpenRouter, OpenAI, etc.)."""

    # OpenAI native API (api.openai.com) — strictest: min_p, top_k, repeat_penalty
    # are NOT supported and cause 400 errors.
    _OPENAI_PARAMS = frozenset(
        {
            "temperature",
            "top_p",
            "seed",
            "max_tokens",
            "max_completion_tokens",
            "stop",
            "frequency_penalty",
            "presence_penalty",
            "logit_bias",
            "reasoning_effort",
            "service_tier",
        }
    )

    # OpenRouter / generic OpenAI-compatible — supports many extra params
    # that OpenAI native rejects (min_p, top_k, repeat_penalty).
    _OPENROUTER_PARAMS = frozenset(
        {
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "seed",
            "max_tokens",
            "stop",
            "frequency_penalty",
            "presence_penalty",
            "repeat_penalty",
            "logit_bias",
            "provider",
            "reasoning_effort",
            "service_tier",
        }
    )

    API_KEY_ENV = "LLM_API_KEY"
    REQUEST_ROUTE = "/chat/completions"

    @classmethod
    def check_env_variables(cls, base_url: str | None = None):
        """
        Verifies that either the provided base URL is a loopback address or
        the required API key environment variable is set, returning early for
        loopback URLs and raising an error if the API key is missing.

        PARAMETERS
        ----------
            (Any) cls:
                The class on which this method is called, used to access the
                API key environment variable name.

            (str | None) base_url:
                (default: None)
                Optional base URL of the API; if its hostname is a loopback
                address, the environment variable check is skipped.

        RETURNS
        -------
            None

        RAISES
        ------
            RuntimeError:
                Raised when no loopback base URL is provided and the required
                API key environment variable is not set.
        """
        if base_url:
            host = (urlsplit(base_url).hostname or "").lower()
            if _is_loopback(host):
                return
        if not os.environ.get(cls.API_KEY_ENV):
            raise RuntimeError(f"Missing {cls.API_KEY_ENV} env var for external API.")

    def __init__(self, config: ModelConfig, api_key: str) -> None:
        """
        Initializes an API LLM client by validating the configured API base
        URL, setting up the HTTP session and authentication, and determining
        provider-specific compatible parameters.

        PARAMETERS
        ----------
            (ModelConfig) config:
                The model configuration containing the API base URL and
                sampling parameters.

            (str) api_key:
                The API key used to authenticate requests; may be an empty
                string.

        RETURNS
        -------
            None

        RAISES
        ------
            RuntimeError:
                If the configured API base URL is missing or blank.
        """
        base_url = (config.api_base_url or "").strip().rstrip("/")
        if not base_url:
            raise RuntimeError(
                "No API base URL. Set LLM_API_BASE_URL in .env (see .env-template)."
            )
        self.base_url = base_url
        self._sample_config = config.sample_kwargs()

        # Auto-detect API provider for parameter filtering
        _url = base_url.lower()
        if "openai.com" in _url:
            self._compatible_params = self._OPENAI_PARAMS
        elif "openrouter.ai" in _url:
            self._compatible_params = self._OPENROUTER_PARAMS
        else:
            # Unknown provider: default to the more permissive set so that
            # params like min_p/top_k are forwarded when the backend accepts them.
            self._compatible_params = self._OPENROUTER_PARAMS
        self.session = requests.Session()
        if api_key:
            self.session.headers.update(
                {
                    "Authorization": f"Bearer {api_key}",
                }
            )
        # Last system_fingerprint from the API response (for reproducibility checks)
        self._last_system_fingerprint: str | None = None
        # Last reasoning/thinking content from the API response
        self._last_reasoning: str | None = None

    @property
    def last_system_fingerprint(self) -> str | None:
        """
        Returns the system fingerprint from the most recent API response, if
        available.

        PARAMETERS
        ----------
            None

        RETURNS
        -------
            (str | None) return[0]:
                The system fingerprint string from the last API response, or
                None if no response has been processed or the fingerprint is
                absent.

        RAISES
        ------
            None
        """
        return self._last_system_fingerprint

    @property
    def last_reasoning(self) -> str | None:
        """
        Returns the reasoning content from the most recent API response, if
        any.

        PARAMETERS
        ----------
            None

        RETURNS
        -------
            (str | None) return[0]:
                The last reasoning string, or None if no reasoning was
                captured.

        RAISES
        ------
            None
        """
        return self._last_reasoning

    @classmethod
    def from_env(cls) -> ApiLLMClient:
        """
        Creates an ApiLLMClient instance from environment configuration by
        discovering the model config and validating required environment
        variables.

        PARAMETERS
        ----------
            (Any) cls:
                The class on which the classmethod is invoked; used to
                construct the client instance.

        RETURNS
        -------
            (ApiLLMClient) return[0]:
                A new ApiLLMClient instance initialized with the discovered
                config and API key from the environment.

        RAISES
        ------
            RuntimeError:
                If no config.json is found for API client configuration.
        """
        config = ModelConfig.discover()
        if config is None:
            raise RuntimeError("No config.json found for API client configuration.")
        cls.check_env_variables(base_url=config.api_base_url)
        return cls(
            config=config,
            api_key=os.environ.get(cls.API_KEY_ENV, ""),
        )

    def completion(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Sends a chat completion request to the configured API endpoint,
        merging provider-specific sample config and extra parameters, handling
        reasoning/thinking options, and retrying with parameter adjustments on
        provider errors before returning the assistant message content.

        PARAMETERS
        ----------
            (str) model:
                The name of the model to use for the completion request.

            (list[dict[str, str]]) messages:
                A non-empty list of chat messages, each containing role and
                content keys, to send as the conversation context.

            (float) temperature:
                (default: 0.0)
                Sampling temperature to use; defaults to 0.0, and falls back
                to the configured sample temperature when 0.0 is explicitly
                passed and a sample temperature exists.

            (dict[str, Any] | None) extra:
                (default: None)
                Optional dictionary of additional provider-specific parameters
                to merge into the request payload.

        RETURNS
        -------
            (str) return[0]:
                The trimmed text content of the first assistant message from
                the completion response.

        RAISES
        ------
            ValueError:
                Raised when the messages list is empty.

            RuntimeError:
                Raised when the API returns an error that cannot be handled,
                when reasoning_effort is unsupported by the model, when
                retries are exhausted, or when the response cannot be parsed
                into a valid assistant message.
        """
        if not messages:
            raise ValueError("`messages` must be a non-empty list")

        url = f"{self.base_url}{self.REQUEST_ROUTE}"

        merged = dict(self._sample_config)
        merged.pop("temperature", None)
        if extra:
            merged.update(extra)

        # Handle thinking/reasoning before API-filtering
        enable_thinking = merged.pop("enable_thinking", None)
        reasoning_effort = merged.pop("reasoning_effort", None)

        # enable_thinking=false → force reasoning off regardless of reasoning_effort
        if enable_thinking is False:
            reasoning_effort = None
        elif enable_thinking and reasoning_effort is None:
            reasoning_effort = "medium"

        # reasoning_effort="none" means no thinking — don't send it
        if reasoning_effort == "none":
            reasoning_effort = None

        # Strip params not supported by the detected provider
        merged = {k: v for k, v in merged.items() if k in self._compatible_params}

        # Build the final payload
        temp = (
            temperature
            if temperature != 0.0 or self._sample_config.get("temperature") is None
            else self._sample_config["temperature"]
        )

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temp,
        }
        if merged:
            payload.update(merged)

        # DeepSeek uses thinking: {"type": "enabled/disabled"} instead of reasoning_effort
        _is_deepseek = model.lower().startswith("deepseek")
        if reasoning_effort:
            if _is_deepseek:
                payload["thinking"] = {"type": "enabled"}
            else:
                payload["reasoning_effort"] = reasoning_effort
        elif _is_deepseek and enable_thinking is not None:
            payload["thinking"] = {"type": "disabled"}

        # Retry loop: on 400 errors, strip/rename the offending parameter and retry
        for _ in range(8):
            resp = self.session.post(url, json=payload, timeout=self.timeout_sec)
            if resp.status_code < 400:
                break

            err = _parse_error(resp)
            if err is None:
                raise RuntimeError(f"LLM error {resp.status_code}: {resp.text}")

            param = err["param"]
            # max_tokens → max_completion_tokens rename
            if (
                param == "max_tokens"
                and err.get("replacement") == "max_completion_tokens"
            ):
                payload["max_completion_tokens"] = payload.pop("max_tokens")
                continue

            # Never silently drop reasoning_effort — the model must support it
            if param == "reasoning_effort":
                raise RuntimeError(
                    f"LLM error {resp.status_code}: {resp.text}\n\n"
                    f"The model '{model}' does not support 'reasoning_effort'. "
                    f"Set enable_thinking=false in config.json or use an o-series model."
                )

            # Remove the offending parameter
            payload.pop(param, None)
        else:
            # All retries exhausted
            raise RuntimeError(f"LLM error {resp.status_code}: {resp.text}")

        data = resp.json()
        # Track system_fingerprint for reproducibility diagnostics
        self._last_system_fingerprint = data.get("system_fingerprint")
        # Extract reasoning/thinking content if present
        self._last_reasoning = None
        try:
            msg = (data.get("choices") or [{}])[0].get("message") or {}
            self._last_reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        except Exception:
            pass
        try:
            choices = data.get("choices") or []
            return (choices[0]["message"]["content"] or "").strip()
        except Exception as e:
            raise RuntimeError(
                f"Failed to parse /chat/completions response: {e}. Raw={data}"
            ) from e


class LocalLLMClient(LLMClient):
    """Local GGUF model via llama-cpp-python with auto backend detection."""

    # Parameters supported by llama-cpp-python's create_chat_completion()
    SUPPORTED_SAMPLE_PARAMS = frozenset(
        {
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "typical_p",
            "stop",
            "seed",
            "max_tokens",
            "presence_penalty",
            "frequency_penalty",
            "repeat_penalty",
            "tfs_z",
            "mirostat_mode",
            "mirostat_tau",
            "mirostat_eta",
            "logit_bias",
            "response_format",
        }
    )

    def __init__(
        self,
        model_path: str | None = None,
        config: ModelConfig | None = None,
    ):
        """
        Initializes a LocalLLMClient with an optional model path and
        configuration, storing the resolved settings for later use.

        PARAMETERS
        ----------
            (str | None) model_path:
                (default: None)
                The path to the local model file; if None, the model path is
                taken from the provided config.

            (ModelConfig | None) config:
                (default: None)
                A ModelConfig instance controlling model settings; if None, a
                default ModelConfig is created.

        RETURNS
        -------
            None

        RAISES
        ------
            None
        """
        self._config = config or ModelConfig()
        self._model_path = model_path or self._config.model
        c = self._config
        self._n_ctx = c.n_ctx
        self._n_batch = c.n_batch
        self._flash_attn = c.flash_attn
        self._chat_format = c.chat_format
        self._n_gpu_layers = c.n_gpu_layers
        self._llm = None
        self.timeout_sec = 0.0

    @classmethod
    def from_env(cls) -> LocalLLMClient:
        """
        Creates a LocalLLMClient instance using environment configuration
        discovered by ModelConfig.discover().

        PARAMETERS
        ----------
            (Any) cls:
                The class on which this classmethod is called; used to
                instantiate a new LocalLLMClient.

        RETURNS
        -------
            (LocalLLMClient) return[0]:
                A new LocalLLMClient instance configured from environment
                variables.

        RAISES
        ------
            None
        """
        config = ModelConfig.discover()
        return cls(
            model_path=None,  # model from .env (LLM_MODEL)
            config=config,
        )

    @staticmethod
    def _detect_n_gpu_layers() -> int:
        """
        Detects the available hardware acceleration backend and returns the
        appropriate n_gpu_layers value for the local LLM client.

        PARAMETERS
        ----------
            None

        RETURNS
        -------
            (int) return[0]:
                An integer: -1 if Apple Metal or Nvidia CUDA is available,
                otherwise 0 for CPU-only execution.

        RAISES
        ------
            None
        """
        system = platform.system()

        if system == "Darwin":
            try:
                result = subprocess.run(
                    ["sysctl", "-n", "hw.optional.arm64"],
                    capture_output=True,
                    text=True,
                )
                if result.stdout.strip() == "1":
                    print("LocalLLM: Apple Metal (MPS)")
                    return -1
            except FileNotFoundError:
                pass

        if system in ("Linux", "Windows"):
            try:
                import ctypes

                lib = "libcuda.so" if system == "Linux" else "nvcuda.dll"
                ctypes.CDLL(lib)
                print("LocalLLM: CUDA (Nvidia GPU)")
                return -1
            except OSError:
                pass

        print("LocalLLM: CPU")
        return 0

    @staticmethod
    def _get_model_dirs() -> list[Path]:
        """
        Returns a list of directories to search for local models, including
        the legacy local/models directory if it exists.

        PARAMETERS
        ----------
            None

        RETURNS
        -------
            (list[Path]) return[0]:
                A list of Path objects representing model directories,
                including the legacy local/models directory if it exists.

        RAISES
        ------
            None
        """
        root = Path(__file__).resolve().parents[1]
        dirs = [root / "models"]
        legacy = root / "local" / "models"
        if legacy.is_dir():
            dirs.append(legacy)
        return dirs

    @staticmethod
    def _resolve_model_path(model_path: str) -> str:
        """
        Resolves a given model path to an existing GGUF file path, or returns
        the original path if no matching file is found.

        PARAMETERS
        ----------
            (str) model_path:
                The model path or name to resolve.

        RETURNS
        -------
            (str) return[0]:
                The resolved file path if a matching GGUF file is found,
                otherwise the original model_path.

        RAISES
        ------
            None
        """
        if os.path.isfile(model_path):
            return model_path

        name = Path(model_path).stem.lower().replace("_", "-").replace(" ", "-")

        for d in LocalLLMClient._get_model_dirs():
            if not d.is_dir():
                continue
            for f in d.iterdir():
                if f.suffix == ".gguf" and name in f.stem.lower().replace(
                    "_", "-"
                ).replace(" ", "-"):
                    return str(f)

        return model_path

    def _load(self, model_path: str) -> None:
        """
        Resolves the given model path, verifies that the GGUF file exists, and
        loads it into a Llama instance, storing the resolved path and printing
        load details.

        PARAMETERS
        ----------
            (str) model_path:
                The path to the model file to load; it is resolved before use.

        RETURNS
        -------
            None

        RAISES
        ------
            FileNotFoundError:
                Raised if the resolved model file does not exist; the error
                message includes the tried path and available models.
        """
        from llama_cpp import Llama

        resolved = self._resolve_model_path(model_path)
        if not os.path.isfile(resolved):
            available: list[str] = []
            for d in self._get_model_dirs():
                if d.is_dir():
                    available.extend(f.name for f in d.iterdir() if f.suffix == ".gguf")
            hint = f"\nAvailable models: {', '.join(available)}" if available else ""
            raise FileNotFoundError(
                f"Model not found: {model_path}\nTried: {resolved}{hint}"
            )

        init_kwargs = self._config.init_kwargs()
        n_gpu_layers = (
            self._n_gpu_layers
            if self._n_gpu_layers is not None
            else self._detect_n_gpu_layers()
        )
        llama_kwargs: dict = {
            "model_path": resolved,
            "verbose": False,
            "n_gpu_layers": n_gpu_layers,
            **init_kwargs,
        }

        self._llm = Llama(**llama_kwargs)
        self._model_path = resolved
        print(f"Local model loaded: {resolved}")
        print(f"  {init_kwargs}  n_gpu_layers={n_gpu_layers}")

    def _get_chat_handler(self):
        """
        Retrieves the appropriate chat handler for the current chat format,
        falling back to the default handler from llama_cpp if none is set.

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
        handler = self._llm.chat_handler or self._llm._chat_handlers.get(
            self._llm.chat_format
        )
        if handler is None:
            from llama_cpp import llama_chat_format

            handler = llama_chat_format.get_chat_completion_handler(
                self._llm.chat_format
            )
        return handler

    def completion(
        self,
        *,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generates a completion using the local LLM client, resolving the model
        path and loading it if necessary, then returns the assistant's message
        content.

        PARAMETERS
        ----------
            (str) model:
                The model path or name to use; if empty, the client's
                configured model path is used.

            (list[dict[str, str]]) messages:
                A list of conversation messages, each with 'role' and
                'content' keys, to send to the chat handler.

            (float) temperature:
                (default: 0.0)
                Sampling temperature; if 0.0 and a config temperature exists,
                the config temperature is used instead.

            (dict[str, Any] | None) extra:
                (default: None)
                Optional dictionary of additional sample parameters to merge
                into the generation settings.

        RETURNS
        -------
            (str) return[0]:
                The generated assistant message content as a string, stripped
                of surrounding whitespace.

        RAISES
        ------
            RuntimeError:
                If no model path is available from the model argument or the
                client's configured model path.
        """
        raw_path = model or self._model_path
        if not raw_path:
            raise RuntimeError(
                "No model path. Set LLM_MODEL in .env "
                "or pass model=<path> to completion()."
            )
        resolved = self._resolve_model_path(raw_path)
        if self._llm is None or resolved != self._model_path:
            self._load(resolved)

        merged = dict(self._config.sample_kwargs())
        merged.pop("temperature", None)
        if extra:
            merged.update(extra)
        temp = (
            temperature
            if temperature != 0.0 or self._config.temperature is None
            else self._config.temperature
        )

        thinking = merged.pop("enable_thinking", None)
        merged.pop("reasoning_effort", None)  # not supported by llama-cpp-python

        handler_kwargs: Dict[str, Any] = {
            "llama": self._llm,
            "messages": messages,
            "temperature": temp,
        }
        if merged:
            for key in self.SUPPORTED_SAMPLE_PARAMS & merged.keys():
                handler_kwargs[key] = merged[key]
        if thinking:
            handler_kwargs["enable_thinking"] = True

        handler = self._get_chat_handler()
        response = handler(**handler_kwargs)
        return response["choices"][0]["message"]["content"].strip()


def get_llm_client(provider: str | None = None) -> LLMClient:
    """
    Creates and returns an LLM client for the requested provider,
    defaulting to the configured provider or 'api' when none is specified.

    PARAMETERS
    ----------
        (str | None) provider:
            (default: None)
            The provider name: 'api' or 'local'. If None, the provider is
            taken from ModelConfig when available, otherwise 'api' is used.

    RETURNS
    -------
        (LLMClient) return[0]:
            An LLMClient instance for the selected provider: ApiLLMClient
            for 'api', and LocalLLMClient for 'local'.

    RAISES
    ------
        ValueError:
            If provider is not one of 'api' or 'local'.
    """
    load_dotenv(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            os.pardir,
            ".env",
        )
    )
    config = ModelConfig.discover()
    if provider is None:
        if config is not None and config.provider:
            provider = config.provider
        else:
            provider = "api"
    if provider == "api":
        return ApiLLMClient.from_env()
    elif provider == "local":
        return LocalLLMClient.from_env()
    else:
        raise ValueError(
            f'Unknown provider: {provider}. Available: "api", "local".'
        )
