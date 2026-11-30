from __future__ import annotations

import random
import re
from collections.abc import Sequence, Sized
from typing import Union

from .config import ModelConfig


def generate_seed_list(seed: int, data_or_size: int | Sized) -> list[int]:
    """
    Generates a list of random 32-bit seed values using the given seed,
    with the list length determined by an integer size or the length of a
    sized object.

    PARAMETERS
    ----------
        (int) seed:
            The integer seed used to initialize the random number
            generator.

        (int | Sized) data_or_size:
            An integer specifying the desired number of seeds, or a sized
            object whose length determines the number of seeds.

    RETURNS
    -------
        (list[int]) return[0]:
            A list of random integers in the range 0 to 2**32 - 1, with
            length equal to the determined size.

    RAISES
    ------
        ValueError:
            Raised if the determined size is negative or greater than
            2**32.
    """
    if isinstance(data_or_size, int):
        size = data_or_size
    else:
        size = len(data_or_size)

    if size < 0:
        raise ValueError("size must be >= 0")
    if size > 2**32:
        raise ValueError("size is too large for 32-bit seed generation")

    rng = random.Random(seed)
    return rng.sample(range(2**32), size)


def get_seed_from_env(
    env_var: str = "SEED",
    default: int = 42,
) -> int:
    """
    Returns the seed value from the discovered ModelConfig if one is set,
    otherwise returns the provided default. The env_var parameter is
    accepted for interface compatibility but is not used in the current
    implementation.

    PARAMETERS
    ----------
        (str) env_var:
            (default: SEED)
            The name of the environment variable that would conventionally
            supply the seed, but it is not read by this function.

        (int) default:
            (default: 42)
            The seed value to return when no ModelConfig seed is
            available.

    RETURNS
    -------
        (int) return[0]:
            The resolved seed integer, either from ModelConfig or the
            default.

    RAISES
    ------
        None
    """
    cfg = ModelConfig.discover()
    if cfg is not None and cfg.seed is not None:
        if isinstance(cfg.seed, list):
            return cfg.seed[0]
        return cfg.seed
    return default


def _coerce_seed_list(default: int | Sequence[int]) -> list[int]:
    """
    Coerces a seed value or sequence of seed values into a list of
    integers, wrapping a single integer in a list and converting each
    element of a sequence to an integer.

    PARAMETERS
    ----------
        (int | Sequence[int]) default:
            The seed value or sequence of seed values to coerce into a
            list of integers.

    RETURNS
    -------
        (list[int]) return[0]:
            A list of integers containing the coerced seed value(s).

    RAISES
    ------
        None
    """
    if isinstance(default, int):
        return [default]
    return [int(seed) for seed in default]


def _parse_seed_list(raw_value: str, env_var: str) -> list[int]:
    """
    Parses a raw string into a list of integer seed values, splitting on
    whitespace, commas, or semicolons and validating that every token is
    an integer.

    PARAMETERS
    ----------
        (str) raw_value:
            The raw string containing seed values to parse, which may be
            separated by whitespace, commas, or semicolons.

        (str) env_var:
            The name of the environment variable from which the raw value
            originated, used in error messages to identify the source.

    RETURNS
    -------
        (list[int]) return[0]:
            A list of integers parsed from the raw value, preserving the
            order of the tokens.

    RAISES
    ------
        ValueError:
            Raised if the raw value contains no tokens or if any token
            cannot be converted to an integer.
    """
    tokens = [token for token in re.split(r"[\s,;]+", raw_value.strip()) if token]
    if not tokens:
        raise ValueError(
            f"Environment variable {env_var} must contain at least one integer seed."
        )

    seed_values: list[int] = []
    for token in tokens:
        try:
            seed_values.append(int(token))
        except ValueError as exc:
            raise ValueError(
                f"Environment variable {env_var} must contain a list of integers."
            ) from exc
    return seed_values


def get_seed_values_from_env(
    env_var: str = "SEED",
    default: int | Sequence[int] = 42,
) -> list[int]:
    """
    Retrieves seed values from the environment model configuration if
    available, otherwise coerces the provided default into a list of
    integer seeds.

    PARAMETERS
    ----------
        (str) env_var:
            (default: SEED)
            The name of the environment variable that would supply seed
            values; currently not used in the function body, but retained
            for interface consistency.

        (int | Sequence[int]) default:
            (default: 42)
            The default seed or sequence of seeds to use when no model
            configuration seed is available.

    RETURNS
    -------
        (list[int]) return[0]:
            A list of integer seed values derived from the model
            configuration or the coerced default.

    RAISES
    ------
        None
    """
    cfg = ModelConfig.discover()
    if cfg is not None and cfg.seed is not None:
        if isinstance(cfg.seed, list):
            return cfg.seed
        return [cfg.seed]
    return _coerce_seed_list(default)


def generate_seed_list_from_env(
    data_or_size: int | Sized,
    env_var: str = "SEED",
    default: int = 42,
) -> list[int]:
    """
    Generates a list of seed values by reading a seed from the specified
    environment variable and expanding it to match the size of the
    provided data or sized object.

    PARAMETERS
    ----------
        (int | Sized) data_or_size:
            The data object whose length determines the number of seeds to
            generate, or an integer specifying the number of seeds
            directly.

        (str) env_var:
            (default: SEED)
            The name of the environment variable from which to read the
            seed value; defaults to 'SEED'.

        (int) default:
            (default: 42)
            The seed value to use when the environment variable is not set
            or cannot be parsed; defaults to 42.

    RETURNS
    -------
        (list[int]) return[0]:
            A list of integer seed values with length equal to the size of
            data_or_size or equal to data_or_size itself when it is an
            integer.

    RAISES
    ------
        None
    """
    seed = get_seed_from_env(env_var=env_var, default=default)
    return generate_seed_list(seed, data_or_size)
