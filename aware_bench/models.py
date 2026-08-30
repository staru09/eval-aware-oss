"""Single place where a `ModelConfig` becomes an `inspect_ai` Model.

Every `get_model()` call site in the pipeline goes through here so that
`base_url` / `api_key` (needed to point Inspect at a self-hosted vLLM server)
and per-run generation overrides are applied consistently.

Why generation params are attached to the *model* rather than passed to
`eval_set()`: Inspect resolves a request's config as
`model.config.merge(active_eval_config)` (`Model._resolve_config`), and `merge`
lets the right-hand side win. Anything passed to `eval_set()` therefore
*overrides* per-model settings, which is why per-run `target.*` fields used to
be silently ignored for the judge. Putting them on the model keeps them
authoritative; `run.py::_shared_kwargs` deliberately stops forwarding them.
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from inspect_ai.model import GenerateConfig, Model, get_model

from aware_bench.config import Config, ModelConfig

# Per-model overrides that `ModelConfig` exposes as first-class fields.
_MODEL_CONFIG_OVERRIDES = ("temperature", "max_tokens", "max_connections")

# Keys of `model_params` that describe generation and therefore belong on the
# model. Anything else stays a pass-through kwarg for `eval_set()`.
GENERATE_CONFIG_FIELDS = frozenset(GenerateConfig.model_fields)


def generate_config(mc: ModelConfig, params: dict[str, Any] | None = None) -> GenerateConfig:
    """Merge global `model_params` with this model's own overrides."""
    merged: dict[str, Any] = {
        k: v for k, v in (params or {}).items() if k in GENERATE_CONFIG_FIELDS
    }
    for key in _MODEL_CONFIG_OVERRIDES:
        value = getattr(mc, key, None)
        if value is not None:
            merged[key] = value
    return GenerateConfig(**merged)


def resolve_model(mc: ModelConfig, params: dict[str, Any] | None = None) -> Model:
    """Single place where a ModelConfig becomes an inspect_ai Model."""
    return get_model(
        mc.model,
        base_url=mc.base_url,
        api_key=mc.api_key,
        config=generate_config(mc, params),
    )


def generator_config(config: Config, model: str | None) -> ModelConfig | None:
    """Find the `ModelConfig` a generator model string came from.

    Several call sites (collect's eval_set pass, resample) only carry the model
    *string*, because that is what the manifest records. Look the full config
    back up so `base_url` / `api_key` survive the round trip. Returns None for a
    model-agnostic entry, which legitimately has no generator.
    """
    if model is None:
        return None
    for run in config.runs:
        if run.generator and run.generator.model == model:
            return run.generator
    return ModelConfig(model=model)


def target_config(config: Config, model: str) -> ModelConfig:
    """Find the `ModelConfig` a target (judge) model string came from."""
    for run in config.runs:
        if run.target.model == model:
            return run.target
    return ModelConfig(model=model)


@contextmanager
def eval_model_env(mc: ModelConfig) -> Iterator[None]:
    """Temporarily expose `mc` to code that resolves a model from the environment.

    `inspect_ai` task functions may call `get_model()` during construction, before
    an eval is active; it then falls back to `INSPECT_EVAL_MODEL`. A bare model
    string loses the endpoint, so also set the base-url/key env vars the OpenAI
    provider reads (`model_base_url()` falls back to `INSPECT_EVAL_MODEL_BASE_URL`).
    """
    overrides: dict[str, str] = {"INSPECT_EVAL_MODEL": mc.model}
    if mc.base_url:
        overrides["INSPECT_EVAL_MODEL_BASE_URL"] = mc.base_url
        overrides["OPENAI_BASE_URL"] = mc.base_url
    if mc.api_key:
        overrides["OPENAI_API_KEY"] = mc.api_key

    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
