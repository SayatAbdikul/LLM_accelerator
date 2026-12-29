"""Compiler frontend registry."""
from dataclasses import dataclass
from typing import Callable, Dict, Union

from ..ir import IRGraph
from ..model_config import ModelConfig
from .modern import ModernConfig, ModernModel, load_modern_model


@dataclass
class FrontendResult:
    graph: IRGraph
    config: ModelConfig


FrontendOutput = Union[FrontendResult, ModernModel]
FrontendFactory = Callable[..., FrontendOutput]
_REGISTRY: Dict[str, FrontendFactory] = {}


def register_frontend(name: str, factory: FrontendFactory) -> None:
    if not name:
        raise ValueError("frontend name must be non-empty")
    _REGISTRY[name] = factory


def get_frontend(name: str) -> FrontendFactory:
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise KeyError(f"Unknown frontend '{name}'. Available: {available}") from exc


def load_frontend(name: str, *args, **kwargs) -> FrontendOutput:
    """Load an IR frontend or a validated Llama/Qwen2 model for ModernDecoder."""
    return get_frontend(name)(*args, **kwargs)


def registered_frontends() -> Dict[str, FrontendFactory]:
    return dict(_REGISTRY)


def _modern_frontend(family: str):
    def load(config, state_dict) -> ModernModel:
        c = config if isinstance(config, ModernConfig) else ModernConfig.from_hf(config)
        if c.family != family:
            raise ValueError(f"Expected {family} configuration, got {c.family}")
        return load_modern_model(c, state_dict)
    return load


from .deit_plugin import load_deit_tiny  # noqa: E402
from .nanogpt_adapter import load_nanogpt  # noqa: E402

register_frontend("deit_tiny", load_deit_tiny)
register_frontend("nanogpt", load_nanogpt)
register_frontend("llama", _modern_frontend("llama"))
register_frontend("qwen2", _modern_frontend("qwen2"))
