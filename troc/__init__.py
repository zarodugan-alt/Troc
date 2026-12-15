"""TROC-1 core package.

Everything here is dependency-light on purpose: config, module contract and
checkpoints use only the standard library (+ PyYAML for module files) so the
orchestration layer never needs torch. `troc.model` needs torch and is
imported only where a GPU/TPU exists.
"""

from .config import (  # noqa: F401
    ARCH_VERSION,
    ADAPTER_API,
    ModelConfig,
    reserved_layout,
    mod_token,
    lang_token,
    is_reserved_id,
)

__version__ = "0.1.0"
