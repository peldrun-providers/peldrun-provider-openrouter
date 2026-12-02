# src/openrouter_peldrun/__init__.py
"""
OpenRouter provider adapter for PELDRUN.

This package plugs OpenRouter's unified API into PELDRUN's provider
contract (``peldrun.llm.provider.v1``). OpenRouter normalises hundreds
of models from dozens of providers behind a single OpenAI-compatible
surface, including zero-cost ``:free`` variants.

The adapter class is re-exported here for convenience so downstream
code can do::

    from openrouter_peldrun import OpenRouterAdapter

without reaching into the submodule directly. The PELDRUN
``ProviderFactory`` resolves the class via the manifest's
``entry_point`` (``openrouter_peldrun.adapter:OpenRouterAdapter``),
which bypasses this re-export entirely — so removing it would not
break plugin loading.

Version invariant
-----------------
``__version__`` MUST stay in lock-step with the top-level ``version``
field in ``manifest.json``.
"""

from __future__ import annotations

from openrouter_peldrun.adapter import OpenRouterAdapter

__version__ = "1.0.0"

__all__ = ["OpenRouterAdapter", "__version__"]