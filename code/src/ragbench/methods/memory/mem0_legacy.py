"""Mem0 adapter bound to the legacy action-based Mem0 submodule.

The Python package is still imported as ``mem0`` at runtime.  The dedicated
``third_party/mem0-legacy`` submodule must therefore be installed in the
method environment; this adapter validates that the imported package comes
from that checkout instead of silently running the current V3 package.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .mem0 import Mem0Config, Mem0MemoryMethod


LEGACY_SUBMODULE = "third_party/mem0-legacy"


@dataclass
class Mem0LegacyConfig(Mem0Config):
    """Configuration for the action-based legacy Mem0 implementation."""

    method_name: str = "mem0_legacy"


class Mem0LegacyMemoryMethod(Mem0MemoryMethod):
    """Run the shared adapter against legacy Mem0's ADD/UPDATE/DELETE API."""

    name = "mem0_legacy"

    def __init__(self, config: Mem0LegacyConfig, answer_llm):
        if config.method_name == "mem0":
            config = replace(config, method_name=self.name)
        super().__init__(config, answer_llm)

    def _create_memory_runtime(self, config: Mem0Config):
        import mem0

        package_path = Path(mem0.__file__).resolve()
        expected_path = (Path(__file__).resolve().parents[4] / LEGACY_SUBMODULE).resolve()
        try:
            package_path.relative_to(expected_path)
        except ValueError as exc:
            raise RuntimeError(
                "Mem0LegacyMemoryMethod requires the official legacy checkout at "
                f"{expected_path}. The active mem0 package is {package_path}. "
                "Install third_party/mem0-legacy into this method environment."
            ) from exc

        return super()._create_memory_runtime(config)

    def _search_user_memories(self, query: str, user_id: str, top_k: int):
        # The legacy SDK exposes user_id as a top-level search argument.  The
        # current V3 SDK instead requires filters={"user_id": ...}.
        return self.memory.search(query=query, user_id=user_id, top_k=top_k)
