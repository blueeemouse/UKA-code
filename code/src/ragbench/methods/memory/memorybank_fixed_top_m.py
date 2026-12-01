"""Fixed top-m evidence-budget controls for MemoryBank Score Pruning."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .memorybank_score_pruning import (
    MemoryBankScorePruningConfig,
    MemoryBankScorePruningMemoryMethod,
)
from .memorybank_score_pruning_document_qa import (
    MemoryBankScorePruningDocumentQAConfig,
    MemoryBankScorePruningDocumentQAMethod,
)


@dataclass
class MemoryBankFixedTopMConfig(MemoryBankScorePruningConfig):
    """Conversation-memory config using a fixed evidence count."""

    method_name: str = "memorybank_fixed_top_m"
    selection_method: str = "fixed"
    fixed_evidence_k: int = 8


class MemoryBankFixedTopMMethod(MemoryBankScorePruningMemoryMethod):
    """MemoryBank score-pruning pipeline with a constant top-m budget."""

    name = "memorybank_fixed_top_m"

    def __init__(self, config: MemoryBankFixedTopMConfig, answer_llm):
        config = replace(config, selection_method="fixed")
        super().__init__(config, answer_llm)


@dataclass
class MemoryBankDocQAFixedTopMConfig(MemoryBankScorePruningDocumentQAConfig):
    """Document-QA config using a fixed evidence count."""

    method_name: str = "memorybank_docqa_fixed_top_m"
    selection_method: str = "fixed"
    fixed_evidence_k: int = 4


class MemoryBankDocQAFixedTopMMethod(MemoryBankScorePruningDocumentQAMethod):
    """Document-QA MemoryBank score-pruning pipeline with constant top-m."""

    name = "memorybank_docqa_fixed_top_m"

    def __init__(self, config: MemoryBankDocQAFixedTopMConfig, answer_llm):
        config = replace(config, selection_method="fixed")
        super().__init__(config, answer_llm)
