from pathlib import Path

from ragbench.data.loaders.memoryagentbench_longmemeval_s import (
    load_memoryagentbench_longmemeval_s,
)


DATA_PATH = Path("/raid5/zhiyangli/benchmark/MemoryAgentBench/data/longmemeval_s.jsonl")


def test_mab_longmemeval_s_is_context_level() -> None:
    samples = load_memoryagentbench_longmemeval_s(DATA_PATH)
    assert len(samples) == 5
    assert all(len(sample.qa_items) == 60 for sample in samples)
    assert sum(len(sample.qa_items) for sample in samples) == 300
    assert all(sample.context_docs for sample in samples)
    assert all("[Session time: " in document.text for sample in samples for document in sample.context_docs)
    assert all(
        str(document.metadata["timestamp"]) in document.text
        for sample in samples
        for document in sample.context_docs
    )


def test_mab_longmemeval_s_respects_sample_limit() -> None:
    samples = load_memoryagentbench_longmemeval_s(DATA_PATH, n_samples=1)
    assert len(samples) == 1
    assert len(samples[0].qa_items) == 60
