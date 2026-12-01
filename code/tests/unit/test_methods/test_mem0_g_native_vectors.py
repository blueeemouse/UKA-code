from __future__ import annotations

import json
import pickle
from types import SimpleNamespace

import pytest

faiss = pytest.importorskip("faiss")
np = pytest.importorskip("numpy")

from ragbench.methods.memory.mem0_g import Mem0GConfig, Mem0GMemoryMethod


def test_native_vector_load_is_read_only_and_checks_sample(tmp_path):
    state = tmp_path / "state"
    (state / "faiss").mkdir(parents=True)
    index = faiss.IndexFlatL2(2)
    index.add(np.array([[1.0, 2.0]], dtype="float32"))
    index_path = state / "faiss" / "memory.faiss"
    store_path = state / "faiss" / "memory.pkl"
    faiss.write_index(index, str(index_path))
    store_path.write_bytes(pickle.dumps(({"id": {"sample_id": "s1", "source_id": "doc"}}, {0: "id"})))
    original = (index_path.read_bytes(), store_path.read_bytes())
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"s1": str(state), "wrong": str(state)}))
    config = Mem0GConfig(
        memory_dir=str(tmp_path / "runtime"), enable_graph=True, graph_state_mode="load",
        loaded_graph_state={}, vector_state_mode="load_native", vector_state_dir=str(mapping),
        vector_state_collection_name="memory", memory_embedding_dim=2,
    )
    method = Mem0GMemoryMethod(config, answer_llm=None)
    memory = SimpleNamespace(vector_store=SimpleNamespace())
    assert method._load_native_vector_state(memory, "s1") == str(state)
    assert memory.vector_store.index.ntotal == 1
    assert memory.vector_store.index_to_id == {0: "id"}
    assert method._source_map == {"id": ["doc"]}
    assert (index_path.read_bytes(), store_path.read_bytes()) == original
    with pytest.raises(ValueError, match="sample mismatch"):
        method._load_native_vector_state(memory, "wrong")
    with pytest.raises(ValueError, match="no sample"):
        method._load_native_vector_state(memory, "missing")
