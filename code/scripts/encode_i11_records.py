"""Build I11's additional text-access index on CPU, without editing GraphRAG."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('OMP_NUM_THREADS', '4')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    start = time.perf_counter()
    payload = json.loads(Path(args.input).read_text())
    model = SentenceTransformer(args.model, device='cpu', local_files_only=True)
    keys, texts = [], []
    for group, rows in payload.items():
        for i, row in enumerate(rows):
            keys.append((group, i))
            texts.append(row['text'])
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    groups = {group: np.empty((len(rows), vectors.shape[1]), dtype=np.float32) for group, rows in payload.items()}
    for key, vector in zip(keys, vectors):
        groups[key[0]][key[1]] = vector
    target = Path(args.output)
    np.savez_compressed(target, **groups)
    info = {'model': args.model, 'device': 'cpu', 'normalize_embeddings': True,
            'max_seq_length': model.max_seq_length, 'wall_s': time.perf_counter() - start,
            'records': {k: len(v) for k, v in payload.items()}, 'index_bytes': target.stat().st_size,
            'input_sha256': hashlib.sha256(Path(args.input).read_bytes()).hexdigest()}
    target.with_suffix('.meta.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
