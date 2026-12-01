"""Compare two JSON outputs produced by benchmark_embedding_device.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--gpu", required=True)
    args = parser.parse_args()
    cpu = load(args.cpu)
    gpu = load(args.gpu)

    def keyed(records: list[dict]) -> dict[str, dict]:
        counts: dict[str, int] = {}
        result: dict[str, dict] = {}
        for row in records:
            qid = str(row["qid"])
            occurrence = counts.get(qid, 0)
            counts[qid] = occurrence + 1
            result[f"{qid}#{occurrence}"] = row
        return result

    cpu_records = keyed(cpu["records"])
    gpu_records = keyed(gpu["records"])
    common = sorted(set(cpu_records) & set(gpu_records))
    exact = 0
    jaccards = []
    score_diffs = []
    for qid in common:
        c = cpu_records[qid]
        g = gpu_records[qid]
        c_ids, g_ids = c["top_ids"], g["top_ids"]
        exact += int(c_ids == g_ids)
        c_set, g_set = set(c_ids), set(g_ids)
        jaccards.append(len(c_set & g_set) / len(c_set | g_set) if c_set | g_set else 1.0)
        score_diffs.extend(abs(a - b) for a, b in zip(c["top_scores"], g["top_scores"]))

    result = {
        "bench": cpu["bench"],
        "common_queries": len(common),
        "topk_exact_match_rate": exact / len(common) if common else None,
        "topk_mean_jaccard": sum(jaccards) / len(jaccards) if jaccards else None,
        "topk_mean_score_abs_diff": sum(score_diffs) / len(score_diffs) if score_diffs else None,
        "cpu_index_s": cpu["index_s"],
        "gpu_index_s": gpu["index_s"],
        "index_speedup_gpu_over_cpu": cpu["index_s"] / gpu["index_s"],
        "cpu_query_s": cpu["query_s"],
        "gpu_query_s": gpu["query_s"],
        "query_speedup_gpu_over_cpu": cpu["query_s"] / gpu["query_s"],
        "cpu_total_embedding_s": cpu["index_s"] + cpu["query_s"],
        "gpu_total_embedding_s": gpu["index_s"] + gpu["query_s"],
        "total_speedup_gpu_over_cpu": (cpu["index_s"] + cpu["query_s"])
        / (gpu["index_s"] + gpu["query_s"]),
        "cpu_support_hit_rate": cpu["support_hit_rate"],
        "gpu_support_hit_rate": gpu["support_hit_rate"],
        "cpu_support_recall_fraction": cpu["support_recall_fraction"],
        "gpu_support_recall_fraction": gpu["support_recall_fraction"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
