"""Build Natural Questions knowledge base for RAG testing.

This script extracts all documents from the NQ dataset and builds a searchable
index. Unlike the current (incorrect) approach where each sample uses its own
long answer as context, this builds a proper knowledge base that RAG methods
can retrieve from.

Usage:
    python -m scripts.build_index.build_nq_kb \\
        --jsonl /raid5/zhiyangli/benchmark/NaturalQuestions/nq-dev-all.jsonl \\
        --output-dir /raid5/zhiyangli/LLM-KnowledgeArena/knowledge_bases/nq
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def extract_documents_from_nq(jsonl_path: str) -> List[dict]:
    """Extract all documents from NQ dataset.

    Returns list of documents with structure:
    {
        "doc_id": str,
        "title": str,
        "text": str,
        "source_qids": List[str]  # IDs of questions that reference this doc
    }
    """
    documents = {}

    with open(jsonl_path) as f:
        for line in f:
            data = json.loads(line)

            # Extract document info
            doc_title = data.get("document_title", "")
            doc_url = data.get("document_url", "")

            if not doc_title:
                continue

            doc_id = doc_title.replace(" ", "_")

            # Extract long answer text
            long_answer_text = ""
            if data.get("annotations"):
                annotation = data["annotations"][0]
                long_answer = annotation.get("long_answer", {})
                idx = long_answer.get("candidate_index", -1)
                candidates = data.get("long_answer_candidates", [])

                if idx >= 0 and idx < len(candidates):
                    candidate = candidates[idx]
                    start = candidate.get("start_byte", 0)
                    end = candidate.get("end_byte", len(data.get("document_html", "")))
                    html = data.get("document_html", "")

                    # Simple text extraction (could be improved with BeautifulSoup)
                    text = html[start:end]
                    # Remove HTML tags (basic)
                    import re
                    text = re.sub(r'<[^>]+>', ' ', text)
                    text = ' '.join(text.split())

                    long_answer_text = text.strip()

            if not long_answer_text:
                continue

            # Add or update document
            qid = str(data.get("example_id", ""))
            if doc_id not in documents:
                documents[doc_id] = {
                    "doc_id": doc_id,
                    "title": doc_title,
                    "text": long_answer_text,
                    "source_qids": [qid]
                }
            else:
                if qid not in documents[doc_id]["source_qids"]:
                    documents[doc_id]["source_qids"].append(qid)

    return list(documents.values())


def save_knowledge_base(documents: List[dict], output_dir: str) -> None:
    """Save knowledge base to disk."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save as parquet for efficient loading
    df = pd.DataFrame(documents)
    parquet_path = output_path / "nq_kb.parquet"
    df.to_parquet(parquet_path, index=False)

    print(f"Saved {len(documents)} documents to {parquet_path}")

    # Save summary
    summary = {
        "total_docs": len(documents),
        "parquet_path": str(parquet_path),
    }
    summary_path = output_path / "kb_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary to {summary_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jsonl",
        default="/raid5/zhiyangli/benchmark/NaturalQuestions/nq-dev-all.jsonl",
        help="Path to NQ JSONL file"
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "knowledge_bases/nq"),
        help="Output directory for knowledge base"
    )

    args = parser.parse_args()

    print("Extracting documents from NQ dataset...")
    documents = extract_documents_from_nq(args.jsonl)
    print(f"Extracted {len(documents)} unique documents")

    save_knowledge_base(documents, args.output_dir)
    print("Done!")


if __name__ == "__main__":
    main()
