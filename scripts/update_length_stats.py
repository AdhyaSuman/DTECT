"""
Rewrite data/<dataset>/processed/length_stats.json as words per raw document (docs.jsonl).

Older files hold the character length of the preprocessed train_texts, which made the
suggested number of documents for summarization far too small (e.g. k=0 for UN_Debates).

Usage:  python scripts/update_length_stats.py                 # all datasets under data/
        python scripts/update_length_stats.py UN_Debates
"""

import argparse
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from backend.inference.doc_retriever import length_stats_from_docs_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--data-dir", default=os.path.join(REPO, "data"))
    args = ap.parse_args()

    datasets = args.datasets or sorted(
        d for d in os.listdir(args.data_dir) if os.path.isfile(os.path.join(args.data_dir, d, "docs.jsonl")))
    for ds in datasets:
        docs = os.path.join(args.data_dir, ds, "docs.jsonl")
        out = os.path.join(args.data_dir, ds, "processed", "length_stats.json")
        old = json.load(open(out)) if os.path.isfile(out) else {}
        stats = length_stats_from_docs_jsonl(docs)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=4)
        print(f"{ds}: avg_len {old.get('avg_len', float('nan')):.1f} ({old.get('unit', 'chars, old format')}) "
              f"-> {stats['avg_len']:.1f} words per raw document ({stats['num_docs']} docs)")


if __name__ == "__main__":
    main()
