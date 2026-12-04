"""
Pre-fill data/<dataset>/BERTopic/topic_label_cache.json exactly as the app would.

Follows app/ui.py: get_llm(provider, model) -> load_beta_matrix (here on beta.npz, the
file deployed to the Space) -> load_time_labels -> get_topic_labels(beta, vocab,
time_labels, llm, <model dir>/topic_label_cache.json). Topics already in the cache are
reused, as in the app.

label_topic_temporal caches the placeholder "Unknown Topic" when an API call fails; such
entries are removed again after each dataset (and reported), so a re-run retries them and
the app never shows a cached failure.

The API key is read from the environment (OPENAI_API_KEY for OpenAI) and never printed.

Usage:  python -B scripts/build_label_cache.py                       # all three datasets
        python -B scripts/build_label_cache.py --datasets UN_Debates
"""
import sys
sys.dont_write_bytecode = True

import argparse
import contextlib
import io
import json
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from backend.inference.process_beta import load_beta_matrix, load_time_labels   # noqa: E402
from backend.llm.llm_router import get_llm                                     # noqa: E402
from backend.llm_utils.label_generator import get_topic_labels                 # noqa: E402

DATASETS = ["ACL_Anthology", "TCPD_IPD_Finance", "UN_Debates"]
FAILED_LABEL = "Unknown Topic"            # what label_topic_temporal caches on errors
ENV_KEYS = {"OpenAI": "OPENAI_API_KEY", "Anthropic": "ANTHROPIC_API_KEY", "Gemini": "GEMINI_API_KEY"}
_KEY_PATTERN = re.compile(r"(sk-[A-Za-z0-9_\-]{6,}|AIza[0-9A-Za-z_\-]{20,})")


def redact(text, key):
    text = str(text).replace(key, "[REDACTED]") if key else str(text)
    return _KEY_PATTERN.sub("[REDACTED]", text)


def read_cache(path):
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--model-dir", default="BERTopic")
    ap.add_argument("--provider", default="OpenAI", choices=list(ENV_KEYS))
    ap.add_argument("--llm", default="gpt-6-luna")
    ap.add_argument("--data-dir", default=os.path.join(REPO, "data"))
    args = ap.parse_args()

    key = os.getenv(ENV_KEYS[args.provider])
    if not key:
        sys.exit(f"{ENV_KEYS[args.provider]} is not set; nothing done.")
    llm = get_llm(provider=args.provider, model=args.llm, api_key=key)     # as app/ui.py:167
    print(f"LLM: {args.provider} / {args.llm}")

    ok = True
    for ds in args.datasets:
        dataset_path = os.path.join(args.data_dir, ds)
        model_path = os.path.join(dataset_path, args.model_dir)
        beta_path = os.path.join(model_path, "beta.npz")                  # the deployed file
        cache_path = os.path.join(model_path, "topic_label_cache.json")   # as app/ui.py:123
        beta, vocab = load_beta_matrix(beta_path, os.path.join(dataset_path, "processed/vocab.txt"))
        time_labels = load_time_labels(os.path.join(dataset_path, "processed/time2id.txt"))
        before = read_cache(cache_path)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):          # label_topic_temporal prints API errors
            labels = get_topic_labels(beta, vocab, time_labels, llm, cache_path)
        errors = re.findall(r"\[Labeling Error\] (.*)", buf.getvalue())

        cache = read_cache(cache_path)
        failed = [k for k, v in cache.items() if v == FAILED_LABEL]
        if failed:                                     # never leave cached failures behind
            for k in failed:
                del cache[k]
            with open(cache_path, "w") as f:
                json.dump(cache, f, indent=2)
        K = beta.shape[1]
        good = sum(1 for v in labels.values() if v != FAILED_LABEL)
        print(f"{ds:<17} beta {beta.shape} {beta.dtype} | topics {K} | labels ok {good}/{K} | "
              f"new cache entries {len(set(cache) - set(before))} | "
              f"cache entries now {len(cache)} -> {os.path.relpath(cache_path, REPO)}")
        if failed or errors:
            ok = False
            print(f"  {len(failed)} failed label(s) removed from the cache; first error: "
                  f"{redact(errors[0], key)[:300] if errors else '-'}")
        for k in sorted(labels)[:3]:
            print(f"  topic {k}: {labels[k]}")
    print("RESULT:", "OK (all topics labelled)" if ok else "INCOMPLETE - re-run to retry the failed topics")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
