"""
Smoke-test the six LLMs offered by DTECT (backend/llm/llm_router.py).

For each model:
  (a) look the ID up via the provider's list-models API and print every field the API
      reports for it, highlighting deprecation / shutdown fields and context limits;
  (b) label one topic of data/Sample_data through DTECT's own code path
      (get_llm -> get_topic_labels -> label_topic_temporal) with temperature=0;
      using get_llm(), i.e. the per-model settings table in backend/llm/llm_router.py;
  (c) if (b) is rejected because of temperature/reasoning/thinking settings, retry with the
      explicit variants in VARIANTS (e.g. reasoning_effort="none" with and without
      temperature=0; thinking disabled / between_tools without temperature) and print which
      variant worked and its output. With --all-variants, every variant is tried;
  (d) count tokens as the summarizer does (Anthropic/Gemini token-counting API, OpenAI
      tiktoken) and print the summary input budget.
The run ends with RESULT: PASS if get_llm() and token counting work for every tested model.

Keys are read from OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY; a missing key skips
that provider. Keys are never printed (all printed text is redacted). The script writes no
files: no label cache (cache_path=None), no bytecode (sys.dont_write_bytecode).

Usage (from the repo root, in the dtect environment):
  python -B scripts/test_llms.py                 # all providers with a key
  python -B scripts/test_llms.py --only Anthropic
  python -B scripts/test_llms.py --all-variants   # try every variant (more API calls)
"""

import sys
sys.dont_write_bytecode = True            # do not create __pycache__ files

import argparse
import contextlib
import io
import json
import os
import re
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

PROVIDER_KEYS = {"OpenAI": "OPENAI_API_KEY", "Anthropic": "ANTHROPIC_API_KEY", "Gemini": "GEMINI_API_KEY"}
FLAG_FIELDS = re.compile(r"deprecat|retire|shutdown|sunset|expir|end_of_life|eol|discontinu", re.I)
LIMIT_FIELDS = re.compile(r"token|context|limit", re.I)
SAMPLE = os.path.join(REPO, "data", "Sample_data")


# ---------------------------------------------------------------------- #
# Redaction: never print a key, even inside an error message
# ---------------------------------------------------------------------- #
_SECRETS = [v for v in (os.getenv(k) for k in PROVIDER_KEYS.values()) if v]
_KEY_PATTERNS = re.compile(r"(sk-[A-Za-z0-9_\-]{6,}|sk-ant-[A-Za-z0-9_\-]{6,}|AIza[0-9A-Za-z_\-]{20,})")


def redact(text):
    text = str(text)
    for s in _SECRETS:
        text = text.replace(s, "[REDACTED]")
    return _KEY_PATTERNS.sub("[REDACTED]", text)


def say(*parts):
    print(redact(" ".join(str(p) for p in parts)), flush=True)


# ---------------------------------------------------------------------- #
# (a) list-models API
# ---------------------------------------------------------------------- #
def list_openai(model, key):
    from openai import OpenAI
    for m in OpenAI(api_key=key).models.list():
        if m.id == model:
            return m.model_dump()
    return None


def list_anthropic(model, key):
    import anthropic
    for m in anthropic.Anthropic(api_key=key).models.list(limit=100):
        if m.id == model:
            return m.model_dump()
    return None


def list_gemini(model, key):
    import requests
    url = "https://generativelanguage.googleapis.com/v1beta/models"
    headers = {"x-goog-api-key": key}               # header, so the key is never part of a URL
    token = None
    while True:
        params = {"pageSize": 1000, **({"pageToken": token} if token else {})}
        r = requests.get(url, headers=headers, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        for m in data.get("models", []):
            if m.get("name") == f"models/{model}" or m.get("baseModelId") == model:
                return m
        token = data.get("nextPageToken")
        if not token:
            return None


LISTERS = {"OpenAI": list_openai, "Anthropic": list_anthropic, "Gemini": list_gemini}


def check_listing(provider, model, key):
    try:
        info = LISTERS[provider](model, key)
    except Exception as e:
        say(f"  (a) list-models API error: {type(e).__name__}: {e}")
        return {"listed": None, "error": redact(e)}
    if info is None:
        say("  (a) NOT FOUND in the list-models API")
        return {"listed": False}
    flagged = {k: v for k, v in info.items() if FLAG_FIELDS.search(k) and v is not None}
    limits = {k: v for k, v in info.items() if LIMIT_FIELDS.search(k)}
    say("  (a) listed. fields:", json.dumps(info, default=str))
    say("      shutdown/deprecation fields:", json.dumps(flagged, default=str) if flagged else "none reported")
    if limits:
        say("      token/context limits:", json.dumps(limits, default=str))
    return {"listed": True, "shutdown_fields": flagged, "limits": limits}


# ---------------------------------------------------------------------- #
# (b)/(c) one label through DTECT's code path
# ---------------------------------------------------------------------- #
def sample_topic():
    from backend.inference.process_beta import load_beta_matrix, load_time_labels
    models = sorted(d for d in os.listdir(SAMPLE)
                    if os.path.isfile(os.path.join(SAMPLE, d, "beta.npy")))
    beta, vocab = load_beta_matrix(os.path.join(SAMPLE, models[0], "beta.npy"),
                                   os.path.join(SAMPLE, "processed", "vocab.txt"))
    time_labels = load_time_labels(os.path.join(SAMPLE, "processed", "time2id.txt"))
    return beta[:, :1, :], vocab, time_labels, models[0]           # topic 0 only


# Variants per provider: (name, request settings). "default" is exactly get_llm(), i.e. the
# per-model settings table in backend/llm/llm_router.py; the others are explicit settings
# (None = parameter left out of the request).
VARIANTS = {
    "OpenAI": [
        ("default", None),
        ("temperature=0 + reasoning_effort=none", {"temperature": 0, "reasoning_effort": "none"}),
        ("no temperature + reasoning_effort=none", {"reasoning_effort": "none"}),
        ("no temperature", {}),
    ],
    "Anthropic": [
        ("default", None),
        ('no temperature + thinking=disabled', {"thinking": {"type": "disabled"}}),
        ('no temperature + thinking=between_tools', {"thinking": {"type": "between_tools"}}),
        ("no temperature", {}),
    ],
    "Gemini": [
        ("default", None),
        ("no temperature", {}),
    ],
}


def build_llm(provider, model, key, settings):
    """settings None -> get_llm() as DTECT uses it; otherwise a client with exactly `settings`."""
    from backend.llm.llm_router import get_llm
    if settings is None:
        return get_llm(provider=provider, model=model, api_key=key)
    if provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model_name=model, openai_api_key=key, **settings)
    if provider == "Anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, anthropic_api_key=key, **settings)
    if provider == "Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(model=model, google_api_key=key,
                                     **{"temperature": 0, **settings})
        if "temperature" not in settings:
            # langchain-google-genai 2.1.5 rejects temperature=None and would otherwise send its
            # 0.7 default; clearing the field makes _prepare_params omit it from the request
            object.__setattr__(llm, "temperature", None)
        return llm
    raise ValueError(provider)


def describe(settings, model):
    from backend.llm.llm_router import get_model_settings
    s = get_model_settings(model) if settings is None else settings
    return json.dumps(s) if s else "{} (no temperature)"


def try_label(provider, model, key, settings, topic):
    """Returns (label or None, error or None). Uses get_topic_labels with cache_path=None."""
    from backend.llm_utils.label_generator import get_topic_labels
    beta, vocab, time_labels = topic
    try:
        llm = build_llm(provider, model, key, settings)
    except Exception as e:
        return None, f"client construction failed: {type(e).__name__}: {e}"
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):            # label_topic_temporal prints errors
            labels = get_topic_labels(beta, vocab, time_labels, llm, cache_path=None)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    printed = buf.getvalue()
    err = re.search(r"\[Labeling Error\] (.*)", printed, re.S)
    if err:
        return None, err.group(1).strip()
    return labels.get(0), None


RETRYABLE = re.compile(r"temperature|reasoning|thinking", re.I)


def check_token_count(provider, model, key):
    """(d) token counting as the summarizer does it (provider API or tiktoken fallback)."""
    from backend.llm_utils.token_utils import count_llm_input_tokens, get_input_token_budget
    text = "The General Assembly discussed peace, security and sustainable development. " * 20
    try:
        llm = build_llm(provider, model, key, None)
        n, method = count_llm_input_tokens(text, llm, provider)
        ok = method in ("anthropic_api", "gemini_api", "tiktoken") and (provider == "OpenAI") == (method == "tiktoken")
        say(f"  (d) token count of a 1,500-character text: {n} via {method}"
            f"{'' if ok else '  <- provider API failed, fallback estimate used'}; "
            f"summary input budget {get_input_token_budget(model, provider)}")
        return {"count_method": method, "count_ok": ok}
    except Exception as e:
        say(f"  (d) token counting error: {type(e).__name__}: {e}")
        return {"count_method": None, "count_ok": False}


def test_model(provider, model, key, topic, all_variants=False):
    say(f"\n=== {provider} / {model}")
    result = {"provider": provider, "model": model}
    result.update(check_listing(provider, model, key))

    for i, (name, settings) in enumerate(VARIANTS[provider]):
        desc = f"{name}: {describe(settings, model)}"
        label, err = try_label(provider, model, key, settings, topic)
        step = "b" if i == 0 else "c"
        if err is None:
            say(f"  ({step}) OK with [{desc}] -> label: {label!r}")
            result.setdefault("worked_all", []).append(name)
            if "worked" not in result:
                result.update(worked=name, worked_desc=desc, label=label)
            if not all_variants:
                break
            continue
        say(f"  ({step}) FAILED with [{desc}]: {err[:600]}")
        result.setdefault("errors", {})[name] = redact(err[:600])
        if i == 0 and not all_variants and not RETRYABLE.search(err):
            say("      not a temperature/reasoning/thinking rejection -> no retries")
            break
    result.setdefault("worked", None)
    result.update(check_token_count(provider, model, key))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=list(PROVIDER_KEYS), nargs="+")
    ap.add_argument("--all-variants", action="store_true",
                    help="try every variant instead of stopping at the first that works")
    args = ap.parse_args()

    from backend.llm.llm_router import list_supported_models
    beta, vocab, time_labels, topic_model = sample_topic()
    say(f"Sample topic: data/Sample_data/{topic_model}, topic 0, {beta.shape[0]} time steps")

    results = []
    for provider, env in PROVIDER_KEYS.items():
        if args.only and provider not in args.only:
            continue
        key = os.getenv(env)
        models = list_supported_models(provider)
        if not key:
            say(f"\n=== {provider}: {env} not set -> skipping {', '.join(models)}")
            results += [{"provider": provider, "model": m, "skipped": True} for m in models]
            continue
        for model in models:
            try:
                results.append(test_model(provider, model, key, (beta, vocab, time_labels), args.all_variants))
            except Exception as e:
                say(f"  unexpected error: {type(e).__name__}: {e}")
                say(traceback.format_exc(limit=3))
                results.append({"provider": provider, "model": model, "worked": None, "error": redact(e)})

    say("\n=== Summary")
    say(f"{'provider':<10} {'model':<22} {'listed':<7} {'shutdown':<10} {'token count':<18} "
        f"{'get_llm() ok':<13} variants that worked")
    for r in results:
        if r.get("skipped"):
            say(f"{r['provider']:<10} {r['model']:<22} {'-':<7} {'-':<10} {'-':<18} {'-':<13} skipped (no key)")
            continue
        sd = ",".join(f"{k}={v}" for k, v in r["shutdown_fields"].items()) if r.get("shutdown_fields") else "none"
        default_ok = "default" in r.get("worked_all", [])
        say(f"{r['provider']:<10} {r['model']:<22} {str(r.get('listed')):<7} {sd:<10} "
            f"{str(r.get('count_method')):<18} {('yes' if default_ok else 'NO'):<13} "
            f"{', '.join(r.get('worked_all', [])) or 'none'}")
    failed = [r["model"] for r in results if not r.get("skipped") and
              ("default" not in r.get("worked_all", []) or not r.get("count_ok"))]
    tested = [r for r in results if not r.get("skipped")]
    skipped = [r["model"] for r in results if r.get("skipped")]
    if not tested:
        say("\nRESULT: NOT RUN (no API keys set)")
    else:
        say("\nRESULT:", "PASS (get_llm() and token counting work for all tested models)" if not failed
            else f"FAIL for: {', '.join(failed)}",
            f"| skipped (no key): {', '.join(skipped)}" if skipped else "")


if __name__ == "__main__":
    main()
