"""
Deploy the DTECT revision to the Hugging Face Space AdhyaSuman/DTECT in ONE commit.

Uploads an explicit allowlist (nothing else):
  * code files that differ between the Space and branch bertopic-revision (CODE_FILES);
  * data/<dataset>/BERTopic/beta.npz and topic_label_cache.json for the three datasets;
  * data/<dataset>/processed/length_stats.json for the three datasets.

Never uploads: any beta.npy under a BERTopic folder, .env / *.key files, results/,
caches (__pycache__, *.pyc), .venv, or the Space-only files (README.md with its YAML
header, requirements.txt, Dockerfile, .gitattributes, backend/__init__.py,
app/.streamlit/config.toml). Every path is checked against these rules before upload.

--dry-run (default): print the files, their sizes, whether each is new / changed /
unchanged on the Space, and the Space size afterwards. Uses only public metadata, no token.
--push: create the commit. Reads HF_TOKEN from the environment (never printed).

Usage:  python -B scripts/deploy_space.py              # dry run
        python -B scripts/deploy_space.py --push
"""
import sys
sys.dont_write_bytecode = True

import argparse
import fnmatch
import hashlib
import json
import os
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACE = "AdhyaSuman/DTECT"
DATASETS = ["ACL_Anthology", "TCPD_IPD_Finance", "UN_Debates"]

# Code files whose Space version is an older version of the same file in our git history
# (checked 2026-12-04 against Space commit b5df82a); safe to replace.
CODE_FILES = [
    "app/ui.py",
    "backend/datasets/preprocess.py",
    "backend/inference/doc_retriever.py",
    "backend/inference/process_beta.py",
    "backend/llm/custom_gemini.py",
    "backend/llm/llm_router.py",
    "backend/llm_utils/summarizer.py",
    "backend/llm_utils/token_utils.py",
    "backend/models/BERTopic_trainer.py",
]
DATA_FILES = [f"data/{ds}/{rel}" for ds in DATASETS for rel in
              ("BERTopic/beta.npz", "BERTopic/topic_label_cache.json", "processed/length_stats.json")]

SPACE_ONLY = {"README.md", "requirements.txt", "Dockerfile", ".gitattributes",
              "backend/__init__.py", "app/.streamlit/config.toml"}
FORBIDDEN = ["*BERTopic/beta.npy", "*.env", ".env", "*.key", "results/*", "*__pycache__*",
             "*.pyc", ".venv/*", "*/.venv/*", ".git/*", "*.tgz"]


def check_path(path):
    if path in SPACE_ONLY:
        raise SystemExit(f"refusing to upload Space-only file: {path}")
    for pat in FORBIDDEN:
        if fnmatch.fnmatch(path, pat):
            raise SystemExit(f"refusing to upload forbidden path {path} (matches {pat})")


def validate(path, abs_path):
    """Content checks; returns a short note."""
    if path.endswith("beta.npz"):
        import numpy as np
        with np.load(abs_path) as z:
            assert list(z.keys()) == ["beta"], f"{path}: arrays {list(z.keys())}, expected ['beta']"
            b = z["beta"]
        assert b.dtype == np.float32 and b.ndim == 3, f"{path}: {b.dtype} {b.shape}"
        return f"float32 {b.shape}"
    if path.endswith("topic_label_cache.json"):
        cache = json.load(open(abs_path))
        bad = [k for k, v in cache.items() if v == "Unknown Topic"]
        assert cache and not bad, f"{path}: empty or contains failed labels - run build_label_cache.py"
        return f"{len(cache)} labels"
    if path.endswith("length_stats.json"):
        s = json.load(open(abs_path))
        assert s.get("unit") == "words", f"{path}: old format - run scripts/update_length_stats.py"
        return f"avg {s['avg_len']:.0f} words"
    return ""


def git_sha1_blob(abs_path):
    data = open(abs_path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def sha256(abs_path):
    h = hashlib.sha256()
    with open(abs_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_state():
    def run(*cmd):
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = run("git", "status", "--porcelain", "--", *CODE_FILES)
    return run("git", "rev-parse", "--short", "HEAD"), run("git", "rev-parse", "--abbrev-ref", "HEAD"), dirty


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", default=True, help="only list files (default)")
    g.add_argument("--push", action="store_true", help="create the commit on the Space")
    args = ap.parse_args()

    from huggingface_hub import HfApi, CommitOperationAdd
    head, branch, dirty = git_head_state()
    if dirty and args.push:
        raise SystemExit(f"code files differ from the last commit; commit them first:\n{dirty}")

    # Current Space state (public metadata, no token)
    info = HfApi().space_info(SPACE, files_metadata=True, token=False)
    remote = {s.rfilename: s for s in info.siblings}
    total_before = sum(s.size or 0 for s in info.siblings)

    files, total_after, n_upload, problems = [], total_before, 0, []
    for path in CODE_FILES + DATA_FILES:
        check_path(path)
        abs_path = os.path.join(REPO, path)
        if not os.path.isfile(abs_path):
            problems.append(f"missing local file: {path}")
            continue
        try:
            note = validate(path, abs_path)
        except AssertionError as e:
            problems.append(str(e))
            note = "INVALID"
        size = os.path.getsize(abs_path)
        r = remote.get(path)
        if r is None:
            status = "new"
        elif (r.lfs and r.lfs.sha256 == sha256(abs_path)) or (not r.lfs and r.blob_id == git_sha1_blob(abs_path)):
            status = "unchanged"
        else:
            status = "changed"
        if status != "unchanged":
            total_after += size - ((r.size or 0) if r else 0)
            n_upload += 1
        files.append((path, abs_path, size, status, note))

    print(f"Space {SPACE} @ {info.sha[:7]} | local branch {branch} @ {head}")
    print(f"{'status':<10} {'size MB':>9}  file")
    for path, _, size, status, note in files:
        print(f"{status:<10} {size / 1e6:9.3f}  {path}  {('(' + note + ')') if note else ''}")
    print(f"\n{n_upload} of {len(files)} files to upload, "
          f"{sum(s for _, _, s, st, _ in files if st != 'unchanged') / 1e6:.1f} MB")
    print(f"Space size (current files): {total_before / 1e6:.1f} MB -> {total_after / 1e6:.1f} MB "
          f"(limit ~1 GB)")
    # The Space-only files and all other Space files are left untouched (not in the commit).

    if problems:
        print("\nPROBLEMS (fix before --push):\n  " + "\n  ".join(problems))
    if not args.push:
        print("\nDry run only. Re-run with --push to create the commit.")
        sys.exit(1 if problems else 0)
    if problems:
        raise SystemExit("not pushing: fix the problems above first")
    if n_upload == 0:
        print("Nothing to upload.")
        return
    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set.")
    ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=a) for p, a, _, st, _ in files if st != "unchanged"]
    msg = f"Deploy DTECT revision ({branch} @ {head}): BERTopic model, LLM updates, summary token budget"
    try:
        res = HfApi(token=token).create_commit(
            repo_id=SPACE, repo_type="space", operations=ops, commit_message=msg,
            commit_description="Uploaded with scripts/deploy_space.py. BERTopic beta stored as lossless "
                               "float32 .npz; Space-only files unchanged.",
            parent_commit=info.sha)                 # fail instead of overwriting newer Space changes
    except Exception as e:
        raise SystemExit(f"commit failed: {type(e).__name__}: {str(e).replace(token, '[REDACTED]')[:500]}")
    print(f"Committed {len(ops)} files: {res.commit_url}")


if __name__ == "__main__":
    main()
