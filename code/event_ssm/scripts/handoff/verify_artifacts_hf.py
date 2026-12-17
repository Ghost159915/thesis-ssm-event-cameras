"""Check that the private Hugging Face artifacts repo holds every staged file, byte for byte.

Usage: python verify_artifacts_hf.py <hf_repo_id> <staging_dir>

For each file listed in <staging_dir>/_handoff/MANIFEST.sha256 (plus the _handoff files themselves) the
remote file must exist with the same size, and its content hash must match: the LFS sha256 for large files,
the git blob sha1 for small files stored directly in git. The repo must be private. Exit 0 only if
everything matches; otherwise every problem is listed and the exit code is 1.
"""
import hashlib
import os
import sys

from huggingface_hub import HfApi


def git_blob_sha1(path: str) -> str:
    """The id git gives a file's content: sha1 over 'blob <size>\\0' + bytes."""
    h = hashlib.sha1()
    h.update(f"blob {os.path.getsize(path)}\0".encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    repo, stage = sys.argv[1], sys.argv[2]
    api = HfApi()
    info = api.model_info(repo)
    problems = []
    if not info.private:
        problems.append(f"repo {repo} is PUBLIC")

    local_sha = {}
    with open(os.path.join(stage, "_handoff", "MANIFEST.sha256")) as f:
        for line in f:
            digest, rel = line.rstrip("\n").split("  ", 1)
            local_sha[rel[2:] if rel.startswith("./") else rel] = digest
    expected = set(local_sha) | {"_handoff/MANIFEST.sha256", "_handoff/CHECKPOINTS.md"}

    remote = {e.path: e for e in api.list_repo_tree(repo, recursive=True, expand=True)
              if getattr(e, "size", None) is not None}            # files only (folders have no size)
    remote.pop(".gitattributes", None)                             # created by the Hub itself

    for rel in sorted(expected - set(remote)):
        problems.append(f"missing on the Hub: {rel}")
    for rel in sorted(set(remote) - expected):
        problems.append(f"on the Hub but not staged: {rel}")

    checked_sha256 = checked_sha1 = 0
    for rel in sorted(expected & set(remote)):
        path, entry = os.path.join(stage, rel), remote[rel]
        if entry.size != os.path.getsize(path):
            problems.append(f"size differs: {rel} (local {os.path.getsize(path)}, hub {entry.size})")
            continue
        lfs = getattr(entry, "lfs", None)
        if lfs is not None and getattr(lfs, "sha256", None):
            want = local_sha.get(rel) or hashlib.sha256(open(path, "rb").read()).hexdigest()
            if lfs.sha256 != want:
                problems.append(f"sha256 differs: {rel}")
            checked_sha256 += 1
        else:
            if entry.blob_id != git_blob_sha1(path):
                problems.append(f"git blob differs: {rel}")
            checked_sha1 += 1

    total = sum(e.size for e in remote.values())
    print(f"[verify] {repo}: {len(remote)} remote files, {total / 1e9:.2f} GB, private={info.private}")
    print(f"[verify] content checked: {checked_sha256} by LFS sha256, {checked_sha1} by git blob sha1")
    if problems:
        print(f"[verify] FAILED: {len(problems)} problem(s)")
        for p in problems[:200]:
            print("   ", p)
        return 1
    print(f"[verify] OK: all {len(expected)} staged files are on the Hub with identical content")
    return 0


if __name__ == "__main__":
    sys.exit(main())
