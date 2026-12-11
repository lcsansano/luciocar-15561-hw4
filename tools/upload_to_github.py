"""Upload this folder to GitHub as one commit, without needing git.

Uses the logged-in GitHub CLI (``gh api``) and the Git Data API.
Files matching ``.gitignore`` are skipped. The commit is a full
snapshot: files removed locally are removed from the repo too.

Usage (from the project root):
    .venv/bin/python tools/upload_to_github.py --dry-run
    .venv/bin/python tools/upload_to_github.py -m "commit message"
"""

import argparse
import base64
import fnmatch
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "lcsansano/luciocar-15561-hw4"  # TODO: confirm repo name before first upload
BRANCH = "main"
GH = str(Path.home() / ".local" / "bin" / "gh")


def gh_api(method, endpoint, payload=None, allow_fail=False):
    """Call the GitHub REST API through the gh CLI.

    Args:
        method (str): HTTP method, e.g. "GET" or "POST".
        endpoint (str): API path relative to https://api.github.com.
        payload (dict | None): JSON body, or None for no body.
        allow_fail (bool): Return None instead of raising on errors.

    Returns:
        dict | list | None: Parsed JSON response, or None if the call
            failed and ``allow_fail`` is true.

    Raises:
        RuntimeError: If the call fails and ``allow_fail`` is false.
    """
    cmd = [GH, "api", "-X", method, endpoint]
    if payload is not None:
        cmd += ["--input", "-"]
    res = subprocess.run(cmd, input=json.dumps(payload) if payload else None,
                         capture_output=True, text=True)
    if res.returncode != 0:
        if allow_fail:
            return None
        raise RuntimeError(f"{method} {endpoint} failed: {res.stderr or res.stdout}")
    return json.loads(res.stdout) if res.stdout.strip() else {}


def ignore_patterns(root):
    """Read non-comment patterns from the folder's .gitignore.

    Args:
        root (pathlib.Path): Project folder.

    Returns:
        list[str]: Patterns, in file order.
    """
    path = root / ".gitignore"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


# Folders that must never leave this computer, whatever .gitignore says:
# raw ticket exports (guests' personal data) and MIT course material.
NEVER_UPLOAD = ("data/raw/", "input/", "pictures/", ".venv/", ".git/")


def _matches(rel, pat):
    """Check one gitignore pattern (without a leading "!") against a path.

    Args:
        rel (str): POSIX path relative to the project root.
        pat (str): A single pattern, e.g. "data/raw/", "*.csv",
            "notes/", or "data/processed/*.csv".

    Returns:
        bool: True if the pattern matches the path.
    """
    parts = rel.split("/")
    if pat.endswith("/"):
        name = pat.rstrip("/").lstrip("/")
        if "/" in name:
            # Nested folder such as "data/raw/": match that path prefix.
            return rel.startswith(name + "/")
        return any(fnmatch.fnmatch(p, name) for p in parts[:-1])
    if "/" in pat:
        return fnmatch.fnmatch(rel, pat.lstrip("/"))
    return fnmatch.fnmatch(parts[-1], pat)


def is_ignored(rel, patterns):
    """Decide whether a path is ignored, following gitignore rules.

    Supports folder patterns ending in "/" (also nested ones such as
    "data/raw/"), basename globs, slash-containing path globs, and
    "!" negations. As in git, the last matching pattern wins. Paths
    under ``NEVER_UPLOAD`` are always ignored, even if a "!" rule
    would re-include them.

    Args:
        rel (str): POSIX path relative to the project root.
        patterns (list[str]): Patterns from ``ignore_patterns``.

    Returns:
        bool: True if the path should be skipped.
    """
    if any(rel.startswith(prefix) for prefix in NEVER_UPLOAD):
        return True
    ignored = False
    for pat in patterns:
        negate = pat.startswith("!")
        if _matches(rel, pat[1:] if negate else pat):
            ignored = not negate
    return ignored


def collect_files(root):
    """List the files to upload.

    Args:
        root (pathlib.Path): Project folder.

    Returns:
        list[str]: Sorted POSIX paths relative to ``root``.
    """
    patterns = ignore_patterns(root)
    files = []
    for path in root.rglob("*"):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            if not is_ignored(rel, patterns):
                files.append(rel)
    return sorted(files)


def ensure_branch(root):
    """Return the branch head commit, creating one if the repo is empty.

    In an empty repository, uploads ``.gitignore`` as an
    "Initial commit" first, because blobs cannot be created there.

    Args:
        root (pathlib.Path): Project folder; its .gitignore seeds an
            empty repository.

    Returns:
        str: SHA of the current head commit of ``BRANCH``.
    """
    ref = gh_api("GET", f"repos/{REPO}/git/ref/heads/{BRANCH}", allow_fail=True)
    if ref:
        return ref["object"]["sha"]
    content = base64.b64encode((root / ".gitignore").read_bytes()).decode()
    gh_api("PUT", f"repos/{REPO}/contents/.gitignore",
           {"message": "Initial commit", "content": content, "branch": BRANCH})
    ref = gh_api("GET", f"repos/{REPO}/git/ref/heads/{BRANCH}")
    return ref["object"]["sha"]


def upload(root, files, message):
    """Commit a full snapshot of the given files to ``BRANCH``.

    Args:
        root (pathlib.Path): Project folder.
        files (list[str]): Relative paths to include.
        message (str): Commit message.

    Returns:
        str: SHA of the new commit.
    """
    parent = ensure_branch(root)
    tree = []
    for rel in files:
        data = base64.b64encode((root / rel).read_bytes()).decode()
        blob = gh_api("POST", f"repos/{REPO}/git/blobs",
                      {"content": data, "encoding": "base64"})
        mode = "100755" if (root / rel).stat().st_mode & 0o111 else "100644"
        tree.append({"path": rel, "mode": mode, "type": "blob",
                     "sha": blob["sha"]})
        print(f"  uploaded {rel}")
    new_tree = gh_api("POST", f"repos/{REPO}/git/trees", {"tree": tree})
    commit = gh_api("POST", f"repos/{REPO}/git/commits",
                    {"message": message, "tree": new_tree["sha"],
                     "parents": [parent]})
    gh_api("PATCH", f"repos/{REPO}/git/refs/heads/{BRANCH}",
           {"sha": commit["sha"]})
    return commit["sha"]


def main():
    """Parse arguments, then list or upload the project files.

    Args:
        None.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-m", "--message", default="Update project files")
    parser.add_argument("--dry-run", action="store_true",
                        help="only list the files that would be uploaded")
    args = parser.parse_args()
    files = collect_files(ROOT)
    print(f"{len(files)} files for {REPO}@{BRANCH}:")
    for rel in files:
        print(f"  {rel}")
    if args.dry_run:
        return
    sha = upload(ROOT, files, args.message)
    print(f"Committed {sha[:7]}: https://github.com/{REPO}")


if __name__ == "__main__":
    main()
