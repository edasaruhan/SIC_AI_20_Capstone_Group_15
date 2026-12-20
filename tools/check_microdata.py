"""T3 - Block PISA microdata before it reaches GitHub.

    python tools/check_microdata.py           check every file tracked or staged in the repository
    python tools/check_microdata.py --push    used by .githooks/pre-push: check every file in the
                                              commits that are about to be pushed (so a file that was
                                              added and later deleted is still caught)

A file is blocked when it is a raw/derived data format, or when a table or notebook contains
student/school identifiers, weights or plausible values. Aggregated tables pass.
"""
import os
import re
import subprocess
import sys

BLOCKED_EXT = {".sav", ".zsav", ".sas7bdat", ".por", ".dta", ".parquet", ".feather", ".npy", ".npz",
               ".pkl", ".pickle", ".zip", ".7z", ".rar", ".gz", ".xlsx", ".xls", ".db", ".sqlite"}
BLOCKED_DIR = re.compile(r"(^|/)data/")
SCAN_EXT = {".csv", ".tsv", ".json", ".jsonl", ".txt", ".ipynb", ".html"}
# Column names as data keys/headers, and the 8-digit PISA IDs of Türkiye (country code 792)
MICRODATA = re.compile(r"CNTSTUID|CNTSCHID|W_FSTUWT|W_FSTURWT\d|\bPV\d{1,2}(MATH|READ|SCIE)\b")
TUR_ID = re.compile(r"(?<![\d.])792\d{5}(\.0)?(?![\d.])")
MAX_ROWS = 2000                 # no aggregated table of ours is this long
ZERO = re.compile(r"^0+$")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def problem(path, read):
    """Reason why the file must not be published, or None. read() returns its bytes."""
    ext = os.path.splitext(path)[1].lower()
    if BLOCKED_DIR.search(path):
        return "file inside data/"
    if ext in BLOCKED_EXT:
        return f"data or archive format {ext}"
    if ext in SCAN_EXT:
        text = read().decode("utf-8", errors="replace")
        hit = MICRODATA.search(text) or TUR_ID.search(text)
        if hit:
            return f"contains '{hit.group(0)}'"
        if ext in {".csv", ".tsv"} and text.count("\n") > MAX_ROWS:
            return f"more than {MAX_ROWS} rows"
    return None


def tracked_files():
    for path in git("ls-files", "-z").decode().split("\0"):
        if path:
            yield path, lambda p=path: git("show", f":{p}")


def pushed_files(stdin):
    """Files added or changed in commits the remote does not have yet."""
    seen = set()
    for line in stdin:
        parts = line.split()
        if len(parts) != 4 or ZERO.match(parts[1]):     # empty line or branch deletion
            continue
        for commit in git("rev-list", parts[1], "--not", "--remotes").decode().split():
            out = git("diff-tree", "-r", "-z", "--root", "-m", "--no-commit-id",
                      "--diff-filter=d", commit).decode().split("\0")
            for meta, path in zip(out[::2], out[1::2]):
                blob = meta.split()[3]
                if (blob, path) not in seen:
                    seen.add((blob, path))
                    yield path, lambda b=blob: git("cat-file", "blob", b)


def main():
    files = pushed_files(sys.stdin) if "--push" in sys.argv else tracked_files()
    n, bad = 0, []
    for path, read in files:
        n += 1
        reason = problem(path, read)
        if reason:
            bad.append((path, reason))
    if bad:
        print("BLOCKED: these files may contain PISA microdata:")
        for path, reason in bad:
            print(f"  {path}: {reason}")
        print("Remove them from the commits (not only from the folder) before pushing.")
        return 1
    print(f"Microdata check passed ({n} files).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
