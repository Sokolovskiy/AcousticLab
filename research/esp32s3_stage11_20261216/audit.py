"""Read-only verification of archived research; never import experiment code."""

import argparse
import hashlib
import json
import platform
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
INITIAL_HEAD = "4af141d168d33164852e39ea6e03f919c814c4bd"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run():
    cache = {}
    manifests = []
    failures = []

    def check(base, name, expected):
        path = (base / name).resolve()
        relative = path.relative_to(ROOT).as_posix()
        if "holdout" in relative.lower():
            raise ValueError(f"Forbidden input: {relative}")
        if not path.is_file():
            failures.append(dict(path=relative, reason="missing"))
            return
        if relative not in cache:
            cache[relative] = dict(bytes=path.stat().st_size, sha256=digest(path))
        for key in ("bytes", "sha256"):
            if key in expected and expected[key] != cache[relative][key]:
                failures.append(dict(path=relative, field=key,
                                     expected=expected[key], actual=cache[relative][key]))

    def verify_manifest(path, entries):
        before = len(failures)
        check(ROOT, path.relative_to(ROOT), {})
        count = 0
        for base, name, expected in entries:
            check(base, name, expected)
            count += 1
        manifests.append(dict(path=path.relative_to(ROOT).as_posix(), entries=count,
                              passed=len(failures) == before, sha256=digest(path)))

    for directory in sorted(ROOT.joinpath("research").glob("esp32s3_stage*")):
        if directory == HERE or not directory.is_dir():
            continue
        path = directory / "evidence-manifest.json"
        if path.exists():
            data = read(path)
            if "source_sha256" in data:
                entries = [(ROOT, k, dict(sha256=v)) for k, v in data["source_sha256"].items()]
                entries += [(ROOT, row["path"], row) for row in data["excluded_artifacts"]]
            elif "files" in data:
                base = ROOT if directory.name.startswith("esp32s3_stage2_") else directory
                entries = [(base, row["path"], row) for row in data["files"]]
                entries += [(ROOT, row["path"], row) for row in data.get("registered_models_verified", [])]
            else:
                entries = [(directory, k, v) for k, v in data.items()]
            verify_manifest(path, entries)
            excluded = directory / "excluded-artifacts.json"
            if excluded.exists():
                base = directory if directory.name.startswith("esp32s3_stage3_") else ROOT
                verify_manifest(excluded, [(base, row["path"], row) for row in read(excluded)])
        else:
            path = directory / ("results/manifest.json" if directory.name.startswith("esp32s3_stage9_1_")
                                else "manifest.json")
            data = read(path)
            if isinstance(data, list):
                entries = [(ROOT, row["path"], row) for row in data]
            elif "evidence" in data:
                entries = [(directory, k, v) for k, v in data["evidence"].items()]
                entries += [(ROOT, k, v) for k, v in data["upstream"].items()]
                entries += [(ROOT, row["path"], row) for row in data["excluded"]]
            elif isinstance(data["files"], list):
                entries = [(directory, row["path"], row) for row in data["files"]]
                entries += [(ROOT, row["path"], row) for row in data["upstream_dependencies"]]
            else:
                entries = [(directory, k, v) for k, v in data["files"].items()]
                entries += [(ROOT, k, v) for k, v in data["sources"].items()]
            verify_manifest(path, entries)

    links = []
    for target in re.findall(r"\]\(([^)]+)\)", (HERE / "REPORT.uk.md").read_text(encoding="utf-8")):
        if "://" in target or target.startswith("#"):
            continue
        destination = HERE / target.split("#")[0]
        links.append(dict(target=target, exists=destination.is_file()))
        if not destination.is_file():
            failures.append(dict(path=target, reason="broken report link"))
    scope = subprocess.run(
        ["git", "diff", "--exit-code", INITIAL_HEAD, "--", ".",
         ":(exclude)research/esp32s3_stage11_20261216"],
        cwd=ROOT, capture_output=True, text=True, check=False)
    if scope.returncode:
        failures.append(dict(reason="previous tracked files changed", output=scope.stdout))
    return dict(initial_head=INITIAL_HEAD, python=platform.python_version(),
                scope="Read-only SHA-256/size checks; no inference, decoding, capture or Final Holdout access",
                manifests=manifests, unique_files=len(cache),
                unique_bytes=sum(row["bytes"] for row in cache.values()),
                files=cache, report_links=links, previous_tracked_unchanged=scope.returncode == 0,
                failures=failures, passed=not failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new audit JSON; refuse overwrite")
    args = parser.parse_args()
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            result = run()
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    else:
        result = run()
    print(json.dumps({key: result[key] for key in
                      ("unique_files", "unique_bytes", "previous_tracked_unchanged", "failures", "passed")},
                     ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
