"""Verify that a candidate Git tree preserves every file from a base tree."""
import argparse
import subprocess


def tree(reference):
    output = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", reference]
    )
    result = {}
    for entry in output.split(b"\0"):
        if entry:
            metadata, path = entry.split(b"\t", 1)
            result[path] = metadata
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--candidate", default="HEAD")
    args = parser.parse_args(argv)
    baseline, candidate = tree(args.base), tree(args.candidate)
    changed = [path for path, value in baseline.items() if candidate.get(path) != value]
    if changed:
        print(f"FAIL: {len(changed)} existing base paths changed or missing")
        for path in sorted(changed):
            print(path.decode("utf-8", errors="replace"))
        return 1
    print(f"PASS: all {len(baseline)} base files preserved; "
          f"{len(candidate.keys() - baseline.keys())} added paths")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
