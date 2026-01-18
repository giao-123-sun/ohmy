import argparse
import csv
import os
from pathlib import Path

from .matcher import ImageMatcher, load_truth


def _cmd_build(args: argparse.Namespace) -> int:
    truth = load_truth(args.truth)
    matcher = ImageMatcher.build_from_dir(args.library, truth, pattern=args.pattern, require_truth=not args.no_require_truth)
    matcher.save_cache(args.cache)
    print(f"cached: {args.cache}")
    print(f"items: {len(matcher.library)}")
    return 0


def _load_matcher(args: argparse.Namespace) -> ImageMatcher:
    if args.cache and os.path.exists(args.cache):
        return ImageMatcher.load_cache(args.cache)
    truth = load_truth(args.truth)
    return ImageMatcher.build_from_dir(args.library, truth, pattern=args.pattern, require_truth=not args.no_require_truth)


def _cmd_match(args: argparse.Namespace) -> int:
    matcher = _load_matcher(args)
    label, score, src = matcher.match_best(args.image, exclude_name=None)
    print(f"{label}\t{score:.2f}\t{src}")
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    matcher = _load_matcher(args)
    truth_map = load_truth(args.truth)
    files = list(Path(args.dir).glob(args.pattern))

    def sort_key(p: Path):
        stem = p.stem
        num = "".join([c for c in stem if c.isdigit()])
        return int(num) if num else stem

    files.sort(key=sort_key)

    correct = 0
    lazy_correct = 0
    total = 0
    rows = []

    for p in files:
        truth = truth_map.get(p.name, "")
        exclude = p.name if args.exclude_self else None
        pred, score, src = matcher.match_best(str(p), exclude_name=exclude)

        status = ""
        if truth:
            total += 1
            if pred == truth:
                correct += 1
                lazy_correct += 1
                status = "OK"
            elif pred.lower() == truth.lower():
                lazy_correct += 1
                status = "LAZY_OK"
            else:
                status = "FAIL"

        print(f"{p.name}\t{truth}\t{pred}\t{status}\t{score:.2f}\t{src}")
        rows.append((p.name, truth, pred, status, f"{score:.2f}", src))

    if total:
        acc = correct / total * 100
        lazy = lazy_correct / total * 100
        print(f"Accuracy: {correct}/{total} ({acc:.2f}%)")
        print(f"Lazy Accuracy: {lazy_correct}/{total} ({lazy:.2f}%)")

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "truth", "prediction", "status", "score", "match_source"])
            w.writerows(rows)

    return 0


def main() -> None:
    p = argparse.ArgumentParser(prog="ohmy-match")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Build and cache a matching library")
    p_build.add_argument("--library", required=True)
    p_build.add_argument("--truth", default="truth.csv")
    p_build.add_argument("--pattern", default="*.png")
    p_build.add_argument("--no-require-truth", action="store_true")
    p_build.add_argument("--cache", default="library_cache.pkl")
    p_build.set_defaults(func=_cmd_build)

    p_match = sub.add_parser("match", help="Match a single image to the library")
    p_match.add_argument("--image", required=True)
    p_match.add_argument("--library", required=True)
    p_match.add_argument("--truth", default="truth.csv")
    p_match.add_argument("--pattern", default="*.png")
    p_match.add_argument("--no-require-truth", action="store_true")
    p_match.add_argument("--cache", default=None)
    p_match.set_defaults(func=_cmd_match)

    p_batch = sub.add_parser("batch", help="Batch match a directory and report accuracy")
    p_batch.add_argument("--dir", required=True)
    p_batch.add_argument("--library", required=True)
    p_batch.add_argument("--truth", default="truth.csv")
    p_batch.add_argument("--pattern", default="*.png")
    p_batch.add_argument("--no-require-truth", action="store_true")
    p_batch.add_argument("--exclude-self", action="store_true")
    p_batch.add_argument("--cache", default=None)
    p_batch.add_argument("--out", default=None)
    p_batch.set_defaults(func=_cmd_batch)

    args = p.parse_args()
    raise SystemExit(args.func(args))
