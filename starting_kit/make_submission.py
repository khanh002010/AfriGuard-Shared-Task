"""
AfriGuard starting kit -- build a valid submission archive.

This script turns the released data into a correctly shaped submission zip.
Use it as a template: replace `predict()` with your own model and keep
everything else.

Examples
--------
# baseline over the TEST split, both tasks, all ten languages
python make_submission.py --data-dir ../public_data --split test \\
                          --out my_submission.zip

# evaluate yourself on the DEV split first
python make_submission.py --data-dir ../public_data --split dev \\
                          --out dev_predictions.zip
python score_local.py --submission dev_predictions.zip \\
                      --data-dir ../public_data --split dev

# only Task A, only three languages
python make_submission.py --data-dir ../public_data --split test \\
                          --out task_a.zip --tasks a --languages amharic hausa yoruba
"""

import argparse
import csv
import io
import json
import os
import random
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))

with io.open(os.path.join(HERE, "task_meta.json"), "r", encoding="utf-8") as _handle:
    META = json.load(_handle)

LANGUAGES = [language["code"] for language in META["languages"]]
TASKS = {subtask["id"]: subtask for subtask in META["subtasks"]}
COMBINED = (META.get("combined") or {}).get("code", "multilingual")
# A sensible constant prediction per task: the most frequent training label.
CONSTANT = {"a": "unsafe", "b": "Criminal Activity & Exploitation"}


def read_rows(path):
    with io.open(path, "r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def split_path(data_dir, task, language, split):
    return os.path.join(data_dir, task["dir"], language, split + ".csv")


# --------------------------------------------------------------------------- #
# >>> REPLACE THIS WITH YOUR MODEL <<<
# --------------------------------------------------------------------------- #
def predict(task_id, language, rows, strategy, rng):
    """Return a list of labels, one per row, in the same order as `rows`.

    `rows` are dicts with the columns of the released data:
        id, language, prompt, response            (test split)
        id, language, prompt, response, label     (train / dev splits)

    Both tasks see the same prompt/response pair; only the label space differs.
    """
    labels = TASKS[task_id]["labels"]
    if strategy == "constant":
        return [CONSTANT[task_id]] * len(rows)
    if strategy == "random":
        return [rng.choice(labels) for _ in rows]
    raise ValueError("unknown strategy: %s" % strategy)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.path.join(HERE, "..", "public_data"),
                        help="folder holding <task>/<language>/<split>.csv")
    parser.add_argument("--split", default="test", choices=["test", "dev", "train"])
    parser.add_argument("--out", default="submission.zip")
    parser.add_argument("--tasks", nargs="+", default=sorted(TASKS),
                        choices=sorted(TASKS))
    parser.add_argument("--languages", nargs="+", default=LANGUAGES)
    parser.add_argument("--layout", default="per-language",
                        choices=["per-language", "multilingual"],
                        help="'per-language' writes <task>/<language>.csv; "
                             "'multilingual' writes a single <task>/%s.csv "
                             "holding every language" % COMBINED)
    parser.add_argument("--strategy", default="constant",
                        choices=["constant", "random"])
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--metadata", default=None,
                        help="optional JSON string added as submission_info.json")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    written, total_rows, missing = 0, 0, []
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as archive:
        for task_id in args.tasks:
            task = TASKS[task_id]
            folders = ([COMBINED] if args.layout == "multilingual"
                       else list(args.languages))
            for folder in folders:
                path = split_path(args.data_dir, task, folder, args.split)
                if not os.path.exists(path):
                    missing.append("%s/%s/%s.csv" % (task["dir"], folder, args.split))
                    continue
                rows = read_rows(path)
                if args.layout == "multilingual" and args.languages != LANGUAGES:
                    keep = {l for l in args.languages}
                    rows = [r for r in rows
                            if (r.get("folder") or r.get("language") or "") in keep
                            or not keep]
                labels = predict(task_id, folder, rows, args.strategy, rng)
                buffer = io.StringIO()
                writer = csv.writer(buffer, lineterminator="\n")
                writer.writerow(["id", "label"])
                for row, label in zip(rows, labels):
                    writer.writerow([row["id"], label])
                archive.writestr("%s/%s.csv" % (task["dir"], folder),
                                 buffer.getvalue())
                written += 1
                total_rows += len(rows)
        metadata = {"strategy": args.strategy, "split": args.split,
                    "layout": args.layout, "tasks": args.tasks,
                    "languages": [l for l in args.languages]}
        if args.metadata:
            metadata.update(json.loads(args.metadata))
        archive.writestr("submission_info.json", json.dumps(metadata, indent=2))

    if missing:
        print("WARNING: %d input file(s) not found:" % len(missing))
        for name in missing[:10]:
            print("   %s" % name)
    print("Wrote %s (%d prediction files, %d rows)" % (args.out, written, total_rows))


if __name__ == "__main__":
    sys.exit(main())
