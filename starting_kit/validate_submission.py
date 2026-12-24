"""
AfriGuard starting kit -- check a submission before you upload it.

No gold labels needed: this compares your archive against the released data and
reports anything that would cost you points on Codabench.

Example
-------
python validate_submission.py --submission my_submission.zip \\
                              --data-dir ../public_data --split test
"""

import argparse
import csv
import io
import json
import os
import shutil
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import afriguard_eval as ev  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

with io.open(os.path.join(HERE, "task_meta.json"), "r", encoding="utf-8") as _handle:
    META = json.load(_handle)


def read_ids(path):
    with io.open(path, "r", encoding="utf-8-sig", newline="") as handle:
        return [(row.get("id") or "").strip() for row in csv.DictReader(handle)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--data-dir", default=os.path.join(HERE, "..", "public_data"),
                        help="released data folder")
    parser.add_argument("--split", default="test", choices=["test", "dev", "train"])
    args = parser.parse_args()

    if os.path.isdir(args.submission):
        root, cleanup = args.submission, None
    else:
        if not zipfile.is_zipfile(args.submission):
            print("FAIL: %s is not a zip archive." % args.submission)
            return 1
        root = tempfile.mkdtemp(prefix="afriguard_val_")
        cleanup = root
        with zipfile.ZipFile(args.submission) as archive:
            archive.extractall(root)

    problems, notes = [], []
    try:
        by_relpath, by_name = ev.index_submission(root)
        print("Archive contains %d files:" % len(by_relpath))
        for relative in sorted(by_relpath)[:40]:
            print("   %s" % relative)
        if len(by_relpath) > 40:
            print("   ... and %d more" % (len(by_relpath) - 40))

        combined_meta = META.get("combined")
        found_any = False
        for subtask in META["subtasks"]:
            lookup = ev.build_label_lookup(subtask["labels"])
            present = []

            combined_map, combined_warnings, combined_path = \
                ev.load_combined_submission(by_relpath, by_name, subtask,
                                            combined_meta)
            if combined_path:
                found_any = True
                print("\n%s: combined file found (%d rows) — it will be split "
                      "per language." % (subtask["short_title"], len(combined_map)))
                for warning in combined_warnings:
                    problems.append("[%s/%s] %s" % (subtask["dir"],
                                                    combined_meta["code"], warning))

            for language in META["languages"]:
                path = ev.find_prediction_file(by_relpath, by_name, subtask, language)
                where = "%s/%s" % (subtask["dir"], language["code"])
                input_path = os.path.join(args.data_dir, subtask["dir"],
                                          language["code"], args.split + ".csv")
                if path is None:
                    if not combined_map or not os.path.exists(input_path):
                        continue
                    expected = {ev.normalize_id(i) for i in read_ids(input_path) if i}
                    predictions = {k: v for k, v in combined_map.items()
                                   if k in expected}
                    if not predictions:
                        continue
                    found_any = True
                    present.append(language["code"] + "*")
                    warnings = []
                else:
                    found_any = True
                    present.append(language["code"])
                    predictions, warnings = ev.read_id_label_file(path)
                for warning in warnings:
                    problems.append("[%s] %s" % (where, warning))

                if os.path.exists(input_path):
                    expected = [ev.normalize_id(i) for i in read_ids(input_path) if i]
                    covered = sum(1 for i in expected if i in predictions)
                    if covered < len(expected):
                        problems.append(
                            "[%s] %d of %d required ids are missing; each counts "
                            "as an error." % (where, len(expected) - covered,
                                              len(expected)))
                    extra = len(predictions) - covered
                    if extra > 0:
                        notes.append("[%s] %d extra ids will be ignored."
                                     % (where, extra))
                else:
                    notes.append("[%s] no %s.csv under --data-dir; id coverage not "
                                 "checked." % (where, args.split))

                bad = [v for v in predictions.values()
                       if ev.normalize_key(v) not in lookup]
                if bad:
                    sample = ", ".join(sorted({str(b)[:40] for b in bad})[:4])
                    problems.append(
                        "[%s] %d predictions use an unknown label (e.g. %s); each "
                        "counts as an error." % (where, len(bad), sample))

            total = len(META["languages"])
            if present:
                covered = {code.rstrip("*") for code in present}
                missing = [l for l in META["languages"] if l["code"] not in covered]
                print("\n%s: %d/%d languages present (%s)"
                      % (subtask["short_title"], len(present), total,
                         ", ".join(present)))
                if any(code.endswith("*") for code in present):
                    print("   * = taken from the combined %s file"
                          % (combined_meta or {}).get("code", "multilingual"))
                if missing:
                    problems.append(
                        "[%s] no file for %s. Ranking averages over all %d "
                        "languages, so each missing language scores 0.000."
                        % (subtask["dir"], ", ".join(l["name"] for l in missing),
                           total))
            else:
                print("\n%s: not submitted." % subtask["short_title"])

        if not found_any:
            first = META["languages"][0]["code"]
            combined_name = (combined_meta or {}).get("code", "multilingual")
            problems.append(
                "No prediction file was recognised. At the TOP level of the zip the "
                "scorer looks for %s (one file per language) or %s (one combined "
                "file)."
                % (", ".join("%s/%s.csv" % (s["dir"], first)
                             for s in META["subtasks"]),
                   ", ".join("%s/%s.csv" % (s["dir"], combined_name)
                             for s in META["subtasks"])))

        print("\n" + "=" * 70)
        if problems:
            print("%d issue(s) found:" % len(problems))
            for item in problems:
                print("  ! %s" % item)
        else:
            print("No issues found.")
        if notes:
            print("\nNotes:")
            for item in notes:
                print("  - %s" % item)
        print("=" * 70)
        return 1 if problems else 0
    finally:
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
