"""
AfriGuard starting kit -- score a submission locally.

Runs the official metric (`afriguard_eval.py`, the same file the Codabench
scoring program uses) so you can iterate on the published dev split without
spending a submission.

Examples
--------
# score dev predictions against the dev labels that ship with the data
python score_local.py --submission dev_predictions.zip \\
                      --data-dir ../public_data --split dev

# or score against a reference folder in the organiser layout
python score_local.py --submission my_submission.zip \\
                      --reference-dir ../test_phase/reference_data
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


def load_meta(reference_dir):
    if reference_dir and os.path.exists(os.path.join(reference_dir,
                                                     "task_meta.json")):
        return ev.load_task_meta(reference_dir)
    with io.open(os.path.join(HERE, "task_meta.json"), "r",
                 encoding="utf-8") as handle:
        return json.load(handle)


def gold_from_data_dir(data_dir, subtask, language, split):
    """Build {id: label} from a released split that carries a label column."""
    path = os.path.join(data_dir, subtask["dir"], language["code"], split + ".csv")
    if not os.path.exists(path):
        return {}
    with io.open(path, "r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "label" not in rows[0]:
        return {}
    return {ev.normalize_id(row["id"]): (row["label"] or "").strip()
            for row in rows}


def materialise(submission):
    """Return (directory, cleanup_path). Accepts a zip or a folder."""
    if os.path.isdir(submission):
        return submission, None
    workdir = tempfile.mkdtemp(prefix="afriguard_sub_")
    with zipfile.ZipFile(submission) as archive:
        archive.extractall(workdir)
    return workdir, workdir


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submission", required=True,
                        help="submission .zip or an unpacked folder")
    parser.add_argument("--data-dir", default=None,
                        help="released data folder; gold is read from "
                             "<task>/<language>/<split>.csv")
    parser.add_argument("--split", default="dev", choices=["dev", "train"])
    parser.add_argument("--reference-dir", default=None,
                        help="organiser layout: task_meta.json + <task>/<lang>.csv")
    parser.add_argument("--json", dest="json_out", default=None)
    args = parser.parse_args()

    if not args.data_dir and not args.reference_dir:
        parser.error("pass --data-dir (with --split) or --reference-dir")

    meta = load_meta(args.reference_dir)
    root, cleanup = materialise(args.submission)
    try:
        by_relpath, by_name = ev.index_submission(root)
        scores = {}

        source = args.reference_dir or "%s (%s split)" % (args.data_dir, args.split)
        print("Reference : %s" % source)
        print("Submission: %s  (%d files)" % (args.submission, len(by_relpath)))

        for subtask in meta["subtasks"]:
            print("\n" + subtask["title"])
            print("-" * len(subtask["title"]))
            prefix = subtask["score_prefix"]
            values = []
            n_submitted = 0
            combined_map, combined_warnings, combined_path = \
                ev.load_combined_submission(by_relpath, by_name, subtask,
                                            meta.get("combined"))
            if combined_path:
                print("  (combined file found: %d rows, split per language)"
                      % len(combined_map))
                for warning in combined_warnings:
                    print("       ! %s" % warning)
            for language in meta["languages"]:
                if args.reference_dir:
                    gold = ev.load_gold(args.reference_dir, subtask, language)
                else:
                    gold = gold_from_data_dir(args.data_dir, subtask, language,
                                              args.split)
                path = ev.find_prediction_file(by_relpath, by_name, subtask, language)
                if path is not None:
                    outcome = ev.evaluate_language(gold, path, subtask["labels"])
                else:
                    outcome = ev.evaluate_predictions(
                        gold, ev.slice_for_language(combined_map, gold),
                        subtask["labels"], source="combined file")
                values.append(outcome["weighted_f1"])
                n_submitted += 1 if outcome["submitted"] else 0
                scores["%s_%s" % (prefix, language.get("key", language["code"]))] = \
                    round(outcome["weighted_f1"], 6)
                print("  %-9s %-9s weighted-F1 %.4f  coverage %5.1f%%  %s"
                      % (language["code"], language["name"], outcome["weighted_f1"],
                         100.0 * outcome["coverage"],
                         "" if outcome["submitted"] else "(no file found)"))
                for warning in outcome["warnings"]:
                    print("       ! %s" % warning)
            average = sum(values) / float(len(meta["languages"]))
            scores["%s_avg" % prefix] = round(average, 6)
            scores["%s_nlang" % prefix] = n_submitted
            print("  => average weighted F1 over %d languages: %.4f   (%d submitted)"
                  % (len(meta["languages"]), average, n_submitted))

        print("\nLeaderboard keys:")
        print(json.dumps({k: v for k, v in sorted(scores.items())
                          if k.endswith("_avg")}, indent=2))
        if args.json_out:
            with io.open(args.json_out, "w", encoding="utf-8") as handle:
                json.dump(scores, handle, indent=2)
            print("Wrote %s" % args.json_out)
    finally:
        if cleanup:
            shutil.rmtree(cleanup, ignore_errors=True)


if __name__ == "__main__":
    main()
