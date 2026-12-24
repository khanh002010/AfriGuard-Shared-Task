"""
AfriGuard shared task -- shared evaluation library.

Pure standard library (no numpy / pandas / scikit-learn) so that the scoring
program runs in any Docker image without extra dependencies.

The same file is shipped in `starting_kit/` so that participants can reproduce
the official numbers locally, bit for bit.
"""

import csv
import io
import json
import os
import re
import unicodedata

MISSING = "__missing__"       # sentinel used when a participant gave no prediction
UNPARSED = "__unparsed__"     # sentinel used when a row could not be read

# Column names accepted for the identifier and for the predicted label.
ID_ALIASES = ("id", "ids", "example_id", "instance_id", "uid", "index", "idx")
LABEL_ALIASES = ("label", "labels", "prediction", "predictions", "pred", "preds",
                 "y_pred", "class", "category", "output", "answer")

# File extensions we know how to read, in the order we prefer them.
EXTENSIONS = (".csv", ".tsv", ".txt", ".jsonl", ".json")


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #
def normalize_key(value):
    """Aggressively normalise a label so that cosmetic differences do not cost
    a participant points: case, accents, punctuation, '&' vs 'and', and
    separator characters are all ignored."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value)).strip().lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def normalize_id(value):
    """Identifiers are compared as strings, tolerant of stray whitespace, a BOM,
    surrounding quotes, and a trailing '.0' from spreadsheet round-trips."""
    if value is None:
        return ""
    text = str(value).replace("﻿", "").strip().strip('"').strip("'").strip()
    if re.fullmatch(r"-?\d+\.0", text):
        text = text[:-2]
    return text


def build_label_lookup(labels):
    """Map every acceptable spelling of a label onto its canonical form.

    Accepted: the canonical string, its normalised form, and the 1-based index
    ('1' .. '10'). A 0-based index is accepted only when it cannot be confused
    with a 1-based one.
    """
    lookup = {}
    for position, label in enumerate(labels):
        lookup.setdefault(normalize_key(label), label)
        lookup.setdefault(normalize_key(str(position + 1)), label)
    for position, label in enumerate(labels):
        key = normalize_key(str(position))
        if key not in lookup:
            lookup[key] = label
    return lookup


def canonicalize(raw_label, lookup):
    """Return (canonical_label, was_recognised)."""
    key = normalize_key(raw_label)
    if key in lookup:
        return lookup[key], True
    return (str(raw_label) if str(raw_label).strip() else UNPARSED), False


# --------------------------------------------------------------------------- #
# Metrics -- re-implementations of scikit-learn's behaviour
# --------------------------------------------------------------------------- #
def confusion_counts(y_true, y_pred):
    """Return (support, true_positive, predicted) counters keyed by label."""
    support, true_positive, predicted = {}, {}, {}
    for gold, pred in zip(y_true, y_pred):
        support[gold] = support.get(gold, 0) + 1
        predicted[pred] = predicted.get(pred, 0) + 1
        if gold == pred:
            true_positive[gold] = true_positive.get(gold, 0) + 1
    return support, true_positive, predicted


def per_class_f1(y_true, y_pred):
    """F1 for every label appearing in y_true or y_pred (zero_division=0),
    matching sklearn.metrics.f1_score(..., average=None)."""
    support, true_positive, predicted = confusion_counts(y_true, y_pred)
    scores = {}
    for label in set(support) | set(predicted):
        tp = true_positive.get(label, 0)
        n_pred = predicted.get(label, 0)
        n_gold = support.get(label, 0)
        precision = tp / n_pred if n_pred else 0.0
        recall = tp / n_gold if n_gold else 0.0
        denominator = precision + recall
        scores[label] = (2 * precision * recall / denominator) if denominator else 0.0
    return scores, support


def weighted_f1(y_true, y_pred):
    """sklearn.metrics.f1_score(y_true, y_pred, average='weighted', zero_division=0)."""
    if not y_true:
        return 0.0
    scores, support = per_class_f1(y_true, y_pred)
    total = sum(support.values())
    if not total:
        return 0.0
    return sum(scores[label] * count for label, count in support.items()) / total


def macro_f1(y_true, y_pred):
    """sklearn.metrics.f1_score(y_true, y_pred, average='macro', zero_division=0)."""
    if not y_true:
        return 0.0
    scores, _support = per_class_f1(y_true, y_pred)
    return sum(scores.values()) / len(scores) if scores else 0.0


def accuracy(y_true, y_pred):
    if not y_true:
        return 0.0
    hits = sum(1 for gold, pred in zip(y_true, y_pred) if gold == pred)
    return hits / len(y_true)


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def _sniff_delimiter(sample, path):
    if path.lower().endswith(".tsv"):
        return "\t"
    if path.lower().endswith(".csv"):
        return ","
    lines = sample.splitlines()
    first_line = lines[0] if lines else ""
    counts = {d: first_line.count(d) for d in ("\t", ",", ";", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] else "\t"


def _parse_delimited(text, delimiter):
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    return [row for row in rows if any(str(cell).strip() for cell in row)]


def _read_text(path):
    with io.open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        return handle.read()


def _read_json_like(path, text, name):
    """Read .json / .jsonl predictions. Returns (mapping, warnings)."""
    warnings = []
    mapping = {}
    records = []
    stripped = text.strip()

    if path.lower().endswith(".json") and stripped.startswith(("{", "[")):
        try:
            payload = json.loads(stripped)
        except ValueError as error:
            return mapping, ["'%s' is not valid JSON (%s)." % (name, error)]
        if isinstance(payload, dict):
            container = None
            for container_key in ("predictions", "preds", "results", "data"):
                value = payload.get(container_key)
                if isinstance(value, list):
                    container = value
                    break
            if container is None:
                # Plain {"id": "label", ...} mapping.
                for key, value in payload.items():
                    mapping.setdefault(normalize_id(key), value)
                return mapping, warnings
            records = container
        else:
            records = payload
    else:
        for line_number, line in enumerate(stripped.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                warnings.append("'%s' line %d is not valid JSON; skipped."
                                % (name, line_number))

    for record in records:
        if not isinstance(record, dict):
            continue
        lowered = {str(k).strip().lower(): v for k, v in record.items()}
        id_key = next((k for k in ID_ALIASES if k in lowered), None)
        label_key = next((k for k in LABEL_ALIASES if k in lowered), None)
        if id_key is None or label_key is None:
            continue
        key = normalize_id(lowered[id_key])
        if key in mapping:
            warnings.append("'%s' contains duplicate id '%s'; the first is kept."
                            % (name, key))
            continue
        mapping[key] = lowered[label_key]

    if not mapping:
        warnings.append("'%s' yielded no (id, label) pairs." % name)
    return mapping, warnings


def read_id_label_file(path):
    """Read a two-column (id, label) file in CSV / TSV / JSON / JSONL form.

    Returns (mapping, warnings). Mapping is {normalised id: raw label}.
    Duplicated identifiers keep the FIRST occurrence and raise a warning.
    """
    warnings = []
    mapping = {}
    text = _read_text(path)
    name = os.path.basename(path)

    if not text.strip():
        return mapping, ["'%s' is empty." % name]

    if path.lower().endswith((".json", ".jsonl")):
        return _read_json_like(path, text, name)

    delimiter = _sniff_delimiter(text, path)
    rows = _parse_delimited(text, delimiter)
    if rows and max(len(row) for row in rows) < 2:
        # The extension lied -- e.g. a comma-separated file saved as .tsv.
        # Retry with whichever delimiter actually splits the file.
        best = delimiter
        for alternative in ("\t", ",", ";", "|"):
            if alternative == delimiter:
                continue
            attempt = _parse_delimited(text, alternative)
            if attempt and max(len(row) for row in attempt) >= 2:
                rows, best = attempt, alternative
                break
        if best != delimiter:
            warnings.append("'%s' is not %s-separated; read it as %s-separated."
                            % (name, "tab" if delimiter == "\t" else "comma",
                               "tab" if best == "\t" else "comma"))
    if not rows:
        return mapping, ["'%s' has no usable rows." % name]

    header = [normalize_key(cell) for cell in rows[0]]
    id_index = next((i for i, cell in enumerate(header) if cell in ID_ALIASES), None)
    label_index = next((i for i, cell in enumerate(header) if cell in LABEL_ALIASES), None)

    if id_index is not None and label_index is not None:
        body = rows[1:]
    elif id_index is not None:
        # An 'id' column but nothing that looks like a label. With exactly two
        # columns the other one can only be the label; with more, guessing would
        # silently score the `prompt` or `response` column of a data file.
        if len(rows[0]) == 2:
            label_index = 1 - id_index
            body = rows[1:]
            warnings.append("'%s' has no recognised label column; using '%s'."
                            % (name, rows[0][label_index]))
        else:
            return mapping, [
                "'%s' has an 'id' column but no 'label' column (found: %s). "
                "A prediction file needs exactly the columns id and label -- "
                "this looks like a data file rather than predictions."
                % (name, ", ".join(str(c) for c in rows[0][:6]))]
    else:
        # No recognisable header: assume the first column is the id and the last
        # column is the label.
        id_index, label_index = 0, len(rows[0]) - 1
        if label_index == 0:
            return mapping, ["'%s' has a single column; two are required "
                             "(id and label)." % name]
        body = rows
        warnings.append("'%s' has no 'id'/'label' header; using the first column "
                        "as the id and the last as the label." % name)

    for row in body:
        if len(row) <= max(id_index, label_index):
            continue
        key = normalize_id(row[id_index])
        if not key:
            continue
        if key in mapping:
            warnings.append("'%s' contains duplicate id '%s'; the first is kept."
                            % (name, key))
            continue
        mapping[key] = row[label_index]

    if not mapping:
        warnings.append("'%s' yielded no (id, label) pairs." % name)
    return mapping, warnings


# --------------------------------------------------------------------------- #
# Locating a participant's prediction file
# --------------------------------------------------------------------------- #
def index_submission(root):
    """Index every file in the submission by its lower-cased relative path and
    by its bare file name, so predictions are found wherever they sit inside
    the archive (including under a stray wrapper folder)."""
    by_relpath, by_name = {}, {}
    for directory, _subdirs, files in os.walk(root):
        for filename in files:
            absolute = os.path.join(directory, filename)
            relative = os.path.relpath(absolute, root).replace("\\", "/").lower()
            by_relpath[relative] = absolute
            by_name.setdefault(filename.lower(), []).append(absolute)
    return by_relpath, by_name


# Inside a `<task>/<language>/` folder we prefer these file names, in order.
PREFERRED_STEMS = ("sample_submission", "submission", "predictions", "prediction",
                   "preds", "pred", "labels", "label", "output", "results", "result")

# Never read these as predictions: they are the released data splits, and
# test.csv in particular has no label column at all.
EXCLUDED_STEMS = ("train", "dev", "validation", "valid", "test", "readme")


def subtask_aliases(subtask):
    names = [subtask["dir"], subtask["id"]]
    names += [str(a).lower() for a in subtask.get("aliases", [])]
    return _dedupe(names)


def language_aliases(language):
    names = [language["code"]]
    if language.get("key"):
        names.append(language["key"])
    names += [str(a).lower() for a in language.get("aliases", [])]
    return _dedupe(names)


def _dedupe(values):
    seen, ordered = set(), []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def candidate_names(subtask, language):
    """Every file stem accepted for one (subtask, language) pair."""
    stems = []
    for task_alias in subtask_aliases(subtask):
        for language_alias in language_aliases(language):
            stems.append("%s/%s" % (task_alias, language_alias))
            stems.append("%s_%s" % (task_alias, language_alias))
            stems.append("%s_%s" % (language_alias, task_alias))
    return _dedupe(stems)


def candidate_folders(subtask, language):
    """Accepted `<task>/<language>/` folder prefixes, for submissions that keep
    the layout of the released data."""
    folders = []
    for task_alias in subtask_aliases(subtask):
        for language_alias in language_aliases(language):
            folders.append("%s/%s/" % (task_alias, language_alias))
    return _dedupe(folders)


def _pick_from_folder(by_relpath, prefix):
    """Choose the prediction file inside a `<task>/<language>/` folder."""
    matches = []
    for relative, absolute in sorted(by_relpath.items()):
        if not (relative.startswith(prefix) or ("/" + prefix) in relative):
            continue
        tail = relative.rsplit(prefix, 1)[-1]
        if "/" in tail:
            continue
        stem, extension = os.path.splitext(tail)
        if extension not in EXTENSIONS or stem in EXCLUDED_STEMS:
            continue
        matches.append((stem, absolute))
    if not matches:
        return None
    for preferred in PREFERRED_STEMS:
        for stem, absolute in matches:
            if stem == preferred:
                return absolute
    return matches[0][1] if len(matches) == 1 else matches[0][1]


def find_prediction_file(by_relpath, by_name, subtask, language):
    """Return the absolute path of the prediction file, or None.

    Accepted layouts, in order of preference:
        task_a_safety/amharic.csv                 (canonical)
        task_a_safety/amharic/sample_submission.csv   (mirrors the released data)
        task_a_safety_amharic.csv / amharic_task_a_safety.csv
        any of the above nested under a wrapper folder
    plus the aliases `subtask_a`, `task_a`, `a` and the language codes
    `amh` / `am`.
    """
    stems = candidate_names(subtask, language)
    # 1. exact relative path match (most specific first)
    for stem in stems:
        for extension in EXTENSIONS:
            target = stem + extension
            if target in by_relpath:
                return by_relpath[target]
    # 2. a <task>/<language>/ folder holding the prediction file
    for prefix in candidate_folders(subtask, language):
        found = _pick_from_folder(by_relpath, prefix)
        if found:
            return found
    # 3. same path nested under one or more wrapper directories
    for stem in stems:
        for extension in EXTENSIONS:
            suffix = "/" + stem + extension
            for relative, absolute in sorted(by_relpath.items()):
                if relative.endswith(suffix):
                    return absolute
    # 4. bare file name match, but only when it is unambiguous
    for stem in stems:
        if "/" not in stem:
            continue
        bare = stem.split("/")[-1]
        for extension in EXTENSIONS:
            matches = by_name.get(bare + extension, [])
            scoped = []
            for match in matches:
                path = match.replace("\\", "/").lower()
                for task_alias in subtask_aliases(subtask):
                    if ("/%s/" % task_alias) in path:
                        scoped.append(match)
                        break
            if len(scoped) == 1:
                return scoped[0]
    return None


# --------------------------------------------------------------------------- #
# Evaluation of one (subtask, language) pair
# --------------------------------------------------------------------------- #
def evaluate_language(gold_map, prediction_path, labels):
    """Score one language from a prediction FILE. `gold_map` is {id: gold label}."""
    if prediction_path is None:
        return evaluate_predictions(gold_map, None, labels)
    predictions, warnings = read_id_label_file(prediction_path)
    return evaluate_predictions(gold_map, predictions, labels,
                                extra_warnings=warnings)


def evaluate_predictions(gold_map, predictions, labels, extra_warnings=None,
                         source="per-language file"):
    """Score one language from an already-parsed {id: label} mapping.

    `predictions` is None when the participant submitted nothing for this
    language. `source` records where the predictions came from, so the report
    can say whether a language was read from its own file or split out of a
    combined multilingual file.
    """
    lookup = build_label_lookup(labels)
    result = {
        "submitted": predictions is not None,
        "source": source if predictions is not None else None,
        "n_gold": len(gold_map),
        "n_predicted": 0,
        "n_matched": 0,
        "n_missing": len(gold_map),
        "n_unknown_label": 0,
        "n_extra_ids": 0,
        "coverage": 0.0,
        "weighted_f1": 0.0,
        "macro_f1": 0.0,
        "accuracy": 0.0,
        "warnings": [],
        "unknown_examples": [],
    }
    if extra_warnings:
        result["warnings"].extend(extra_warnings)
    if not gold_map:
        result["warnings"].append("No reference data found for this language.")
        return result
    if predictions is None:
        return result

    result["n_predicted"] = len(predictions)

    y_true, y_pred = [], []
    unknown_examples = []
    for example_id, gold_label in gold_map.items():
        y_true.append(gold_label)
        if example_id in predictions:
            canonical, recognised = canonicalize(predictions[example_id], lookup)
            if not recognised:
                result["n_unknown_label"] += 1
                if len(unknown_examples) < 5:
                    unknown_examples.append(str(predictions[example_id])[:60])
            y_pred.append(canonical)
            result["n_matched"] += 1
        else:
            y_pred.append(MISSING)

    result["n_missing"] = result["n_gold"] - result["n_matched"]
    result["n_extra_ids"] = max(0, len(predictions) - result["n_matched"])
    result["coverage"] = result["n_matched"] / result["n_gold"]
    result["weighted_f1"] = weighted_f1(y_true, y_pred)
    result["macro_f1"] = macro_f1(y_true, y_pred)
    result["accuracy"] = accuracy(y_true, y_pred)
    result["unknown_examples"] = unknown_examples

    if result["n_missing"]:
        result["warnings"].append(
            "%d of %d test items have no prediction; they are counted as errors."
            % (result["n_missing"], result["n_gold"]))
    if result["n_unknown_label"]:
        result["warnings"].append(
            "%d predictions use a label outside the official label set; they are "
            "counted as errors. Examples: %s"
            % (result["n_unknown_label"], ", ".join(unknown_examples) or "n/a"))
    if result["n_extra_ids"]:
        result["warnings"].append(
            "%d predicted ids are not in the test set; they are ignored."
            % result["n_extra_ids"])
    return result


def load_gold(reference_dir, subtask, language):
    """Load the gold file for one (subtask, language) pair, if present."""
    for extension in EXTENSIONS:
        path = os.path.join(reference_dir, subtask["dir"], language["code"] + extension)
        if os.path.exists(path):
            mapping, _warnings = read_id_label_file(path)
            return mapping
    return {}


def load_combined_submission(by_relpath, by_name, subtask, combined):
    """Find and read a combined (multilingual) prediction file for one task.

    Returns (mapping, warnings, path). The mapping is {id: label} covering
    every language; the caller slices it per language using that language's
    gold ids, which is safe because ids are unique across languages.
    """
    if not combined:
        return None, [], None
    path = find_prediction_file(by_relpath, by_name, subtask, combined)
    if path is None:
        return None, [], None
    mapping, warnings = read_id_label_file(path)
    return mapping, warnings, path


def slice_for_language(combined_map, gold_map):
    """The combined predictions restricted to one language's gold ids."""
    if not combined_map:
        return None
    sliced = {key: combined_map[key] for key in gold_map if key in combined_map}
    return sliced if sliced else None


def load_task_meta(reference_dir):
    """Load `task_meta.json` from the reference data."""
    path = os.path.join(reference_dir, "task_meta.json")
    with io.open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
