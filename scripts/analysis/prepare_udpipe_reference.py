"""Validate and import cached UDPipe 2 predictions; no network or training."""

from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics


ROOT = Path(__file__).resolve().parents[2]
MODEL = "italian-isdt-ud-2.15-241121"
MODELS = ("bert", "electra", "geppetto")
SEEDS = (42, 123, 456)
METRICS = (
    "upos_accuracy", "upos_macro_f1_all", "upos_macro_f1_present",
    "feats_exact_accuracy", "feats_macro_f1_all", "feats_macro_f1_present",
    "joint_accuracy",
)
PREDICTION_FIELDS = (
    "sentence_index", "sent_id", "word_index", "word", "true_label",
    "predicted_label", "correct", "true_feats", "predicted_feats",
    "feats_correct", "joint_correct",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def parse_feats(value):
    if value in (None, "", "_"):
        return {}
    result = {}
    for item in value.split("|"):
        key, separator, values = item.partition("=")
        if not separator or not key or not values or key in result:
            raise ValueError(f"Invalid FEATS: {value!r}")
        result[key] = ",".join(sorted(values.split(",")))
    return result


def feats_text(values):
    return "|".join(f"{key}={value}" for key, value in sorted(values.items())) or "_"


def load_gold():
    from pyarrow.parquet import read_table

    manifest_path = ROOT / "data/prepared/manifest.json"
    prepared_path = ROOT / "data/prepared/test.jsonl"
    parquet_path = ROOT / "data/hf-parquet/test.parquet"
    joint_path = ROOT / "outputs/upos_feats_trainer_v1/experiment.json"
    manifest, joint = read_json(manifest_path), read_json(joint_path)
    config = joint.get("configuration", joint)
    if manifest["dataset"]["ud_version"] != "2.15":
        raise ValueError("The reference requires the IA UD 2.15 corpus")
    if sha256(prepared_path) != manifest["splits"]["test"]["sha256"]:
        raise ValueError("Prepared IA test data checksum mismatch")
    if sha256(parquet_path) != manifest["dataset"]["parquet_sha256"]["test"]:
        raise ValueError("IA test Parquet checksum mismatch")
    prepared = [json.loads(line) for line in prepared_path.read_text(encoding="utf-8").splitlines()]
    original = read_table(parquet_path, columns=["tokens", "upos", "feats"]).to_pylist()
    sentences, words, morphology = [], [], []
    for sentence_index, (saved, source) in enumerate(zip(prepared, original, strict=True)):
        if saved["tokens"] != source["tokens"] or saved["upos"] != source["upos"]:
            raise ValueError(f"IA Parquet/prepared gold mismatch: sentence {sentence_index}")
        values = [parse_feats(value) for value in source["feats"]]
        morphology.append(values)
        sentence = []
        for word_index, (word, tag, feats) in enumerate(zip(saved["tokens"], saved["upos"], values, strict=True)):
            row = dict(sentence_index=sentence_index, sent_id=saved["sent_id"],
                       word_index=word_index, word=word, true_label=tag, true_feats=feats)
            sentence.append(row)
            words.append(row)
        sentences.append(sentence)
    if len(sentences) != 482 or len(words) != 10417:
        raise ValueError("Unexpected IA test size; expected 482 sentences and 10417 words")
    morphology_config = config["morphology"]
    encoded = json.dumps(morphology, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != morphology_config["annotation_sha256"]["test"]:
        raise ValueError("IA FEATS annotation checksum mismatch")
    head_labels = morphology_config["head_labels"]
    pairs = {f"{key}={value}" for key, labels in head_labels.items() for value in labels if value != "<NONE>"}
    if len(head_labels) != 14 or len(pairs) != 40 or len(manifest["labels"]) != 17:
        raise ValueError("Unexpected IA UPOS/FEATS label inventory")
    hashes = {str(path.relative_to(ROOT)): sha256(path)
              for path in (manifest_path, prepared_path, parquet_path, joint_path)}
    return sentences, words, manifest["labels"], pairs, manifest, head_labels, hashes


def verify_ia_runs(gold):
    hashes = {}
    upos_runs, feats_runs = 0, 0
    stages = (("upos_trainer_v1", ("original", "lowercase")),
              ("upos_feats_trainer_v1", ("original",)))
    for stage, variants in stages:
        for model in MODELS:
            for variant in variants:
                for seed in SEEDS:
                    path = ROOT / "outputs" / stage / model / variant / f"seed_{seed}" / "predictions.csv"
                    for expected, actual in zip(gold, read_csv(path), strict=True):
                        identity = (int(actual["sentence_index"]), int(actual["word_index"]),
                                    actual["sent_id"], actual["word"], actual["true_label"])
                        required = tuple(expected[key] for key in
                                         ("sentence_index", "word_index", "sent_id", "word", "true_label"))
                        if identity != required:
                            raise ValueError(f"IA run gold alignment mismatch: {path}, {identity[:2]}")
                        if stage == "upos_feats_trainer_v1" and parse_feats(actual["true_feats"]) != expected["true_feats"]:
                            raise ValueError(f"IA run FEATS gold mismatch: {path}, {identity[:2]}")
                    hashes[str(path.relative_to(ROOT))] = sha256(path)
                    upos_runs += 1
                    feats_runs += stage == "upos_feats_trainer_v1"
    return hashes, upos_runs, feats_runs


def conllu_sentences(text):
    sentences, current = [], []
    for line in text.splitlines() + [""]:
        if not line:
            if current:
                sentences.append(current)
                current = []
            continue
        if line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 10 or fields[0] != str(len(current) + 1):
            raise ValueError("Cached CoNLL-U must contain consecutive integer word IDs")
        current.append(fields)
    return sentences


def verify_reference(source, sentences, gold, tags):
    info = read_json(source / "reference_info.json")
    old_evaluation = read_json(source / "morphology_evaluation.json")
    if (info["model"] != MODEL or info["gold_annotations_sent"] is not False
            or info["parser_requested"] is not False or info["evaluated_words"] != len(gold)):
        raise ValueError("Cached model identity or gold-input protocol differs")
    used_files = {"reference_info.json", "morphology_evaluation.json", "predictions.csv"}
    response_words, next_sentence = [], 0
    for request in sorted(info["requests"], key=lambda item: item["start_sentence"]):
        if request["start_sentence"] != next_sentence:
            raise ValueError("Cached request batches are incomplete or reordered")
        files = [source / request["input_file"], source / request["response_file"]]
        response_conllu = files[1].with_suffix(".conllu")
        for path in (*files, response_conllu):
            if path.resolve().parent != source:
                raise ValueError("A cached filename escapes the source directory")
            used_files.add(path.name)
        inputs = conllu_sentences(files[0].read_text(encoding="utf-8"))
        response = read_json(files[1])
        if response["model"] != MODEL:
            raise ValueError("Cached response uses a different UDPipe model")
        if response["result"].splitlines() != response_conllu.read_text(encoding="utf-8").splitlines():
            raise ValueError("Cached JSON/CoNLL-U responses differ")
        outputs = conllu_sentences(response["result"])
        if len(inputs) != request["sentences"] or len(outputs) != len(inputs):
            raise ValueError("Cached request/response sentence counts differ")
        for offset, (input_words, output_words) in enumerate(zip(inputs, outputs, strict=True)):
            expected = sentences[next_sentence + offset]
            for original, predicted, actual in zip(input_words, output_words, expected, strict=True):
                if original[1] != actual["word"] or predicted[1] != actual["word"]:
                    raise ValueError("Cached UDPipe FORM or sentence alignment differs from IA gold")
                if any(value != "_" for value in original[2:]):
                    raise ValueError("Gold annotations were included in cached UDPipe input")
                response_words.append((predicted[3], parse_feats(predicted[5])))
        next_sentence += len(inputs)
    if next_sentence != len(sentences):
        raise ValueError("Cached requests do not cover the IA test")
    rows = []
    for expected, cached, predicted in zip(gold, read_csv(source / "predictions.csv"), response_words, strict=True):
        if (int(cached["sentence_index"]), int(cached["word_index"]), cached["word"], cached["true_label"]) != (
                expected["sentence_index"], expected["word_index"], expected["word"], expected["true_label"]):
            raise ValueError("Cached reference CSV gold differs from IA gold")
        if parse_feats(cached["true_feats"]) != expected["true_feats"]:
            raise ValueError("Cached reference CSV FEATS gold differs from IA gold")
        if cached["predicted_label"] not in tags or (cached["predicted_label"], parse_feats(cached["predicted_feats"])) != predicted:
            raise ValueError("Cached reference CSV predictions differ from UDPipe responses")
        correct = expected["true_label"] == predicted[0]
        feats_correct = expected["true_feats"] == predicted[1]
        rows.append({**expected, "true_feats": feats_text(expected["true_feats"]),
                     "predicted_label": predicted[0], "predicted_feats": feats_text(predicted[1]),
                     "correct": correct, "feats_correct": feats_correct, "joint_correct": correct and feats_correct})
    hashes = {name: sha256(source / name) for name in sorted(used_files)}
    recorded = {Path(name).name: value for name, value in old_evaluation.get("provenance_sha256", {}).items()
                if name.startswith("outputs/references/udpipe_2_15/")}
    for name, digest in hashes.items():
        if name in recorded and digest != recorded[name]:
            raise ValueError(f"Cached source checksum mismatch: {name}")
    return rows, info, old_evaluation["reference"]["metrics"], hashes


def score_row(name, actual, guessed, matches):
    support, predictions, tp = actual[name], guessed[name], matches[name]
    return {"support": support, "tp": tp, "fp": predictions - tp, "fn": support - tp,
            "precision": tp / predictions if predictions else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + predictions) if support + predictions else 0.0}


def evaluate(rows, tags, training_pairs):
    gold_tags = Counter(row["true_label"] for row in rows)
    predicted_tags = Counter(row["predicted_label"] for row in rows)
    correct_tags = Counter(row["true_label"] for row in rows if row["correct"])
    per_tag = [{"tag": tag, **score_row(tag, gold_tags, predicted_tags, correct_tags)} for tag in tags]
    gold_features, predicted_features, correct_features = Counter(), Counter(), Counter()
    for row in rows:
        expected = set(row["true_feats"].split("|")) - {"_"}
        predicted = set(row["predicted_feats"].split("|")) - {"_"}
        gold_features.update(expected)
        predicted_features.update(predicted)
        correct_features.update(expected & predicted)
    pairs = sorted(training_pairs | set(gold_features) | set(predicted_features))
    per_feature = [{"feature": pair, **score_row(pair, gold_features, predicted_features, correct_features)} for pair in pairs]
    metrics = {
        "upos_accuracy": sum(row["correct"] for row in rows) / len(rows),
        "upos_macro_f1_all": statistics.mean(row["f1"] for row in per_tag),
        "upos_macro_f1_present": statistics.mean(row["f1"] for row in per_tag if row["support"]),
        "feats_exact_accuracy": sum(row["feats_correct"] for row in rows) / len(rows),
        "feats_macro_f1_all": statistics.mean(row["f1"] for row in per_feature),
        "feats_macro_f1_present": statistics.mean(row["f1"] for row in per_feature if row["support"]),
        "joint_accuracy": sum(row["joint_correct"] for row in rows) / len(rows),
    }
    counts = {"upos_errors": sum(not row["correct"] for row in rows),
              "feats_exact_errors": sum(not row["feats_correct"] for row in rows),
              "joint_errors": sum(not row["joint_correct"] for row in rows),
              "feature_pairs_all": len(pairs), "feature_pairs_present": len(gold_features)}
    return metrics, counts, per_tag, per_feature


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory containing the original UDPipe reference cache")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/references/udpipe_2_15")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.out.resolve()
    if output == source or source in output.parents:
        parser.error("The output must not overwrite the source cache")
    try:
        sentences, gold, tags, pairs, manifest, head_labels, gold_hashes = load_gold()
        run_hashes, upos_runs, feats_runs = verify_ia_runs(gold)
        rows, info, cached_metrics, source_hashes = verify_reference(source, sentences, gold, set(tags))
        metrics, counts, per_tag, per_feature = evaluate(rows, tags, pairs)
        for name in METRICS:
            if not 0 <= metrics[name] <= 1 or not math.isclose(metrics[name], cached_metrics[name], abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"Recomputed IA metric differs from cached UDPipe reference: {name}")
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.error(str(error))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "predictions.csv", rows, PREDICTION_FIELDS)
    write_csv(output / "per_tag_metrics.csv", per_tag, tuple(per_tag[0]))
    write_csv(output / "per_feature_metrics.csv", per_feature, tuple(per_feature[0]))
    shutil.copyfile(source / "reference_info.json", output / "reference_info.json")
    write_json(output / "evaluation.json", {"schema": "udpipe_ia_evaluation_v1", "model": MODEL,
               "sentences": len(sentences), "words": len(rows), "runs": 1, **metrics, "counts": counts})
    write_json(output / "provenance.json", {
        "schema": "udpipe_ia_reference_provenance_v1", "system": "UDPipe 2", "model": MODEL,
        "dataset": manifest["dataset"], "sentences": len(sentences), "words": len(rows),
        "input": {"gold_words": True, "gold_sentence_boundaries": True,
                  "gold_annotations_sent": False, "parser_requested": False},
        "source_cache": str(source), "source_endpoint": info.get("endpoint"),
        "source_retrieved_utc": info.get("retrieved_utc"), "network_used": False,
        "source_file_sha256": source_hashes, "ia_gold_sha256": gold_hashes,
        "ia_prediction_sha256": run_hashes, "preparation_script_sha256": sha256(Path(__file__)),
        "checks": {"gold_words_upos_all_27_runs": upos_runs == 27,
                   "gold_feats_all_9_joint_runs": feats_runs == 9,
                   "cached_inputs_contain_no_gold_annotations": True,
                   "responses_and_prediction_csv_match": True,
                   "recomputed_metrics_match_cached_reference": True,
                   "original_encoded_request_hashes_verified": False},
        "label_inventories": {"upos": tags, "feats": head_labels},
        "metric_conventions": {"units": "fractions", "feats_none_excluded_from_f1": True,
                               "gold_oov_pairs_retained": True, "xpos_excluded": True,
                               "joint": "UPOS and complete FEATS dictionary both correct"},
    })
    print(f"Verified {len(sentences)} sentences, {len(rows)} words, {upos_runs} IA runs ({feats_runs} with FEATS)")
    print(json.dumps(metrics, indent=2))
    print(f"Saved reference: {output}")


if __name__ == "__main__":
    main()
