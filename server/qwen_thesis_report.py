"""Export Qwen format and VRAM results, and aggregate a blinded semantic review."""

import argparse
import csv
import json
from pathlib import Path
from random import SystemRandom
from shutil import copyfile
from statistics import median


FIELDS = ("target", "retained", "deleted")
FORMAT_FIELDS = (
    "case", "status", "first_trials", "total_trials", "first_extracted_ok",
    "all_extracted_ok", "first_direct_json_ok", "all_direct_json_ok",
    "format_failures_at_token_limit", "format_failures_other", "details",
)
VRAM_FIELDS = (
    "case", "gpu_name", "status", "query_count", "expected_trials", "valid_trials",
    "median_ready_mib", "max_observed_peak_mib", "median_paired_extra_mib",
    "max_paired_extra_mib", "min_vram_samples", "peak_query_id", "peak_trial",
    "model_weights_mib", "kv_cache_total_mib", "details",
)


def write_csv(path, columns, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def direct_json_ok(raw):
    try:
        obj = json.loads(raw)
    except ValueError:
        return False
    return isinstance(obj, dict) and all(
        isinstance(obj.get(field), str) and obj[field].strip() for field in FIELDS
    )


def format_summary(case, output, token_limit):
    row = {"case": case, "status": output["status"], "details": output.get("details", "")}
    if row["status"] != "ok":
        return row
    responses = output["responses"]
    trials = [trial for response in responses for trial in response["trials"]]
    failed = [trial for trial in trials if trial["parse_status"] != "ok"]
    cutoff = sum(trial["finish_reason"] == "length" and trial["output_tokens"] >= token_limit
                 for trial in failed)
    return {
        **row,
        "first_trials": len(responses), "total_trials": len(trials),
        "first_extracted_ok": sum(response["parse_status"] == "ok" for response in responses),
        "all_extracted_ok": len(trials) - len(failed),
        "first_direct_json_ok": sum(direct_json_ok(response["raw_response"]) for response in responses),
        "all_direct_json_ok": sum(direct_json_ok(trial["text"]) for trial in trials),
        "format_failures_at_token_limit": cutoff,
        "format_failures_other": len(failed) - cutoff,
    }


def summarize_vram(case, output, query_ids, repeats, trials):
    expected = {(query, trial) for query in query_ids for trial in range(1, repeats + 1)}
    actual = {(row["infer_vram_query_id"], row["trial"]) for row in trials}
    valid = [row for row in trials if row["status"] == "ok"]
    result = {**output, "case": case, "query_count": len(query_ids),
              "expected_trials": len(expected), "valid_trials": len(valid)}
    if output["status"] != "ok":
        return result
    if actual != expected or len(actual) != len(trials) or len(valid) != len(expected):
        result.update(status="vram_error", details="Missing, duplicate, or invalid NVML trials. See detail CSV.")
    if valid:
        peak = max(valid, key=lambda r: r["infer_vram_peak_mib"])
        result.update(
            median_ready_mib=median(r["infer_vram_ready_mib"] for r in valid),
            max_observed_peak_mib=peak["infer_vram_peak_mib"],
            median_paired_extra_mib=median(r["infer_vram_extra_mib"] for r in valid),
            max_paired_extra_mib=max(r["infer_vram_extra_mib"] for r in valid),
            min_vram_samples=min(r["infer_vram_samples"] for r in valid),
            peak_query_id=peak["infer_vram_query_id"], peak_trial=peak["trial"],
        )
    return result


def build_report(run, payload, images_dir, repeats):
    from PIL import Image

    query_ids = [query["query_id"] for query in payload["queries"]]
    formats, memory, measurements, candidates = [], [], [], []
    for case, output in payload["cases"].items():
        formats.append(format_summary(case, output, payload["benchmark"]["max_new_tokens"]))
        trials = [
            {**row, "case": case, "status": "vram_error" if row.get("infer_vram_error")
             or row.get("infer_vram_samples", 0) < 2 else "ok"}
            for row in output.get("vram_trials", [])
        ]
        measurements.extend(trials)
        memory.append(summarize_vram(case, output, query_ids, repeats, trials))
        candidates.extend((case, response) for response in output["responses"] if output["status"] == "ok")

    write_csv(run / "table_4_8_format.csv", FORMAT_FIELDS, formats)
    write_csv(run / "table_4_10_qwen_vram_multi.csv", VRAM_FIELDS, memory)
    write_csv(run / "qwen_vram_query_trials.csv",
              ("case", "infer_vram_query_id", "trial", "status", "infer_vram_ready_mib",
               "infer_vram_peak_mib", "infer_vram_extra_mib", "infer_vram_samples",
               "infer_vram_output_tokens", "infer_vram_error"), measurements)

    judge = run / "judge"
    assets = judge / "images"
    assets.mkdir(parents=True, exist_ok=True)
    queries = {}
    for query in payload["queries"]:
        query_id = query["query_id"]
        entry = {"query_text": query["query_text"]}
        for source, role in ((run / query["prepared_image"], "reference"),
                             (images_dir / query["target_image"], "target")):
            with Image.open(source) as image:
                filename = f"{query_id}-{role}.{image.format.lower()}"
            copyfile(source, assets / filename)
            entry[f"{role}_image"] = f"images/{filename}"
        queries[query_id] = entry

    SystemRandom().shuffle(candidates)
    samples, key = [], {}
    for index, (case, response) in enumerate(candidates, 1):
        sample_id = f"S{index:03d}"
        query_id = response["query_id"]
        samples.append({"sample_id": sample_id, "query_id": query_id,
                        "raw_response": response["raw_response"]})
        key[sample_id] = {"case": case, "query_id": query_id}
    write_json(judge / "input.json", {"queries": queries, "samples": samples})
    write_json(run / "judge_case_key.json", key)
    print("Bảng 4.8 định dạng:", run / "table_4_8_format.csv")
    print("Bảng 4.10 nhiều truy vấn:", run / "table_4_10_qwen_vram_multi.csv")
    print("Dữ liệu chấm ẩn tên cấu hình:", judge / "input.json")
    return all(row["status"] == "ok" for row in memory)


def aggregate_scores(run, scores_path):
    key = json.loads((run / "judge_case_key.json").read_text(encoding="utf-8"))
    scores = json.loads(scores_path.read_text(encoding="utf-8-sig"))
    if not isinstance(scores, list) or not key or any(not isinstance(score, dict) for score in scores):
        raise ValueError("Expected a JSON array of judge score objects and a nonempty case key.")
    ids = [score.get("sample_id") for score in scores]
    if any(not isinstance(sample_id, str) for sample_id in ids) or set(ids) != set(key) or len(ids) != len(key):
        raise ValueError("Scores must contain each blinded sample ID exactly once.")

    by_case = {}
    for score in scores:
        sample_id = score["sample_id"]
        for field in FIELDS:
            value = score.get(field)
            if type(value) is not int or not 0 <= value <= 2:
                raise ValueError(f"{sample_id}: {field} must be an integer from 0 to 2.")
        if not isinstance(score.get("reason"), str) or not score["reason"].strip():
            raise ValueError(f"{sample_id}: reason is required.")
        by_case.setdefault(key[sample_id]["case"], []).append(score)

    with (run / "table_4_8_format.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        group = by_case.get(row["case"], [])
        if not group:
            continue
        totals = {field: sum(score[field] for score in group) for field in FIELDS}
        row.update(totals, scored_queries=len(group), max_per_field=2 * len(group),
                   semantic_total=sum(totals.values()), max_semantic_total=6 * len(group))
    path = run / "table_4_8_qwen_evaluation.csv"
    write_csv(path, (*FORMAT_FIELDS, "scored_queries", *FIELDS, "max_per_field", "semantic_total",
                     "max_semantic_total"), rows)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    try:
        aggregate_scores(args.run_dir, args.scores)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Judge scores: {error}\n")
