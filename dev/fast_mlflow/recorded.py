"""Verify the committed measurements offline, using only the Python standard library."""

import argparse
import hashlib
import json
from pathlib import Path

from .check import Report, _p95, _require, verify  # noqa: TID252

_HERE = Path(__file__).parent


def _read(name: str) -> Report:
    data = json.loads((_HERE / "results" / f"{name}.json").read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Expected an object for {name}")
    return data


def compare_uploads(result: Report, reference: Report) -> None:
    """Compare original inputs and the complete encoded set, excluding timings and run IDs."""
    for name in ("repetitions", "input_sha256", "labels_bytes", "unique_bytes"):
        if result[name] != reference[name]:
            raise ValueError(f"Upload input changed in {name}")
    expected = {*result["input_sha256"].values(), hashlib.sha256(b"warm").hexdigest()}
    for report in (result, reference):
        if [t["mirror"] for t in report["trials"]] != [False, True, True, False]:
            raise ValueError("Unexpected order of upload trials")
        for t in report["trials"]:
            if t["mirror"] and set(t["compressed_sha256"]) != expected:
                raise ValueError("Different mirrored files")
            if t["mirror"] and t["compressed_sha256"] != result["trials"][1]["compressed_sha256"]:
                raise ValueError("Different compressed bytes")


def compare_installed(result: Report, benchmark: Report) -> None:
    """Compare every selected point and zoom to a full-size, fresh-context run."""
    actual = result["hot"]["browser"]
    expected = benchmark["fresh"]
    for field in ("version", "zoom_counts", "zoom_sha256"):
        if actual[field] != expected[field]:
            raise ValueError(f"Different installed browser result for {field}")
    for current, other in zip(actual["phases_ms"], expected["phases_ms"], strict=True):
        if current["selected_sha256"] != other["selected_sha256"]:
            raise ValueError("Different installed browser selection")


def _tables(report: Report, audit: Report) -> None:
    _require(audit["original_revision"] == "6953534de441" and not audit["small"], "schema")
    expected = {"experiments": 280, "experiment_tags": 280, **report["database"]["rows"]}
    actual = audit["tables"]
    _require({k: r["rows"] for k, r in actual.items()} == expected, "table sizes")
    hashes = {k: r["sha256"] for k, r in actual.items()}
    _require(hashes == audit["indexed_sha256"] == audit["clone_sha256"], "table contents")


def _uploads(report: Report, original: Report) -> None:
    compare_uploads(report, original)
    _require(report["repetitions"] == 25, "upload repetitions")
    for trial in report["trials"]:
        _require(trial["points_verified"] == 2010 and trial["files_verified"] == 51, "uploads")
        _require(trial.get("objects") == (27 if trial["mirror"] else None), "mirrored objects")
        for group in ("write", "scheduled_to_ack"):
            _p95(trial[group], 200)
        for group in ("labels_upload", "unique_upload", "labels_download", "unique_download"):
            _p95(trial[group], 25)


def _installed(report: Report, main: Report, reverse: bool, all_views: bool) -> None:
    compare_installed(report, main)
    _require(report["reverse"] is reverse and report["repeats"] == 25, "browser trial order")
    for mode in ("stock", "hot"):
        run = report[mode]
        n = len(run["write"]["ms"])
        _require(n > 25 and run["points_verified"] == 10 * n, "installed write count")
        _p95(run["write"], n)
        _p95(run["scheduled_to_ack"], n)
        view = run["browser"]
        _p95(view, 25)
        _p95(view["zoom"], 25)
        if all_views and mode == "hot":
            _require(max(view["first_view_ms"], view["p95_ms"]) < 300, "installed active views")


def _inputs(report: Report) -> None:
    paths = [
        *(_HERE / "requirements").glob("*.txt"),
        _HERE.parents[1] / "mlflow/server/js/yarn.lock",
    ]
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    _require(digests == report["build"]["requirements_sha256"], "build input digests")


def _profile(engine: str, targets: bool, all_views: bool) -> Report:
    original = _read("python")
    uploads = _read("python-uploads")
    first = _read(engine)
    _tables(first, _read("tables"))
    _require(first["repetitions"] == 25 and not first["small"], "full workload")
    for suffix in ("", "-replay"):
        report = _read(engine + suffix)
        verify(
            report,
            first if suffix else original,
            targets,
            all_views,
            same_build=bool(suffix),
            blood=engine == "blood",
        )
        _uploads(_read(f"{engine}-uploads{suffix}"), uploads)
        _installed(_read(f"{engine}-installed-ui{suffix}"), report, bool(suffix), all_views)
        print(f"{engine}{suffix} verified. Fresh chart p95 {report['fresh']['p95_ms']:.1f} ms.")
    return first


def _paired_views(report: Report, all_views: bool) -> None:
    first = _read("blood-views")
    for suffix in ("", "-replay"):
        trial = _read("blood-views" + suffix)
        _require(trial["reverse"] is bool(suffix), "paired browser order")
        _require(trial["module"] == report["blood"]["sha256"], "paired module")
        _require(trial["version"] == report["browser"]["version"], "paired browser")
        _require(trial["repetitions"] == 25 and trial["rows"]["runs"] == 510, "paired fixture")
        _require(trial["paired"].keys() == report["paired"].keys(), "paired routes")
        for key, route in trial["paired"].items():
            digest = first["paired"][key]["decoded_sha256"]
            _require(route["decoded_sha256"] == digest, f"small paired {key}")
            for engine in ("python", "blood"):
                _p95(route[engine], 25)
        for engine in ("python", "blood"):
            result = trial[engine]
            views = result["views"]
            for field in ("elapsed", "network", "zoom_ms"):
                times = [round(v[field], 3) for v in views[1:]]
                _require(times == result[field]["ms"], f"paired {field} times")
                _p95(result[field], 25)
            profile = {
                "version": trial["version"],
                "zoom_counts": [v["zoom_count"] for v in views],
                "zoom_sha256": [v["zoom_sha256"] for v in views],
                "phases_ms": views,
            }
            compare_installed({"hot": {"browser": profile}}, report)
            if all_views:
                _require(max(views[0]["elapsed"], result["elapsed"]["p95_ms"]) < 300, engine)


def _paired_writes(report: Report) -> None:
    for suffix in ("", "-replay"):
        trial = _read("blood-writes" + suffix)
        _require(trial["reverse"] is bool(suffix), "paired logging replay")
        _require(trial["module"] == report["blood"]["sha256"], "paired logging module")
        _require(trial["rows"] == _read("blood-views" + suffix)["rows"], "paired logging fixture")
        _require(
            trial["decoded_sha256"] == report["hot"]["charts"]["decoded_sha256"],
            "paired logging chart digest",
        )
        _require(trial["groups"] == 25, "paired logging group count")
        order = ["blood", "python"] if suffix else ["python", "blood"]
        engines = [t["engine"] for t in trial["trials"]]
        _require(engines == order + order[::-1] + order[::-1] + order, "paired logging order")
        calls = trial["calls"]["blood"]
        _require(
            trial["calls"]["python"] == {}
            and calls.get("render") == 104
            and calls.get("gather", 0) >= 25
            and not any(k.startswith(("failed_", "busy_", "oversize_")) for k in calls),
            "paired logging module calls",
        )
        for block in trial["trials"]:
            _require(block["requests_per_chart_group"] == 1, "paired logging chart count")
            _require(block["points_verified"] == 2500, "paired logging readback")
            _p95(block["write"], 250)
            _p95(block["scheduled_to_ack"], 250)
            _p95(block["charts"], 25)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", action="store_true", help="Enforce the settled-view budgets.")
    parser.add_argument("--all-views", action="store_true", help="Include first and active views.")
    args = parser.parse_args()
    _profile("python", args.targets, args.all_views)
    module = _profile("blood", args.targets, args.all_views)
    _inputs(module)
    _paired_views(module, args.all_views)
    _paired_writes(module)
    print("Matching recorded results and dependency inputs. No benchmark was rerun.")


if __name__ == "__main__":
    main()
