"""Verify the synthetic benchmark's semantic, byte and optional performance gates."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

Report = dict[str, Any]
_READS = (
    "experiments",
    "runs",
    "filtered",
    "sorted",
    "full_run",
    "history",
    "full_history",
    "bulk",
    "interval",
)
_TARGETS = {
    "hot": {
        "experiments": 50,
        "runs": 100,
        "filtered": 100,
        "sorted": 100,
        "full_run": 80,
        "history": 50,
        "full_history": 50,
        "interval": 150,
    },
    "snapshots": {"history": 50, "full_history": 50, "interval": 150},
}


def _require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(f"Benchmark check failed for {label}")


def _p95(record: Report, count: int) -> float:
    samples = sorted(record["ms"])
    _require(len(samples) == count and count > 0, "sample count")
    _require(all(math.isfinite(x) and x >= 0 for x in samples), "sample times")
    # Even-sized samples can round twice because the raw observations are in ms.
    _require(abs(statistics.median(samples) - record["p50_ms"]) <= 0.001, "recorded p50")
    result = float(samples[math.ceil(0.95 * count) - 1])
    _require(result == record["p95_ms"], "recorded p95")
    return result


def verify(
    report: Report,
    reference: Report | None = None,
    targets: bool = False,
    all_views: bool = False,
    same_build: bool = False,
    blood: bool = False,
) -> None:
    n = report["repetitions"]
    if blood:
        _require("blood" in report, "Blood evidence")
    if "blood" in report:
        calls = report["blood"]["calls"]
        for op in ("page", "gather", "render", "chronological", "select", "catalog", "objects"):
            _require(calls.get(op, 0) > 0, f"executed Blood {op}")
        _require(not any(k.startswith("failed_") for k in calls), "Blood operation failures")
        _require(not any(k.startswith("oversize_") for k in calls), "Blood request size")
        _require(bool(re.fullmatch(r"[a-f0-9]{64}", report["blood"]["sha256"])), "module hash")
        if reference and "blood" in reference:
            _require(report["blood"]["sha256"] == reference["blood"]["sha256"], "same module")
        for name in (*_READS, "overview", "charts", "columns", "zoom"):
            pair = report["paired"][name]
            for engine in ("python", "blood"):
                _p95(pair[engine], n)
            digest = pair["decoded_sha256"]
            _require(bool(re.fullmatch(r"[a-f0-9]{64}", digest)), f"paired {name}")
            if name in report["hot"]:
                _require(digest == report["hot"][name]["decoded_sha256"], f"paired parity {name}")
            if reference and "paired" in reference:
                _require(digest == reference["paired"][name]["decoded_sha256"], f"paired {name}")
    if same_build:
        _require(reference is not None and "build" in report, "need two package reports")
    if reference is not None:
        _require(n == reference["repetitions"], "same repetitions")
        if same_build:
            _require(reference.get("build") == report["build"], "identical wheel, UI and inputs")
        if "build" in reference:
            _require("build" in report, "missing build metadata")
            _require(reference["build"]["ui_sha256"] == report["build"]["ui_sha256"], "same UI")
    if "build" in report:
        build = report["build"]
        _require(build["ui_files"] > 0 and build["wheel_bytes"] > 0, "package sizes")
        _require(len(build["requirements_sha256"]) == 5, "dependency input count")
        for digest in (
            build["ui_sha256"],
            build["wheel_sha256"],
            *build["requirements_sha256"].values(),
        ):
            _require(bool(re.fullmatch(r"[a-f0-9]{64}", digest)), "package hash")
    for section in (
        "running",
        "legacy",
        "fresh",
        "browser",
        "browser_hot",
        "browser_baseline",
        "changing",
        "cold",
        "installed",
        "threaded",
        "main_assets",
    ):
        if targets or all_views or section == "running" or (reference and section in reference):
            _require(section in report, f"missing {section} measurements")
    expected = (
        (510, 1269724, 19660, 21420, 5100)
        if report["small"]
        else (16312, 7933800, 1401888, 1174092, 335704)
    )
    fields = ("runs", "metrics", "latest_metrics", "params", "tags")
    _require(report["database"]["rows"] == dict(zip(fields, expected)), "fixture row counts")
    for group, field in (("archive", "parquet_sha256"), ("artifacts", "expanded_sha256")):
        hashes = report[group][field]
        _require(len(hashes) == (20 if group == "archive" else 9), f"{field} digest count")
        _require(all(re.fullmatch(r"[a-f0-9]{64}", s) for s in hashes.values()), f"{field} digests")
    _require(report["archive"]["rows_verified"] == 1259724, "archive rows")
    _require(report["artifacts"]["files_verified"] == 9, "artifact count")
    _require(report["artifacts"]["blobs"] == 2, "deduplication")
    if reference is not None:
        for field in ("fixture_sha256", "small"):
            _require(reference[field] == report[field], field)
        for group, field in [
            ("database", "rows"),
            ("archive", "parquet_sha256"),
            ("artifacts", "expanded_sha256"),
        ]:
            _require(reference[group][field] == report[group][field], f"{group}.{field}")
    if "legacy" in report:
        for name in _READS:
            record = report["legacy"][name]
            _p95(record, n)
            _require(record["bytes"] > 0 and record["requests"] == 1, f"legacy.{name}")
            _require(bool(re.fullmatch(r"[a-f0-9]{64}", record["decoded_sha256"])), name)
            if name in ("full_run", "history", "full_history", "bulk"):
                _require(
                    record["decoded_sha256"] == report["stock"][name]["decoded_sha256"],
                    f"3.1.0 payload {name}",
                )
            if reference is not None and "legacy" in reference:
                _require(
                    record["decoded_sha256"] == reference["legacy"][name]["decoded_sha256"],
                    f"reference legacy.{name}",
                )
    for phase in ("stock", "hot", "snapshots"):
        for mode in ("writer_idle", "writer_busy"):
            writer = report[phase][mode]
            _require(writer["points_verified"] == 1000, f"{phase}.{mode} readback")
            _p95(writer, 100)
        _require(bool(report[phase]["writer_busy"]["concurrent_charts_ms"]), "concurrent charts")
        names = (
            ("history", "full_history", "bulk", "interval", "charts")
            if phase == "snapshots"
            else (*_READS, "overview", "charts")
        )
        for name in names:
            record = report[phase][name]
            _p95(record, n)
            _require(record["bytes"] > 0, f"{phase}.{name} transfer size")
            expected_calls = 5 if name == "charts" and phase == "stock" else 1
            _require(record["requests"] == expected_calls, f"{phase}.{name} requests")
            coding = "identity" if phase == "stock" else "zstd"
            _require(record["encoding"] == coding, f"{phase}.{name} encoding")
            digest = record["decoded_sha256"]
            _require(bool(re.fullmatch(r"[a-f0-9]{64}", digest)), f"{phase}.{name} digest")
            if name in _READS:
                _require(digest == report["stock"][name]["decoded_sha256"], f"{phase}.{name}")
            if reference is not None:
                saved = reference[phase][name]["decoded_sha256"]
                _require(digest == saved, f"reference {phase}.{name}")
    _require(
        report["hot"]["charts"]["decoded_sha256"]
        == report["snapshots"]["charts"]["decoded_sha256"],
        "chart parity",
    )
    for profile_name in ("cold", "installed", "threaded"):
        if profile_name not in report:
            continue
        for mode, requests in (("stock", 5), ("hot", 1)):
            installed = report[profile_name][mode]
            _require(installed["points_verified"] == n * 100, f"{profile_name} {mode} log readback")
            _require(
                installed["requests_per_chart_group"] == requests, f"{profile_name} chart shape"
            )
            _p95(installed["write"], 10 * n)
            _p95(installed["scheduled_to_ack"], 10 * n)
            _p95(installed["charts"], n)
    if "running" in report:
        active = report["running"]
        writer = active["writer"]
        _require(writer["points_verified"] > 0, "continuous writer readback")
        _p95(writer, writer["points_verified"])
        _p95(active["charts"], n)
        _require(
            active["charts"]["decoded_sha256"] == report["hot"]["charts"]["decoded_sha256"],
            "running chart parity",
        )
        if "browser" in report:
            updates = report["changing"]["writer"]
            _require(updates["points_verified"] == 45 * (n + 1), "changed chart readback")
            _p95(updates, 9 * (n + 1))
            profiles = [
                report["changing"]["browser"],
                report["browser_baseline"],
                report["browser"],
                report["browser_hot"],
                active["browser"],
            ]
            if "legacy" in report:
                _require(
                    "fresh" in report and "browser" in report["legacy"],
                    "paired fresh-context controls",
                )
                profiles.extend((report["fresh"], report["legacy"]["browser"]))
            for profile in profiles:
                _p95(profile, n)
                _p95(profile["zoom"], n)
                elapsed = [p["elapsed"] for p in profile["phases_ms"]]
                _require(
                    elapsed == [profile["first_view_ms"], *profile["ms"]], "chart observations"
                )
                _require(elapsed[0] > 0 and math.isfinite(elapsed[0]), "first chart time")
                _require(len(profile["zoom_counts"]) == n + 1, "zoom repetitions")
                _require(
                    len(profile["zoom_sha256"]) == n + 1
                    and all(re.fullmatch(r"[a-f0-9]{64}", x) for x in profile["zoom_sha256"]),
                    "zoom point digests",
                )
                if profile is not report["browser_baseline"] and profile is not report.get(
                    "legacy", {}
                ).get("browser"):
                    _require(min(profile["zoom_counts"]) > 1000, "every zoom fetched raw points")

            def selections(src: Report, name: str) -> list[str]:
                profile = src[name].get("browser", src[name])
                return [p["selected_sha256"] for p in profile["phases_ms"]]

            modes = ["browser", "browser_hot", "running", "changing"]
            if "legacy" in report:
                modes.extend(("legacy", "fresh"))
                for item in report["legacy"]["browser"]["phases_ms"]:
                    _require(item["traces"] == 25 and item["points_per_trace"] > 0, "3.1.0 curves")
            for mode in modes:
                signatures = selections(report, mode)
                _require(len(signatures) == n + 1, "selected sample counts")
                _require(
                    all(re.fullmatch(r"[a-f0-9]{64}", x) for x in signatures),
                    "selected point digests",
                )
                if mode not in ("legacy", "changing"):
                    _require(signatures == selections(report, "browser"), "plotted point parity")
                if reference is not None and mode in reference:
                    _require(signatures == selections(reference, mode), f"reference {mode} samples")
            if reference is not None:
                for mode in (*modes, "browser_baseline"):
                    if mode not in reference:
                        continue
                    current = report[mode].get("browser", report[mode])
                    previous = reference[mode].get("browser", reference[mode])
                    for field in ("zoom_sha256", "zoom_counts"):
                        _require(current[field] == previous[field], f"reference {mode} {field}")
            for axis in ("timestamp", "elapsed", "step_again"):
                zoom = report["browser"]["time_zooms"][axis]
                if reference is not None:
                    old = reference["browser"]["time_zooms"][axis]
                    for field in ("selected_sha256", "points"):
                        _require(zoom[field] == old[field], f"reference {axis} {field}")
                _require(zoom["points"] > 5000 and zoom["ms"] > 0, f"{axis} zoom")
                _require(bool(re.fullmatch(r"[a-f0-9]{64}", zoom["selected_sha256"])), axis)
            for detailed in (report["browser_baseline"], report["browser"]):
                _require(len(detailed["fresh_pages"]) == n, "fresh page count")
                for name in ("overview", "system"):
                    _p95(detailed[name], n)
                    _require(
                        detailed[name]["ms"] == [p[f"{name}_ms"] for p in detailed["fresh_pages"]],
                        f"{name} observations",
                    )
    if targets or all_views:
        _require(n >= 25 and not report["small"], "full workload and >=25 trials")
        for phase, checks in _TARGETS.items():
            for name, limit in checks.items():
                _require(_p95(report[phase][name], n) < limit, f"{phase}.{name} < {limit} ms")
        _require(_p95(report["browser"], n) < 300, "warm charts < 300 ms")
        if "browser_hot" in report:
            _require(_p95(report["browser_hot"], n) < 300, "warm SQL charts < 300 ms")
        _require(report["browser"]["zoom_steps_per_run"] > 1000, "raw zoom")
        _require(report["hot"]["overview"]["bytes"] < 40000, "overview < 40 KB")
        for encoding in ("gzip", "br"):
            _require(
                0 < report["main_assets"][encoding] < 950000, f"main assets {encoding} < 950 KB"
            )
    if all_views:
        _require(_p95(report["running"]["browser"], n) < 300, "running charts < 300 ms")
        _require(_p95(report["fresh"], n) < 300, "fresh contexts and uncached charts < 300 ms")
        changed = report["changing"]["browser"]
        _require(_p95(changed, n) < 300, "all plotted series changing < 300 ms")
        for profile in (
            report["browser"],
            report["browser_hot"],
            report["running"]["browser"],
            report["fresh"],
            changed,
        ):
            _require(profile["first_view_ms"] < 300, "first chart view < 300 ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--blood", action="store_true", help="Require every Blood operation.")
    parser.add_argument(
        "--same-build", action="store_true", help="Also compare wheel bytes and dependency inputs."
    )
    parser.add_argument("--targets", action="store_true", help="Enforce warm p95 and byte budgets.")
    parser.add_argument(
        "--all-views", action="store_true", help="Also enforce 300 ms on first and active views."
    )
    args = parser.parse_args()
    saved = json.loads(args.against.read_bytes()) if args.against else None
    verify(
        json.loads(args.report.read_bytes()),
        saved,
        args.targets,
        args.all_views,
        args.same_build,
        args.blood,
    )
    print("All requested benchmark checks passed.")


if __name__ == "__main__":
    main()
