"""Verify the synthetic benchmark's semantic, byte and optional performance gates."""

import argparse
import json
import math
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
    _require(len(samples) == count, "sample count")
    result = float(samples[math.ceil(0.95 * count) - 1])
    _require(result == record["p95_ms"], "recorded p95")
    return result


def verify(
    report: Report,
    reference: Report | None = None,
    targets: bool = False,
    all_views: bool = False,
) -> None:
    n = report["repetitions"]
    _require(report["database"]["rows"]["runs"] == (510 if report["small"] else 16312), "runs")
    _require(report["archive"]["rows_verified"] == 1259724, "archive rows")
    _require(len(report["archive"]["parquet_sha256"]) == 20, "Parquet generations")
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
            digest = record["decoded_sha256"]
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
    for profile_name in ("installed", "threaded"):
        if profile_name not in report:
            continue
        for mode, requests in (("stock", 5), ("hot", 1)):
            installed = report[profile_name][mode]
            _require(installed["points_verified"] == n * 100, f"Gunicorn {mode} log readback")
            _require(installed["requests_per_chart_group"] == requests, "Gunicorn chart shape")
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
            for profile in (
                report["changing"]["browser"],
                report["browser_baseline"],
                report["browser"],
                report["browser_hot"],
                active["browser"],
            ):
                _p95(profile, n)
                _p95(profile["zoom"], n)
                _require(len(profile["zoom_counts"]) == n + 1, "zoom repetitions")
                if profile is not report["browser_baseline"]:
                    _require(min(profile["zoom_counts"]) > 1000, "every zoom fetched raw points")

            def selections(src: Report, name: str) -> list[str]:
                profile = src[name] if name.startswith("browser") else src[name]["browser"]
                return [p["selected_sha256"] for p in profile["phases_ms"]]

            for mode in ("browser", "browser_hot", "running", "changing"):
                signatures = selections(report, mode)
                _require(len(signatures) == n + 1, "selected sample counts")
                if mode != "changing":
                    _require(signatures == selections(report, "browser"), "plotted point parity")
                if reference is not None:
                    _require(signatures == selections(reference, mode), f"reference {mode} samples")
            for detailed in (report["browser_baseline"], report["browser"]):
                _require(len(detailed["fresh_pages"]) == n, "fresh page count")
                for name in ("overview", "system"):
                    _p95(detailed[name], n)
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
            _require(report["main_assets"][encoding] < 950000, f"main assets {encoding} < 950 KB")
    if all_views:
        _require(_p95(report["running"]["browser"], n) < 300, "running charts < 300 ms")
        changed = report["changing"]["browser"]
        _require(_p95(changed, n) < 300, "all plotted series changing < 300 ms")
        for profile in (
            report["browser"],
            report["browser_hot"],
            report["running"]["browser"],
            changed,
        ):
            _require(profile["first_view_ms"] < 300, "first chart view < 300 ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--against", type=Path)
    parser.add_argument("--targets", action="store_true", help="Enforce warm p95 and byte budgets.")
    parser.add_argument(
        "--all-views", action="store_true", help="Also enforce 300 ms on first and active views."
    )
    args = parser.parse_args()
    saved = json.loads(args.against.read_bytes()) if args.against else None
    verify(json.loads(args.report.read_bytes()), saved, args.targets, args.all_views)
    print("All requested benchmark checks passed.")


if __name__ == "__main__":
    main()
