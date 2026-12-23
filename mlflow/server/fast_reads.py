"""Opt-in Fast MLflow responses. Authentication and workspace handling stay in MLflow."""

import gzip
import hashlib
import json
import math
import re
from functools import lru_cache
from io import BytesIO
from itertools import islice
from pathlib import Path

from flask import Response, current_app, has_request_context, request, send_from_directory
from werkzeug.utils import safe_join

from mlflow.environment_variables import _MLFLOW_CUSTOM_SERVER_APP, MLFLOW_FAST_READS
from mlflow.exceptions import MlflowException
from mlflow.utils import fast_blood
from mlflow.utils.proto_json_utils import message_to_dict
from mlflow.utils.validation import _validate_metric_name, _validate_run_id

_READ_ENDPOINTS = (
    "/mlflow/experiments/search",
    "/mlflow/runs/get",
    "/mlflow/runs/search",
    "/mlflow/metrics/get-history",
    "/mlflow/metrics/get-history-bulk",
    "/mlflow/metrics/get-history-bulk-interval",
    "/mlflow/metrics/get-history-multi",
)
_HASHED = re.compile(r"\.[0-9a-f]{8,}\.(?:chunk\.)?(?:js|css)$")


def use_sql(store):
    if not MLFLOW_FAST_READS.get():
        return False

    from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

    return isinstance(store, SqlAlchemyStore) and SqlAlchemyStore._use_fast_reads(store)


def project_metrics(*, direct_json=False):
    from mlflow.store.tracking.fast.search import project_metrics as project

    if direct_json:
        # A first-use compilation belongs outside the run read transaction.
        fast_blood.available()
    exclude = False
    if has_request_context() and MLFLOW_FAST_READS.get():
        exclude = (
            request.args.get("exclude_system_metrics", "").lower() == "true"
            or request.headers.get("X-MLflow-Exclude-System-Metrics", "").lower() == "true"
        )
        if request.method == "POST" and request.path.endswith("/mlflow/runs/search"):
            body = request.get_json(silent=True)
            exclude |= isinstance(body, dict) and body.get("exclude_system_metrics") is True
    return project(exclude, direct_json)


def _dumps(data):
    try:
        import orjson
    except ImportError:
        return json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    return orjson.dumps(data)


def json_response(data):
    return Response(_dumps(data), mimetype="application/json")


def _number(value):
    # Protobuf JSON encodes non-finite doubles as strings. orjson would emit null.
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return "NaN"
    return "Infinity" if value > 0 else "-Infinity"


def _point(key, point, run_id=None):
    step, timestamp, value, is_nan = point
    row = {
        "key": key,
        "value": "NaN" if is_nan else _number(value),
        "timestamp": timestamp,
        "step": step,
    }
    if run_id is not None:
        row["run_id"] = run_id
    return row


def _token(result, token):
    if token:
        result["next_page_token"] = token.decode() if isinstance(token, bytes) else token
    return result


def _render(groups, *, columns=False, more=None, native_nan=False):
    from mlflow.store.tracking.fast.blood import render

    array = render(groups, columns=columns)
    if array is None or (native_nan and b'"value":"' in array):
        return None
    prefix = b'{"series":' if columns else b'{"metrics":'
    suffix = b"," + _dumps(more)[1:] if more else b"}"
    return Response(b"".join((prefix, array, suffix)), mimetype="application/json")


def _binary_history(store, run_ids, key, limit, token=None, *, bulk=False):
    from mlflow.store.tracking.fast.history import binary_history
    from mlflow.utils.search_utils import SearchUtils

    start = SearchUtils.parse_start_offset_from_page_token(token)
    data = binary_history(store, run_ids, key, limit, start, bulk=bulk)
    if data is None:
        return None
    if not data:
        return json_response({"metrics": []} if bulk else {})
    if bulk:
        return _render(((rid, key, rows) for rid, rows in data), native_nan=True)
    _, rows = data[0]
    more = None
    if limit is not None and len(rows) > limit:
        more = _token({}, SearchUtils.create_page_token(start + limit))
        rows = rows[:limit]
    return _render([("", key, rows)], more=more)


def history_response(store, run_id, key, max_results, token):
    from mlflow.store.tracking.fast.history import raw_rows
    from mlflow.utils.search_utils import SearchUtils

    if fast_blood.available():
        if (result := _binary_history(store, [run_id], key, max_results, token)) is not None:
            return result
    # Unpaginated clients may fetch millions of measurements. Retain the
    # serialized bytes for MLflow's after-request hooks, but only one batch
    # of Python tuples and dictionaries. No response escapes on SQL failure.
    body = BytesIO()
    count = 0
    more = False
    with raw_rows(store, run_id, key, max_results, token) as (offset, rows):
        # Short batches release row/dict temporaries before the next fetch,
        # reducing cyclic-GC pauses without changing process-wide settings.
        while batch := list(islice(rows, 512)):
            if max_results is not None and count + len(batch) > max_results:
                more = True
                batch = batch[: max_results - count]
            if batch:
                body.write(b"," if count else b'{"metrics":[')
                body.write(_dumps([_point(key, row) for row in batch])[1:-1])
                count += len(batch)
    if not count:
        return json_response({})
    body.write(b"]")
    if more:
        next_token = SearchUtils.create_page_token(offset + count)
        body.write(b"," + _dumps(_token({}, next_token))[1:-1])
    body.write(b"}")
    return Response(body.getvalue(), mimetype="application/json")


def bulk_response(store, ids, key, limit):
    from mlflow.store.tracking.fast.history import raw_bulk

    if fast_blood.available():
        if (result := _binary_history(store, ids, key, limit, bulk=True)) is not None:
            return result
    rows = raw_bulk(store, ids, key, limit)
    if any(nan or not math.isfinite(value) for _, _, _, value, nan in rows):
        # The older bulk route uses Flask's native NaN representation, unlike
        # the protobuf-based single and interval routes.
        return {
            "metrics": [
                {
                    "run_id": rid,
                    "key": key,
                    "step": step,
                    "timestamp": ts,
                    "value": float("nan") if nan else value,
                }
                for rid, step, ts, value, nan in rows
            ]
        }
    return json_response({"metrics": [_point(key, row[1:], row[0]) for row in rows]})


def interval_response(store, run_ids, metric_key, max_results, start_step, end_step):
    from mlflow.store.tracking.fast.history import series

    bounds = (start_step, end_step) if start_step is not None else None
    binary = fast_blood.available()
    data = series(store, run_ids, [metric_key], max_results, bounds, legacy=True, binary=binary)
    if binary and any(data.values()):
        groups = ((rid, metric_key, data.get((rid, metric_key), [])) for rid in run_ids)
        if (result := _render(groups)) is not None:
            return result
    metrics = [
        _point(metric_key, p, rid) for rid in run_ids for p in data.get((rid, metric_key), [])
    ]
    return json_response({"metrics": metrics} if metrics else {})


def _run(run):
    from mlflow.store.tracking.fast.search import ResponseData

    result = {"info": message_to_dict(run.info.to_proto())}
    if run.data:
        data = {}
        if isinstance(run.data, ResponseData) and run.data.rows:
            data["metrics"] = [
                row if math.isfinite(row["value"]) else {**row, "value": _number(row["value"])}
                for row in run.data.rows
            ]
        elif run.data.metrics:
            data["metrics"] = [
                _point(m.key, (m.step, m.timestamp, m.value, False)) for m in run.data._metric_objs
            ]
        for name, items in (("params", run.data.params), ("tags", run.data.tags)):
            if items:
                data[name] = [
                    {"key": k, "value": v} if v is not None else {"key": k}
                    for k, v in items.items()
                ]
        result["data"] = data
    for name in ("inputs", "outputs"):
        if value := getattr(run, name):
            result[name] = message_to_dict(value.to_proto())
    return result


def _page_response(field, kind, rows, blocks, token):
    from mlflow.store.tracking.fast import blood

    payload = blood.page(kind, _dumps(rows), blocks)
    if payload is None:
        return None
    suffix = b"," + _dumps(_token({}, token))[1:] if token else b"}"
    return Response(b"".join((b'{"' + field + b'":', payload, suffix)), mimetype="application/json")


def experiments_response(experiments):
    if not experiments or len(experiments) > 5000 or not fast_blood.available():
        return None
    rows = [
        (
            e.experiment_id,
            e.name,
            e.artifact_location,
            e.lifecycle_stage,
            e.creation_time,
            e.last_update_time,
            e.effective_trace_archival_retention,
            e.workspace,
            e.tags,
        )
        for e in experiments
    ]
    return _page_response(b"experiments", 0, rows, (), experiments.token)


def _runs(runs, single=False):
    from mlflow.store.tracking.fast.search import ResponseData

    if not runs or len(runs) > 5000 or not fast_blood.available():
        return None
    rows = []
    blocks = []
    for run in runs:
        info = run.info
        data = run.data
        if not isinstance(data, ResponseData):
            return None
        metrics = None
        if not data.block and data.rows:
            metrics = [
                row if math.isfinite(row["value"]) else {**row, "value": _number(row["value"])}
                for row in data.rows
            ]
        rows.append((
            info.run_id,
            info.experiment_id,
            info.run_name,
            info.user_id,
            info.status,
            info.start_time,
            info.end_time,
            info.lifecycle_stage,
            info.artifact_uri,
            metrics,
            data.params,
            data.tags,
            message_to_dict(run.inputs.to_proto()) if run.inputs else None,
            message_to_dict(run.outputs.to_proto()) if run.outputs else None,
        ))
        blocks.append(data.block)
    if single:
        return _page_response(b"run", 2, rows, blocks, None)
    return _page_response(b"runs", 1, rows, blocks, runs.token)


def run_response(run):
    if (response := _runs([run], single=True)) is not None:
        return response
    return json_response({"run": _run(run)})


def runs_response(runs):
    if (response := _runs(runs)) is not None:
        return response
    data = {"runs": [_run(r) for r in runs]} if runs else {}
    return json_response(_token(data, runs.token))


def parse_multi():
    body = request.get_json(silent=True)
    invalid = MlflowException.invalid_parameter_value
    if not isinstance(body, dict):
        raise invalid("Expected a JSON object.")
    ids = body.get("run_ids")
    keys = body.get("metric_keys")
    for name, items, validator in (
        ("run_ids", ids, _validate_run_id),
        ("metric_keys", keys, _validate_metric_name),
    ):
        if not isinstance(items, list) or not 1 <= len(items) <= 100:
            raise invalid(f"{name} must be a non-empty array of up to 100 strings.")
        for item in items:
            if not isinstance(item, str) or not item or len(item) > 250:
                raise invalid(f"Invalid {name} entry.")
            validator(item)
        if len(set(items)) != len(items):
            raise invalid(f"Duplicate {name} entries.")
    if len(ids) * len(keys) > 250:
        raise invalid("Request at most 250 series at a time.")
    limit = body.get("max_points", 1000)
    if type(limit) is not int or not 1 <= limit <= 25000 or limit * len(ids) * len(keys) > 250000:
        raise invalid("Specify 1 to 25000 points per series and at most 250000 total points.")
    bounds = body.get("x_range")
    if bounds is not None and (
        not isinstance(bounds, list)
        or len(bounds) != 2
        or any(type(x) is not int or not -(2**63) <= x < 2**63 for x in bounds)
        or bounds[0] > bounds[1]
    ):
        raise invalid("x_range must be an ordered pair of int64 coordinates.")
    offset = body.get("detail_offset")
    if offset is not None and (
        bounds is None or type(offset) is not int or not 0 <= offset < 2**63
    ):
        raise invalid("detail_offset requires x_range and a non-negative integer.")
    axis = body.get("x_axis", "step")
    if axis not in ("step", "timestamp", "elapsed"):
        raise invalid("Expected step, timestamp or elapsed for x_axis.")
    if offset is None and (axis == "timestamp" or (axis == "elapsed" and bounds is not None)):
        raise invalid("A time range requires a detail page in milliseconds.")
    layout = body.get("format", "metrics")
    if layout not in ("metrics", "columns"):
        raise invalid("Expected metrics or columns format.")
    token = body.get("detail_token")
    if token is not None and (
        not offset
        or offset > 2**63 - limit - 2
        or not isinstance(token, str)
        or not re.fullmatch(r"[a-f0-9]{64}", token)
    ):
        raise invalid("detail_token requires a valid continuation and positive detail_offset.")
    return ids, keys, limit, bounds, offset, layout, token, axis


def multi_enabled():
    return MLFLOW_FAST_READS.get() and (
        not _MLFLOW_CUSTOM_SERVER_APP.get()
        or callable(current_app.config.get("MLFLOW_FAST_AUTHORIZE_RUNS"))
    )


def _columns(rid, key, rows):
    from mlflow.store.tracking.fast.records import Records

    if isinstance(rows, Records):
        steps, timestamps, values, missing = rows.columns()
        values = ["NaN" if gap else _number(v) for v, gap in zip(values, missing)]
    else:
        steps = [p[0] for p in rows]
        timestamps = [p[1] for p in rows]
        values = ["NaN" if p[3] else _number(p[2]) for p in rows]
    return {
        "run_id": rid,
        "key": key,
        "steps": steps,
        "timestamps": timestamps,
        "values": values,
    }


def multi_response(store):
    from mlflow.store.tracking.fast.history import detail_page, series

    if not use_sql(store):
        return Response(status=404)
    ids, keys, limit, bounds, offset, layout, token, axis = parse_multi()
    authorize = current_app.config.get("MLFLOW_FAST_AUTHORIZE_RUNS")
    if authorize is not None and authorize(tuple(ids)) is not True:
        return Response(status=403)
    use_blood = fast_blood.available()
    binary = layout == "columns" or use_blood
    if offset is not None:
        data, extra = detail_page(
            store, ids, keys, limit, bounds, offset, token, axis=axis, binary=binary
        )
        if data is None:
            return Response(status=409)
    else:
        origins = {} if axis == "elapsed" else None
        data = series(store, ids, keys, limit, bounds, binary=binary, time_origins=origins)
        extra = {}
        if origins:
            extra["time_origins"] = [[r, k, ts] for (r, k), ts in sorted(origins.items())]
    if use_blood:
        groups = ((rid, key, data.get((rid, key), [])[:limit]) for rid in ids for key in keys)
        if (result := _render(groups, columns=layout == "columns", more=extra)) is not None:
            return result
    if layout == "columns":
        # The UI only needs a run ID and key once per trace, including
        # on zoom. Keep int64 axes and numeric values unchanged.
        payload = {
            "series": [
                _columns(rid, key, rows)
                for rid in ids
                for key in keys
                if (rows := data.get((rid, key), [])[:limit])
            ]
        }
    else:
        payload = {
            "metrics": [
                _point(key, point, rid)
                for rid in ids
                for key in keys
                for point in data.get((rid, key), [])[:limit]
            ]
        }
    payload.update(extra)
    return json_response(payload)


def _encoding(choices):
    if not request.headers.get("Accept-Encoding"):
        return None
    accepted = request.accept_encodings
    best = accepted.best_match(choices)
    if best and ("identity" not in dict(accepted) or accepted["identity"] <= accepted[best]):
        return best
    return None


def encode_response(response):
    # Register this before auth. Flask after-request handlers run in reverse
    # registration order, so the digest and encoding cover the redacted body.
    if (
        not MLFLOW_FAST_READS.get()
        or not request.url_rule
        or not request.url_rule.rule.endswith(_READ_ENDPOINTS)
        or response.status_code != 200
        or response.mimetype != "application/json"
        or response.direct_passthrough
        or response.is_streamed
        or response.headers.get("Content-Encoding")
        or response.cache_control.no_transform
        or "Range" in request.headers
    ):
        return response
    response.vary.add("Accept-Encoding")
    body = response.get_data()
    if len(body) >= 512:
        try:
            import zstandard
        except ImportError:
            encoding = _encoding(["gzip"])
        else:
            encoding = _encoding(["zstd", "gzip"])
        if encoding == "zstd":
            encoded = zstandard.ZstdCompressor(level=1, write_content_size=True).compress(body)
        elif encoding == "gzip":
            encoded = gzip.compress(body, compresslevel=1, mtime=0)
        else:
            encoded = body
        if len(encoded) < len(body):
            response.set_data(encoded)
            response.headers["Content-Encoding"] = encoding
            body = encoded
    if request.method == "GET" and not response.cache_control.no_store:
        # Even a finished run can be resumed. Always revalidate against the
        # current, authorized representation, including any late points.
        response.headers["Cache-Control"] = "private, no-cache"
        response.set_etag(hashlib.sha256(body).hexdigest())
        if request.if_none_match.contains_weak(response.get_etag()[0]):
            response.status_code = 304
            response.set_data(b"")
    return response


@lru_cache(maxsize=4096)
def _asset_digest(path, identity):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest(path):
    stat = path.stat()
    return _asset_digest(
        path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    )


def _verified_variant(source, choices):
    # Wheel installers may unpack the original last, in arbitrary timestamp
    # order. Check actual bytes, including when a previously seen file changes.
    try:
        manifest = json.loads(Path(source + ".encodings.json").read_bytes())
        if not isinstance(manifest, dict) or manifest.get("identity") != _digest(Path(source)):
            return None
        available = list(choices)
        while encoding := _encoding(available):
            suffix = choices[encoding]
            variant = Path(source + suffix)
            if variant.is_file() and manifest.get(suffix) == _digest(variant):
                return encoding
            available.remove(encoding)
    except (OSError, ValueError):
        pass
    return None


def static_asset(folder, path):
    choices = {"br": ".br", "zstd": ".zst", "gzip": ".gz"}
    source = safe_join(folder, path)
    if not source or not Path(source).is_file() or not _HASHED.search(path):
        return send_from_directory(folder, path, max_age=2419200)
    encoding = _verified_variant(source, choices) if "Range" not in request.headers else None
    response = send_from_directory(
        folder,
        path + choices.get(encoding, ""),
        max_age=2419200,
        mimetype="text/css" if path.endswith(".css") else "application/javascript",
    )
    if encoding:
        response.headers["Content-Encoding"] = encoding
    response.cache_control.immutable = True
    response.vary.add("Accept-Encoding")
    return response
