#!/usr/bin/env bash
# Run from the repository root in an isolated checkout of the commit being tested.
set -euo pipefail

size=
blood_mode=0
for option in "$@"; do
  case "$option" in
    --small) size=--small ;;
    --blood) blood_mode=1 ;;
    *) echo "Usage: bash dev/fast_mlflow/reproduce.sh [--small] [--blood]" >&2; exit 2 ;;
  esac
done
if [[ "$blood_mode" == 1 ]]; then command -v blood >/dev/null; fi
for tool in uv git node initdb pg_ctl pg_dump psql; do
  command -v "$tool" >/dev/null
done
if [[ $EUID -eq 0 ]]; then
  echo "PostgreSQL requires an unprivileged user." >&2
  exit 2
fi
root=$(mktemp -d /tmp/fast-mlflow.XXXXXXXX)
echo "Reproduction directory: $root"
mkdir -p "$root/src" "$root/home"
git archive --format=tar HEAD | tar -xf - -C "$root/src"
git rev-parse HEAD > "$root/commit.txt"
# Run the real rollback test against an independent copy of the fork base.
base=b87b9a5fc2c48b6cc69ff0b6315674e940494d41
if ! git cat-file -e "$base:mlflow"; then
  echo "The rollback test needs commit $base in this clone." >&2
  exit 2
fi
mkdir "$root/base"
git archive --format=tar "$base" mlflow | tar -xf - -C "$root/base"
# A documentation-only follow-up should reproduce the same wheel bytes.
epoch=$(git log -1 --format=%ct "$base")
cd "$root/src"

# Start with no tracking URI, PG service, remote credentials, proxies or user config.
# Share only the local interpreter and dependency caches with the calling process.
env -i HOME="$root/home" PATH="$PATH" ROOT="$root" SIZE="$size" BLOOD_MODE="$blood_mode" \
  BLOOD_CC="${BLOOD_CC:-}" BLOOD_WASM_LD="${BLOOD_WASM_LD:-}" \
  SOURCE_DATE_EPOCH="$epoch" LANG=en_US.UTF-8 LC_ALL=C \
  UV_CACHE_DIR="$(uv cache dir)" UV_PYTHON_INSTALL_DIR="$(uv python dir)" \
  MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true MLFLOW_MODEL_CATALOG_URI="" \
  AWS_EC2_METADATA_DISABLED=true NO_PROXY=127.0.0.1,localhost \
  YARN_ENABLE_TELEMETRY=0 YARN_TASK_POOL_CONCURRENCY=3 \
  bash <<'ISOLATED'
set -euo pipefail
req=dev/fast_mlflow/requirements
uv venv --python 3.12.11 "$ROOT/test"
uv venv --python 3.12.11 "$ROOT/wheel"
uv venv --python 3.12.11 "$ROOT/v310"
uv venv --python 3.11.6 "$ROOT/v2"
export MLFLOW_TEST_310_PYTHON="$ROOT/v310/bin/python"
export MLFLOW_TEST_2_PYTHON="$ROOT/v2/bin/python"
export MLFLOW_TEST_WHEEL_PYTHON="$ROOT/wheel/bin/python"
export MLFLOW_TEST_BASE_SOURCE="$ROOT/base"
export PATH="$ROOT/test/bin:$PATH"
uv --no-config pip install --python "$MLFLOW_TEST_310_PYTHON" -r "$req/mlflow-3.1.0.txt"
uv --no-config pip install --python "$MLFLOW_TEST_2_PYTHON" -r "$req/mlflow-2.22.2.txt"
uv --no-config pip install --python "$ROOT/test/bin/python" -r "$req/test.txt"
uv --no-config pip install --python "$ROOT/test/bin/python" --no-deps -e . tests/resources/mlflow-test-plugin
if [[ "$BLOOD_MODE" == 1 ]]; then
  bash dev/fast_mlflow/blood/build.sh "$ROOT/blood"
  export MLFLOW_FAST_BLOOD_MODULE="$ROOT/blood/fastml.wasm"
  export MLFLOW_FAST_BLOOD_SHA256="$(cat "$ROOT/blood/fastml.sha256")"
fi
(
  cd mlflow/server/js
  run_project_yarn() { node yarn/releases/yarn-4.12.0.cjs "$@"; }
  run_project_yarn install --immutable
  export NODE_OPTIONS="--max-old-space-size=8192"
  CI=true run_project_yarn test --runInBand "FastMetricHistory.test|useIsInViewport.test|useSampledMetricHistory.test|useCompareRunChartSelectedRange.test|RunViewMetricCharts.test|useRunDetailsPageData.test|useGetRunQuery.test|RunPage.test|MlflowService.test|MlflowSidebarExperimentItems|ExperimentPageTabs.test|AssistantChatPanel.test|experiment-tracking/actions.test|RunsCompare.test|RunsMetricsLinePlot.test|RunsChartsDraggableCard.test|RunsChartsDraggableCardsGrid.test|useRunsChartsMultipleTracesTooltip.test|PlotlyFactory.test|useChartExpressionParser.test|CompareRunPage.test|runs-charts.types.test"
  CI=false run_project_yarn build
)
python -m dev.fast_mlflow.precompress
uv build --wheel --python "$ROOT/test/bin/python" --out-dir "$ROOT/dist"
wheels=("$ROOT"/dist/mlflow-*.whl)
[[ ${#wheels[@]} -eq 1 ]]
export MLFLOW_TEST_WHEEL_FILE="${wheels[0]}"
uv --no-config pip install --python "$MLFLOW_TEST_WHEEL_PYTHON" -r "$req/wheel.txt" "$MLFLOW_TEST_WHEEL_FILE"
for v in test wheel v310 v2; do
  uv pip check --python "$ROOT/$v/bin/python"
done
python -m pytest -q tests/fast_mlflow tests/server/auth/test_authorization_coverage.py \
  tests/store/db/test_utils.py::test_initialize_tables_warns_before_migrating_existing_database \
  tests/server/auth/test_auth.py::test_get_metric_history_multi_auth \
  tests/server/auth/test_auth.py::test_get_metric_history_bulk_interval_auth
python -m playwright install chromium
args=()
if [[ "$SIZE" == "--small" ]]; then args=(--small --repeats 3); fi
python -m dev.fast_mlflow.benchmark --assets --browser chromium "${args[@]}" --output "$ROOT/results.json"
checks=()
if [[ "$BLOOD_MODE" == 1 ]]; then
  checks+=(--blood)
  if [[ -z "$SIZE" ]]; then
    checks+=(--against dev/fast_mlflow/results/python.json)
  fi
fi
python -m dev.fast_mlflow.check "$ROOT/results.json" "${checks[@]}"
echo "Report: $ROOT/results.json"
ISOLATED
