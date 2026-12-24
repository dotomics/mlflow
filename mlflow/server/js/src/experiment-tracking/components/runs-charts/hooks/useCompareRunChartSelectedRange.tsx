import { useCallback, useMemo, useState } from 'react';
import { EPOCH_RELATIVE_TIME, HOUR_IN_MILLISECONDS } from '../../../constants';
import type { TimeZoom } from '../../../sdk/FastMetricHistory';
import { shouldEnableRelativeTimeDateAxis } from '../../../../common/utils/FeatureUtils';
import { findChartStepsByTimestampForRuns } from '../utils/findChartStepsByTimestamp';
import type { SampledMetricsByRunUuidState } from '../../../types';
import { isNumber, isString, isUndefined } from 'lodash';
import { RunsChartsLineChartXAxisType } from '../components/RunsCharts.common';
import type { RunsChartsLineCardConfig } from '../runs-charts.types';

// Plotly converts numeric timestamps to local dates and returns a wall clock
// with no zone. Use the offsets on both sides of a clock change so a repeated
// hour includes both sets of samples. Plotly clips to the selected wall time.
const plotlyTime = (value: string | number, upper: boolean) => {
  if (typeof value === 'number') {
    return value;
  }
  let normalized = value.replace(' ', 'T');
  if (!normalized.includes('T')) {
    normalized += 'T00:00:00';
  }
  if (/(?:Z|[+-]\d\d:?\d\d)$/i.test(normalized)) {
    return Date.parse(normalized);
  }
  const wall = Date.parse(normalized + 'Z');
  const offsets = [-1, 1].map((days) => new Date(wall + days * 24 * HOUR_IN_MILLISECONDS).getTimezoneOffset());
  const candidates = offsets.map((offset) => wall + offset * 60000);
  const matching = candidates.filter((ms, index) => new Date(ms).getTimezoneOffset() === offsets[index]);
  // A spring-forward gap has no matching instant. Include the transition
  // instead of losing real samples on one side of the gap.
  const possible = matching.length ? matching : candidates;
  // Plotly may include fractional milliseconds, while Date.parse truncates.
  return upper ? Math.max(...possible) + Number(/\.\d{3}\d*[1-9]/.test(normalized)) : Math.min(...possible);
};

export function timeZoomRange(
  axis: RunsChartsLineChartXAxisType,
  range?: [string | number, string | number],
): TimeZoom | undefined {
  const absolute = axis === RunsChartsLineChartXAxisType.TIME;
  const relative = axis === RunsChartsLineChartXAxisType.TIME_RELATIVE;
  if (!range) {
    // The sample may skip the run's earliest timestamp. Ask for the same
    // per-curve origin on the initial plot that we use when zooming.
    return relative || axis === RunsChartsLineChartXAxisType.TIME_RELATIVE_HOURS ? { axis: 'elapsed' } : undefined;
  }
  if (!absolute && !relative && axis !== RunsChartsLineChartXAxisType.TIME_RELATIVE_HOURS) {
    return undefined;
  }
  const milliseconds = (value: string | number, upper: boolean) => {
    if (absolute) {
      return plotlyTime(value, upper);
    }
    if (relative && shouldEnableRelativeTimeDateAxis() && typeof value === 'string') {
      return plotlyTime(value, upper) - EPOCH_RELATIVE_TIME;
    }
    // With relative date axes enabled, Plotly switches longer runs to hours.
    const multiplier = relative && !shouldEnableRelativeTimeDateAxis() ? 1000 : HOUR_IN_MILLISECONDS;
    return Number(value) * multiplier;
  };
  const lower = Math.floor(milliseconds(range[0], false));
  const upper = Math.ceil(milliseconds(range[1], true));
  return Number.isSafeInteger(lower) && Number.isSafeInteger(upper) && lower <= upper
    ? { axis: absolute ? 'timestamp' : 'elapsed', range: [lower, upper] }
    : undefined;
}

/**
 * Hook used in compare run charts. It's responsible for converting selected range
 * (which can be either step or timestamp) to step range, based on chart axis type.
 * @param config Line chart configuration
 * @param xAxisKey Can be 'step', 'time' or 'time-relative'
 * @param metricKey
 * @param sampledMetricsByRunUuid Recorded history for metrics for runs in compare chart
 * @param runUuids List of run UUIDs in compare chart
 * @param scaleType Scale type for the chart
 */
export const useCompareRunChartSelectedRange = (
  config: RunsChartsLineCardConfig,
  xAxisKey: RunsChartsLineChartXAxisType,
  metricKey: string,
  sampledMetricsByRunUuid: SampledMetricsByRunUuidState,
  runUuids: string[],
  scaleType: 'linear' | 'log' = 'linear',
) => {
  const [xRangeLocal, setXRangeLocal] = useState<[number | string, number | string] | undefined>(() => {
    if (config.range && !isUndefined(config.range.xMin) && !isUndefined(config.range.xMax)) {
      return [config.range.xMin, config.range.xMax];
    }
    return undefined;
  });
  const [offsetTimestamp, updateOffsetTimestamp] = useState<[number, number] | undefined>(undefined);
  // A Plotly redraw also emits onUpdate. Treat an identical time range as
  // a no-op to avoid scheduling the next redraw from the previous one.
  const setOffsetTimestamp = useCallback((next?: [number, number]) => {
    updateOffsetTimestamp((current) => (current?.[0] === next?.[0] && current?.[1] === next?.[1] ? current : next));
  }, []);
  const stepRange = useMemo<[number, number] | undefined>(() => {
    if (!xRangeLocal) {
      return undefined;
    }
    if (xAxisKey === RunsChartsLineChartXAxisType.TIME && isString(xRangeLocal[0]) && isString(xRangeLocal[1])) {
      // If we're dealing with absolute time-based chart axis, find corresponding steps based on timestamp
      const bounds = findChartStepsByTimestampForRuns(
        sampledMetricsByRunUuid,
        runUuids,
        metricKey,
        xRangeLocal as [string, string],
      );
      return bounds;
    }

    if (
      xAxisKey === RunsChartsLineChartXAxisType.TIME_RELATIVE &&
      offsetTimestamp &&
      isNumber(xRangeLocal[0]) &&
      isNumber(xRangeLocal[1])
    ) {
      // If we're dealing with absolute time-based chart axis, find corresponding steps based on timestamp
      const bounds = findChartStepsByTimestampForRuns(
        sampledMetricsByRunUuid,
        runUuids,
        metricKey,
        offsetTimestamp as [number, number],
      );
      return bounds;
    }

    if (xAxisKey === RunsChartsLineChartXAxisType.STEP && isNumber(xRangeLocal[0]) && isNumber(xRangeLocal[1])) {
      // If we're dealing with step-based chart axis, use those steps but incremented/decremented
      const lowerBound = Math.floor(scaleType === 'log' ? 10 ** xRangeLocal[0] : xRangeLocal[0]);
      const upperBound = Math.ceil(scaleType === 'log' ? 10 ** xRangeLocal[1] : xRangeLocal[1]);
      return Number.isFinite(lowerBound) && Number.isFinite(upperBound) ? [lowerBound - 1, upperBound + 1] : undefined;
    }

    // return undefined for xAxisKey === 'metric' because there isn't
    // necessarily a mapping between value range and step range
    return undefined;
  }, [xAxisKey, metricKey, xRangeLocal, sampledMetricsByRunUuid, runUuids, offsetTimestamp, scaleType]);

  return {
    /**
     * If there's an offset timestamp calculated from relative runs, set it using this function
     */
    setOffsetTimestamp,
    /**
     * Resulting step range
     */
    stepRange,
    timeZoom: useMemo(() => timeZoomRange(xAxisKey, xRangeLocal), [xAxisKey, xRangeLocal]),
    /**
     * Local range selected by user
     */
    xRangeLocal,
    /**
     * Set selected range
     */
    setXRangeLocal,
  };
};
