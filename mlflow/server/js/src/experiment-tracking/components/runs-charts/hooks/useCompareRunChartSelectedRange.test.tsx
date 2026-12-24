import { describe, expect, test, jest } from '@jest/globals';
import { RunsChartsLineChartXAxisType as Axis } from '../components/RunsCharts.common';
import { timeZoomRange } from './useCompareRunChartSelectedRange';

describe('Time ranges for exact chart detail', () => {
  test('preserves instants in the UTC test zone and explicit offsets', () => {
    expect(timeZoomRange(Axis.TIME, ['2026-03-29 02:10:11.4', '2026-03-29 03:20:12'])).toEqual({
      axis: 'timestamp',
      range: [Date.UTC(2026, 2, 29, 2, 10, 11, 400), Date.UTC(2026, 2, 29, 3, 20, 12)],
    });
    expect(timeZoomRange(Axis.TIME, ['1970-01-01T00:00:00Z', '1970-01-01T01:00:01+01:00'])).toEqual({
      axis: 'timestamp',
      range: [0, 1000],
    });
  });
  test('uses browser-local dates and covers both occurrences of a repeated hour', () => {
    const offset = jest.spyOn(Date.prototype, 'getTimezoneOffset').mockImplementation(function (this: Date) {
      // Paris switches from summer time to standard time.
      return this.valueOf() < Date.UTC(2026, 9, 25, 1) ? -120 : -60;
    });
    try {
      expect(timeZoomRange(Axis.TIME, ['2026-10-25 02:10:00', '2026-10-25 02:20:00.0012'])).toEqual({
        axis: 'timestamp',
        range: [Date.UTC(2026, 9, 25, 0, 10), Date.UTC(2026, 9, 25, 1, 20, 0, 2)],
      });
      expect(timeZoomRange(Axis.TIME, ['2026-10-25 03:00:00', '2026-10-25 05:00:00'])).toEqual({
        axis: 'timestamp',
        range: [Date.UTC(2026, 9, 25, 2), Date.UTC(2026, 9, 25, 4)],
      });
    } finally {
      offset.mockRestore();
    }
  });
  test('uses the entire visible interval including fractional seconds', () => {
    expect(timeZoomRange(Axis.TIME_RELATIVE, [1.0001, 2.0034])).toEqual({ axis: 'elapsed', range: [1000, 2004] });
    expect(timeZoomRange(Axis.TIME_RELATIVE_HOURS, [0, 0.5])).toEqual({ axis: 'elapsed', range: [0, 1800000] });
  });
  test('leaves other axes, autorange and invalid values alone', () => {
    expect(timeZoomRange(Axis.STEP, [0, 10])).toBeUndefined();
    expect(timeZoomRange(Axis.METRIC, [0, 2])).toBeUndefined();
    expect(timeZoomRange(Axis.TIME)).toBeUndefined();
    expect(timeZoomRange(Axis.STEP)).toBeUndefined();
    expect(timeZoomRange(Axis.TIME_RELATIVE)).toEqual({ axis: 'elapsed' });
    expect(timeZoomRange(Axis.TIME_RELATIVE_HOURS)).toEqual({ axis: 'elapsed' });
    expect(timeZoomRange(Axis.TIME, ['not a date', 'today'])).toBeUndefined();
    expect(timeZoomRange(Axis.TIME_RELATIVE, [0, Infinity])).toBeUndefined();
    expect(timeZoomRange(Axis.TIME_RELATIVE, [2, 1])).toBeUndefined();
  });
});
