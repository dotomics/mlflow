import { jest, describe, test, expect } from '@jest/globals';
import type { RunsMetricsLinePlotProps } from './RunsMetricsLinePlot';
import { RunsMetricsLinePlot } from './RunsMetricsLinePlot';
import { renderWithIntl, cleanup } from '../../../../common/utils/TestUtils.react18';
import { LazyPlot, loadPlot } from '../../LazyPlot';
import type { PlotParams } from 'react-plotly.js';
import { RunsChartsLineChartXAxisType } from './RunsCharts.common';

jest.mock('../../LazyPlot', () => ({
  LazyPlot: jest.fn(() => null),
  loadPlot: jest.fn(async () => ({})),
}));

describe('RunsMetricsLinePlot', () => {
  const defaultProps: RunsMetricsLinePlotProps = {
    metricKey: 'testMetric',
    xAxisKey: RunsChartsLineChartXAxisType.STEP,
    lineSmoothness: 0,
    runsData: [
      {
        displayName: 'Run 1',
        uuid: 'run-1',
        metricsHistory: {
          testMetric: [
            { value: 0, step: 0, key: 'testMetric', timestamp: 1100 },
            { value: 10, step: 1, key: 'testMetric', timestamp: 1200 },
            { value: 20, step: 2, key: 'testMetric', timestamp: 1300 },
            { value: 30, step: 3, key: 'testMetric', timestamp: 1400 },
          ],
        },
      },
    ],
    selectedXAxisMetricKey: '',
  };

  // Helper function to get the last rendered props of the LazyPlot component
  const getLastRenderedPlotProps = (): PlotParams => {
    const [props] = jest.mocked(LazyPlot).mock.lastCall ?? [];
    return props;
  };

  test('keeps the original time zero after zooming into later samples', () => {
    const runsData = [
      {
        ...defaultProps.runsData[0],
        metricsHistory: {
          testMetric: [
            { value: 1, step: 7, key: 'testMetric', timestamp: 3000, timeOrigin: 0 },
            { value: 2, step: 1, key: 'testMetric', timestamp: 2000, timeOrigin: 0 },
          ],
        },
      },
    ];
    renderWithIntl(
      <RunsMetricsLinePlot
        {...defaultProps}
        runsData={runsData}
        xAxisKey={RunsChartsLineChartXAxisType.TIME_RELATIVE}
      />,
    );
    expect(getLastRenderedPlotProps().data[0]).toEqual(expect.objectContaining({ x: [2, 3], y: [2, 1] }));
    cleanup();
  });

  test('only loads Plotly early for visible accelerated histories', () => {
    jest.mocked(loadPlot).mockClear();
    const { rerender } = renderWithIntl(<RunsMetricsLinePlot {...defaultProps} loading />);
    expect(loadPlot).not.toHaveBeenCalled();
    rerender(<RunsMetricsLinePlot {...defaultProps} loading historyScope="a" />);
    expect(loadPlot).toHaveBeenCalledTimes(1);
    rerender(<RunsMetricsLinePlot {...defaultProps} historyScope="a" />);
    expect(loadPlot).toHaveBeenCalledTimes(1);
    cleanup();
  });

  test('defers plotting until a full batch is ready', () => {
    jest.mocked(LazyPlot).mockClear();
    const { rerender } = renderWithIntl(<RunsMetricsLinePlot {...defaultProps} loading />);
    expect(LazyPlot).not.toHaveBeenCalled();
    rerender(<RunsMetricsLinePlot {...defaultProps} loading={false} />);
    expect(getLastRenderedPlotProps().data[0]).toEqual(expect.objectContaining({ y: [0, 10, 20, 30] }));
    cleanup();
  });

  test('keeps the previous selection intact when Plotly updates both ranges on a second drag', () => {
    const xRange: [number, number] = [1, 3];
    const yRange: [number, number] = [0, 30];
    renderWithIntl(<RunsMetricsLinePlot {...defaultProps} xRange={xRange} yRange={yRange} />);
    const { layout } = getLastRenderedPlotProps();
    expect(layout.xaxis?.range).toEqual(xRange);
    expect(layout.yaxis?.range).toEqual(yRange);
    layout.xaxis?.range?.splice(0, 2, 1, 2);
    layout.yaxis?.range?.splice(0, 2, 5, 15);
    expect(xRange).toEqual([1, 3]);
    expect(yRange).toEqual([0, 30]);
    cleanup();
  });

  test('retains the Plotly layout only across requests for the same history', () => {
    const { rerender } = renderWithIntl(<RunsMetricsLinePlot {...defaultProps} historyScope="a" />);
    const plot = getLastRenderedPlotProps();
    jest.mocked(LazyPlot).mockClear();
    rerender(<RunsMetricsLinePlot {...defaultProps} historyScope="a" loading />);
    expect(getLastRenderedPlotProps().data).toBe(plot.data);
    expect(getLastRenderedPlotProps().layout).toBe(plot.layout);
    expect(getLastRenderedPlotProps().className).toBe(plot.className);
    rerender(<RunsMetricsLinePlot {...defaultProps} historyScope="a" />);
    expect(getLastRenderedPlotProps().className).toBe(plot.className);
    jest.mocked(LazyPlot).mockClear();
    rerender(<RunsMetricsLinePlot {...defaultProps} historyScope="b" loading />);
    expect(LazyPlot).not.toHaveBeenCalled();
    rerender(<RunsMetricsLinePlot {...defaultProps} historyScope="b" />);
    expect(getLastRenderedPlotProps().data).not.toBe(plot.data);
    cleanup();
  });

  test('it should properly filter negative values when using log scale on X axis', () => {
    // Render with linear scale and expect all values to be present
    renderWithIntl(<RunsMetricsLinePlot {...defaultProps} xAxisScaleType="linear" />);
    expect(getLastRenderedPlotProps().data[0]).toEqual(expect.objectContaining({ x: [0, 1, 2, 3] }));
    expect(getLastRenderedPlotProps().data[0]).toEqual(expect.objectContaining({ y: [0, 10, 20, 30] }));
    cleanup();

    // Render with log scale and expect non-positive values to be filtered out
    renderWithIntl(<RunsMetricsLinePlot {...defaultProps} xAxisScaleType="log" />);
    expect(getLastRenderedPlotProps().data[0]).toEqual(expect.objectContaining({ x: [1, 2, 3] }));
    expect(getLastRenderedPlotProps().data[0]).toEqual(expect.objectContaining({ y: [10, 20, 30] }));
    cleanup();
  });

  test('keeps metric X and Y points aligned on a log axis', () => {
    const props: RunsMetricsLinePlotProps = {
      ...defaultProps,
      xAxisKey: RunsChartsLineChartXAxisType.METRIC,
      selectedXAxisMetricKey: 'xMetric',
      runsData: [
        {
          ...defaultProps.runsData[0],
          metricsHistory: {
            ...defaultProps.runsData[0].metricsHistory,
            xMetric: [-1, 10, 100, 1000].map((value, step) => ({
              value,
              step,
              key: 'xMetric',
              timestamp: 1100 + step * 100,
            })),
          },
        },
      ],
    };

    renderWithIntl(<RunsMetricsLinePlot {...props} xAxisScaleType="log" />);

    expect(getLastRenderedPlotProps().data[0]).toEqual(
      expect.objectContaining({ x: [10, 100, 1000], y: [10, 20, 30] }),
    );
    expect(getLastRenderedPlotProps().layout.xaxis).toEqual(expect.objectContaining({ type: 'log' }));
    cleanup();
  });

  test('keeps the same plot on a hover change and resets layout on new data', () => {
    const { rerender } = renderWithIntl(<RunsMetricsLinePlot {...defaultProps} />);
    const initial = getLastRenderedPlotProps();
    rerender(<RunsMetricsLinePlot {...defaultProps} selectedRunUuid="run-1" />);
    expect(getLastRenderedPlotProps().layout).toBe(initial.layout);
    expect(getLastRenderedPlotProps().data).toBe(initial.data);

    // Plotly can mutate its input when zooming. A fresh data set must not inherit that zoom.
    initial.layout.xaxis!.range = [2, 4];
    rerender(<RunsMetricsLinePlot {...defaultProps} runsData={[...defaultProps.runsData]} />);
    expect(getLastRenderedPlotProps().layout).not.toBe(initial.layout);
    expect(getLastRenderedPlotProps().layout.xaxis?.range).toBeUndefined();
    cleanup();
  });

  test('it should clear zoom ranges after autoscale', () => {
    const { rerender } = renderWithIntl(<RunsMetricsLinePlot {...defaultProps} xRange={[1, 2]} yRange={[10, 20]} />);

    expect(getLastRenderedPlotProps().layout).toEqual(
      expect.objectContaining({
        xaxis: expect.objectContaining({ range: [1, 2], autorange: false }),
        yaxis: expect.objectContaining({ range: [10, 20], autorange: false }),
      }),
    );

    rerender(<RunsMetricsLinePlot {...defaultProps} />);

    expect(getLastRenderedPlotProps().layout).toEqual(
      expect.objectContaining({
        xaxis: expect.objectContaining({ range: undefined, autorange: true }),
        yaxis: expect.objectContaining({ range: undefined, autorange: true }),
      }),
    );
  });
});
