import { jest, describe, beforeAll, afterAll, beforeEach, test, expect } from '@jest/globals';
import { act, renderHook, waitFor } from '@testing-library/react';
import { useSampledMetricHistory } from './useSampledMetricHistory';
import { MockedReduxStoreProvider } from '../../../../common/utils/TestUtils';
import { getSampledMetricHistoryBulkAction } from '../../../sdk/SampledMetricHistoryService';
import React from 'react';
import { shouldEnableGraphQLSampledMetrics } from '../../../../common/utils/FeatureUtils';
import { IntlProvider } from 'react-intl';
import { TestApolloProvider } from '../../../../common/utils/TestApolloProvider';
import { QueryClient, QueryClientProvider, notifyManager } from '../../../../common/utils/reactQueryHooks';
import { setupServer } from '../../../../common/utils/setup-msw';
import { rest } from 'msw';
import { EXPERIMENT_RUNS_SAMPLE_METRIC_AUTO_REFRESH_INTERVAL } from '../../../utils/MetricsUtils';

jest.mock('../../../../common/utils/FeatureUtils', () => ({
  ...jest.requireActual<typeof import('../../../../common/utils/FeatureUtils')>(
    '../../../../common/utils/FeatureUtils',
  ),
  shouldEnableGraphQLSampledMetrics: jest.fn(),
}));

jest.mock('../../../sdk/SampledMetricHistoryService', () => ({
  getSampledMetricHistoryBulkAction: jest.fn(),
}));

jest.useFakeTimers();

// React Query batches store notifications and flushes them in a deferred microtask. With fake
// timers, the auto-refresh interval's notifications can land outside the test's act() scope,
// producing "not wrapped in act(...)" warnings. Flushing each batch inside act() keeps those
// async store updates within an act() scope.
beforeAll(() => {
  notifyManager.setBatchNotifyFunction((callback) => {
    act(callback);
  });
});

afterAll(() => {
  const { unstable_batchedUpdates } = jest.requireActual<typeof import('react-dom')>('react-dom');
  notifyManager.setBatchNotifyFunction(unstable_batchedUpdates);
});

const hookWrapper: React.FC<React.PropsWithChildren<unknown>> = ({ children }) => {
  const queryClient = new QueryClient();
  return (
    <IntlProvider locale="en">
      <TestApolloProvider>
        <QueryClientProvider client={queryClient}>
          <MockedReduxStoreProvider
            state={{
              entities: {
                sampledMetricsByRunUuid: {},
              },
            }}
          >
            {children}
          </MockedReduxStoreProvider>
        </QueryClientProvider>
      </TestApolloProvider>
    </IntlProvider>
  );
};

describe('useSampledMetricHistory (REST)', () => {
  let callCount = 0;

  const server = setupServer(
    rest.get('/ajax-api/2.0/mlflow/metrics/get-history-bulk-interval', (req, res, ctx) => {
      const runId = req.url.searchParams.get('run_ids');
      const metricKey = req.url.searchParams.get('metric_key');

      const metrics = [
        {
          key: metricKey,
          run_id: runId,
          step: 0,
          timestamp: 1712345000000,
          value: 100,
        },
      ];
      if (callCount > 0) {
        metrics.push({
          key: metricKey,
          run_id: runId,
          step: 1,
          timestamp: 1712345000001,
          value: 200,
        });
      }
      callCount++;
      return res(ctx.json({ metrics }));
    }),
  );

  beforeEach(() => {
    jest.mocked(shouldEnableGraphQLSampledMetrics).mockImplementation(() => false);
    jest.mocked(getSampledMetricHistoryBulkAction).mockClear();
    jest.mocked(getSampledMetricHistoryBulkAction).mockImplementation(
      () =>
        ({
          payload: Promise.resolve({}),
          type: 'GET_SAMPLED_METRIC_HISTORY_API_BULK',
        }) as any,
    );
    callCount = 0;
  });

  test('falls back to the existing interval endpoint if the server rolls back', async () => {
    const meta = document.createElement('meta');
    meta.setAttribute('name', 'mlflow-fast-reads');
    meta.setAttribute('content', '1');
    document.head.appendChild(meta);
    let attempts = 0;
    server.use(
      rest.post('/ajax-api/2.0/mlflow/metrics/get-history-multi', (_req, res, ctx) => {
        attempts++;
        return res(ctx.status(404));
      }),
    );
    try {
      const { result } = renderHook(
        () => useSampledMetricHistory({ runUuids: ['run-uuid-1'], metricKeys: ['metric-a'] }),
        { wrapper: hookWrapper },
      );
      await waitFor(() => {
        expect(result.current.isLoading).toBe(false);
      });
      expect(attempts).toBe(1);
      expect(callCount).toBe(1);
    } finally {
      meta.remove();
    }
  });

  test('revalidates every key after leaving the last accelerated chart', async () => {
    const meta = document.createElement('meta');
    meta.setAttribute('name', 'mlflow-fast-reads');
    meta.setAttribute('content', '1');
    document.head.appendChild(meta);
    const client = new QueryClient();
    const wrapper = ({ children }: React.PropsWithChildren<unknown>) => (
      <IntlProvider locale="en">
        <TestApolloProvider>
          <QueryClientProvider client={client}>
            <MockedReduxStoreProvider state={{ entities: { sampledMetricsByRunUuid: {} } }}>
              {children}
            </MockedReduxStoreProvider>
          </QueryClientProvider>
        </TestApolloProvider>
      </IntlProvider>
    );
    let attempts = 0;
    const metricKeys = ['constructor', '__proto__', 'runUuid'];
    server.use(
      rest.post('/ajax-api/2.0/mlflow/metrics/get-history-multi', (_req, res, ctx) => {
        attempts++;
        return res(
          ctx.json({
            metrics: metricKeys.map((key) => ({ key, run_id: 'a', step: 0, timestamp: 5, value: attempts })),
          }),
        );
      }),
    );
    try {
      for (const value of [1, 2]) {
        const { result, unmount } = renderHook(
          () => useSampledMetricHistory({ runUuids: ['a'], metricKeys, enabled: true }),
          { wrapper },
        );
        await waitFor(() => {
          expect(result.current.isLoading).toBe(false);
          for (const key of metricKeys) {
            expect(result.current.resultsByRunUuid['a']?.[key]?.metricsHistory?.[0].value).toBe(value);
          }
        });
        unmount();
        act(() => {
          jest.advanceTimersByTime(1);
        });
      }
      expect(attempts).toBe(2);
      expect(callCount).toBe(0);
    } finally {
      client.clear();
      meta.remove();
    }
  });

  test('stops after one zoom restart if previous points keep changing', async () => {
    const meta = document.createElement('meta');
    meta.setAttribute('name', 'mlflow-fast-reads');
    meta.setAttribute('content', '1');
    document.head.appendChild(meta);
    let attempts = 0;
    server.use(
      rest.post('/ajax-api/2.0/mlflow/metrics/get-history-multi', async (req, res, ctx) => {
        attempts++;
        const { detail_token } = await req.json();
        return detail_token
          ? res(ctx.status(409))
          : res(ctx.json({ metrics: [], next_offset: 1, next_detail_token: 'old' }));
      }),
    );
    try {
      const { result } = renderHook(
        () =>
          useSampledMetricHistory({ runUuids: ['run-uuid-1'], metricKeys: ['metric-a'], range: [0, 3], enabled: true }),
        { wrapper: hookWrapper },
      );
      await waitFor(() => {
        expect(attempts).toBe(4);
        expect(result.current.isLoading).toBe(false);
      });
      expect(result.current.resultsByRunUuid).toEqual({});
      expect(result.current.historyChanged).toBe(true);
      expect(callCount).toBe(0);
      server.use(
        rest.post('/ajax-api/2.0/mlflow/metrics/get-history-multi', (_req, res, ctx) =>
          res(ctx.json({ metrics: [{ run_id: 'run-uuid-1', key: 'metric-a', step: 0, timestamp: 3, value: 7 }] })),
        ),
      );
      act(() => result.current.refresh());
      await waitFor(() => {
        expect(result.current.historyChanged).toBeFalsy();
        expect(result.current.resultsByRunUuid['run-uuid-1']?.['metric-a'].metricsHistory?.[0].value).toBe(7);
      });
    } finally {
      meta.remove();
    }
  });

  test('should return the data and refresh it automatically', async () => {
    const { result } = renderHook(
      () =>
        useSampledMetricHistory({
          runUuids: ['run-uuid-1'],
          metricKeys: ['metric-a'],
          enabled: true,
          autoRefreshEnabled: true,
        }),
      {
        wrapper: hookWrapper,
      },
    );

    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.resultsByRunUuid['run-uuid-1']?.['metric-a'].metricsHistory).toEqual([
        {
          key: 'metric-a',
          run_id: 'run-uuid-1',
          step: 0,
          timestamp: 1712345000000,
          value: 100,
        },
      ]);
    });

    await act(() => {
      // advanceTimersByTimeAsync might not be available in OSS jest runtime
      return (jest.advanceTimersByTimeAsync ?? jest.advanceTimersByTime)(
        EXPERIMENT_RUNS_SAMPLE_METRIC_AUTO_REFRESH_INTERVAL,
      );
    });

    await waitFor(() => {
      expect(result.current.resultsByRunUuid['run-uuid-1']?.['metric-a'].metricsHistory).toEqual([
        {
          key: 'metric-a',
          run_id: 'run-uuid-1',
          step: 0,
          timestamp: 1712345000000,
          value: 100,
        },
        {
          key: 'metric-a',
          run_id: 'run-uuid-1',
          step: 1,
          timestamp: 1712345000001,
          value: 200,
        },
      ]);
    });
  });
});
