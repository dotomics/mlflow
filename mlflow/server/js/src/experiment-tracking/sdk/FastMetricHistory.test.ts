import { describe, expect, test } from '@jest/globals';
import { rest } from 'msw';
import { setupServer } from '../../common/utils/setup-msw';
import { fastReadsEnabled, fetchMetricHistory, multiHistoryEnabled } from './FastMetricHistory';

const url = '/ajax-api/2.0/mlflow/metrics/get-history-multi';

describe('Fast metric history', () => {
  const server = setupServer();

  test('requires an explicit signal from the server', () => {
    expect(fastReadsEnabled()).toBe(false);
    const meta = document.createElement('meta');
    meta.setAttribute('name', 'mlflow-fast-reads');
    meta.setAttribute('content', '1');
    const disableMulti = document.createElement('meta');
    disableMulti.setAttribute('name', 'mlflow-fast-disable-multi');
    document.head.appendChild(meta);
    try {
      expect(fastReadsEnabled()).toBe(true);
      expect(multiHistoryEnabled()).toBe(true);
      document.head.appendChild(disableMulti);
      expect(multiHistoryEnabled()).toBe(false);
      expect(fastReadsEnabled()).toBe(true);
    } finally {
      meta.remove();
      disableMulti.remove();
    }
  });

  test('combines five charts for five runs and preserves metric gaps', async () => {
    const ids = ['a', 'b', 'c', 'd', 'e'];
    const keys = ['train/loss', 'λ', 'acc', 'nan', 'missing'];
    const bodies: unknown[] = [];
    server.use(
      rest.post(url, async (req, res, ctx) => {
        bodies.push(await req.json());
        const metrics = ids.flatMap((run_id) =>
          keys.slice(0, 4).map((key) => ({ run_id, key, step: 0, timestamp: 19, value: key === 'nan' ? 'NaN' : 1 })),
        );
        return res(ctx.json({ metrics }));
      }),
    );
    const data = await Promise.all(
      [...keys, keys[0]].map((key, i) => fetchMetricHistory(i % 2 ? [...ids].reverse() : ids, key)),
    );
    expect(bodies).toEqual([{ run_ids: ids, metric_keys: keys, format: 'columns', max_points: 1000 }]);
    expect(data[0].metrics.map((m) => m.run_id)).toEqual(ids);
    expect(data[1].metrics.every((m) => m.key === 'λ')).toBe(true);
    expect(data[3].metrics.every((m) => Number.isNaN(m.value))).toBe(true);
    expect(data[4].metrics).toEqual([]);
    expect(data[0]).toEqual(data[5]);
  });

  test('keeps elapsed time and absolute time separate from step ranges', async () => {
    const axes: string[] = [];
    server.use(
      rest.post(url, async (req, res, ctx) => {
        const { x_axis } = await req.json();
        axes.push(x_axis ?? 'step');
        return res(
          ctx.json({
            series: [{ run_id: 'a', key: 'loss', steps: [9], timestamps: [50], values: [0.2] }],
            ...(x_axis === 'elapsed' ? { time_origins: [['a', 'loss', 0]] } : {}),
          }),
        );
      }),
    );
    const [initial, elapsed, absolute, steps] = await Promise.all([
      fetchMetricHistory(['a'], 'loss', undefined, undefined, 'elapsed'),
      fetchMetricHistory(['a'], 'loss', [0, 100], undefined, 'elapsed'),
      fetchMetricHistory(['a'], 'loss', [0, 100], undefined, 'timestamp'),
      fetchMetricHistory(['a'], 'loss', [0, 100]),
    ]);
    expect(axes.sort()).toEqual(['elapsed', 'elapsed', 'step', 'timestamp']);
    expect(initial.metrics[0].timeOrigin).toBe(0);
    expect(elapsed.metrics[0].timeOrigin).toBe(0);
    expect(absolute.metrics[0]).not.toHaveProperty('timeOrigin');
    expect(steps).toEqual(absolute);
  });

  test('fetches all pages of raw points from step zero on zoom', async () => {
    const bodies: unknown[] = [];
    server.use(
      rest.post(url, async (req, res, ctx) => {
        const input = await req.json();
        bodies.push(input);
        return res(
          ctx.json({
            metrics: [{ run_id: 'a', key: 'loss', step: input.detail_offset, timestamp: 100, value: 1 }],
            ...(input.detail_offset === 0 ? { next_offset: 1 } : {}),
          }),
        );
      }),
    );
    const data = await fetchMetricHistory(['a'], 'loss', [0, 1]);
    expect(bodies).toEqual(
      [0, 1].map((detail_offset) => ({
        run_ids: ['a'],
        metric_keys: ['loss'],
        format: 'columns',
        max_points: 25000,
        x_range: [0, 1],
        detail_offset,
      })),
    );
    expect(data.metrics.map((m) => m.step)).toEqual([0, 1]);
  });

  test('reassembles columns across zoom pages including gaps', async () => {
    server.use(
      rest.post(url, async (req, res, ctx) => {
        const { detail_offset } = await req.json();
        return res(
          ctx.json({
            series: [
              {
                run_id: 'a',
                key: 'loss',
                steps: [detail_offset],
                timestamps: [10 + detail_offset],
                values: [detail_offset ? 'NaN' : 0],
              },
            ],
            ...(detail_offset ? {} : { next_offset: 1 }),
          }),
        );
      }),
    );
    const data = await fetchMetricHistory(['a'], 'loss', [0, 1]);
    expect(data.metrics).toEqual([
      { run_id: 'a', key: 'loss', step: 0, timestamp: 10, value: 0 },
      { run_id: 'a', key: 'loss', step: 1, timestamp: 11, value: NaN },
    ]);
  });

  test('discards all stale pages when a late measurement shifts a zoom', async () => {
    const pages: [number, string | undefined][] = [];
    server.use(
      rest.post(url, async (req, res, ctx) => {
        const { detail_offset, detail_token } = await req.json();
        pages.push([detail_offset, detail_token]);
        if (detail_token === 'old') {
          return res(ctx.status(409));
        }
        return res(
          ctx.json({
            series: [{ run_id: 'a', key: 'x', steps: [detail_offset], timestamps: [10], values: [pages.length] }],
            ...(detail_offset ? {} : { next_offset: 1, next_detail_token: pages.length === 1 ? 'old' : 'new' }),
          }),
        );
      }),
    );
    const data = await fetchMetricHistory(['a'], 'x', [0, 3]);
    expect(pages).toEqual([
      [0, undefined],
      [1, 'old'],
      [0, undefined],
      [1, 'new'],
    ]);
    expect(data.metrics.map((point) => point.value)).toEqual([3, 4]);
  });

  test('bounds retries on a continuously changing prefix', async () => {
    let calls = 0;
    server.use(
      rest.post(url, async (req, res, ctx) => {
        calls++;
        const { detail_token } = await req.json();
        return detail_token
          ? res(ctx.status(409))
          : res(ctx.json({ metrics: [], next_offset: 1, next_detail_token: 'old' }));
      }),
    );
    await expect(fetchMetricHistory(['a'], 'x', [0, 3])).rejects.toMatchObject({ status: 409 });
    expect(calls).toBe(4);
  });

  test('rejects inconsistent columns', async () => {
    server.use(
      rest.post(url, async (_req, res, ctx) =>
        res(
          ctx.json({
            series: [{ run_id: 'a', key: 'loss', steps: [0], timestamps: [], values: [1] }],
          }),
        ),
      ),
    );
    await expect(fetchMetricHistory(['a'], 'loss')).rejects.toThrow('Invalid metric columns');
  });

  test('keeps ranges separate and cancels an unmounted chart without losing other cards', async () => {
    const bodies: unknown[] = [];
    server.use(
      rest.post(url, async (req, res, ctx) => {
        bodies.push(await req.json());
        return res(ctx.json({ metrics: [] }));
      }),
    );
    const controller = new AbortController();
    const pending = fetchMetricHistory(['a'], 'cancel', undefined, controller.signal);
    const active = Promise.all([fetchMetricHistory(['a'], 'x'), fetchMetricHistory(['a'], 'x', [0, 5])]);
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    await active;
    expect(bodies).toHaveLength(2);
    expect(bodies.every((body) => JSON.stringify(body).includes('cancel'))).toBe(false);
  });

  test('caps a request at 250k chart points', async () => {
    const keyCounts: number[] = [];
    server.use(
      rest.post(url, async (req, res, ctx) => {
        keyCounts.push((await req.json()).metric_keys.length);
        return res(ctx.json({ metrics: [] }));
      }),
    );
    const ids = Array.from({ length: 100 }, (_, i) => String(i));
    await Promise.all(['a', 'b', 'c', 'd', 'e'].map((key) => fetchMetricHistory(ids, key)));
    expect(keyCounts.sort()).toEqual([1, 2, 2]);
  });

  test('rejects queued requests after the workspace changes', async () => {
    const pending = fetchMetricHistory(['a'], 'loss');
    document.cookie = 'mlflow-request-header-X-MLFLOW-WORKSPACE=changed; path=/';
    try {
      await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    } finally {
      document.cookie = 'mlflow-request-header-X-MLFLOW-WORKSPACE=; path=/; Max-Age=0';
    }
  });
});
