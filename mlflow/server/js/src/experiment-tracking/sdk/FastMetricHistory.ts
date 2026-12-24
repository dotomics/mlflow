import { chunk } from 'lodash';
import { NetworkRequestError } from '@databricks/web-shared/errors';
import { fetchOrFail, getAjaxUrl, getDefaultHeaders } from '../../common/utils/FetchUtils';
import type { MetricEntity } from '../types';

export const fastReadsEnabled = () =>
  typeof document !== 'undefined' &&
  document.querySelector('meta[name="mlflow-fast-reads"]')?.getAttribute('content') === '1';

export const multiHistoryEnabled = () =>
  fastReadsEnabled() && !document.querySelector('meta[name="mlflow-fast-disable-multi"]');

type Series = { metrics: (MetricEntity & { run_id: string })[] };
type Columns = {
  run_id: string;
  key: string;
  steps: number[];
  timestamps: number[];
  values: (number | string)[];
};
type Page = (Series | { series: Columns[] }) & {
  next_offset?: number;
  next_detail_token?: string;
  time_origins?: [string, string, number][];
};
export type TimeZoom =
  | { axis: 'timestamp' | 'elapsed'; range: [number, number] }
  | { axis: 'elapsed'; range?: undefined };
type Pending = {
  key: string;
  signal?: AbortSignal;
  resolve: (value: Series) => void;
  reject: (error: unknown) => void;
};
type Range = [number, number] | undefined;
const queues = new Map<string, Pending[]>();
const requestScope = () => JSON.stringify(getDefaultHeaders(document.cookie));

async function fetchBatch(
  scope: string,
  ids: string[],
  keys: string[],
  range: Range,
  requests: Pending[],
  axis?: TimeZoom['axis'],
) {
  const controller = new AbortController();
  const cancel = () => {
    if (requests.every(({ signal }) => signal?.aborted)) {
      controller.abort();
    }
  };
  requests.forEach(({ signal }) => signal?.addEventListener('abort', cancel));
  try {
    const metrics = new Map<string, Series>();
    let offset: number | undefined = range ? 0 : undefined;
    let token: string | undefined;
    let restarted = false;
    do {
      if (scope !== requestScope()) {
        throw new DOMException('Request context changed', 'AbortError');
      }
      let result: Response;
      try {
        result = await fetchOrFail(getAjaxUrl('ajax-api/2.0/mlflow/metrics/get-history-multi'), {
          method: 'POST',
          signal: controller.signal,
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            run_ids: ids,
            metric_keys: keys,
            format: 'columns',
            max_points: range ? Math.min(25000, Math.floor(250000 / (ids.length * keys.length))) : 1000,
            x_range: range,
            x_axis: axis,
            detail_offset: offset,
            detail_token: token,
          }),
        });
      } catch (error) {
        // A late insert or an edit can shift an exact zoom page. Discard
        // every series in the batch together. Bound retries on a busy run.
        if (token && !restarted && error instanceof NetworkRequestError && error.status === 409) {
          metrics.clear();
          restarted = true;
          token = undefined;
          offset = 0;
          continue;
        }
        throw error;
      }
      const page: Page = await result.json();
      // Keep the original time zero for each series, even if the zoom
      // does not include that measurement.
      const origins = new Map(page.time_origins?.map(([rid, key, ts]) => [JSON.stringify([rid, key]), ts]));
      const origin = (rid: string, key: string) => {
        if (axis !== 'elapsed') {
          return undefined;
        }
        const ts = origins.get(JSON.stringify([rid, key]));
        if (ts === undefined) {
          throw new Error('Missing relative time origin');
        }
        return ts;
      };
      if ('series' in page) {
        for (const { key, run_id, steps, timestamps, values } of page.series) {
          if (steps.length !== values.length || timestamps.length !== values.length) {
            throw new Error('Invalid metric columns');
          }
          const target: Series = metrics.get(key) ?? { metrics: [] };
          metrics.set(key, target);
          const timeOrigin = origin(run_id, key);
          for (let i = 0; i < values.length; i++) {
            const point: MetricEntity & { run_id: string } = {
              key,
              run_id,
              step: steps[i],
              timestamp: timestamps[i],
              value: Number(values[i]),
            };
            if (timeOrigin !== undefined) {
              point.timeOrigin = timeOrigin;
            }
            target.metrics.push(point);
          }
        }
      } else {
        // A server from before column support may return the default format.
        for (const point of page.metrics) {
          const target: Series = metrics.get(point.key) ?? { metrics: [] };
          metrics.set(point.key, target);
          target.metrics.push({ ...point, value: Number(point.value), timeOrigin: origin(point.run_id, point.key) });
        }
      }
      if (page.next_offset !== undefined && (!range || page.next_offset <= (offset ?? 0))) {
        throw new Error('Invalid metric detail page');
      }
      offset = page.next_offset;
      token = page.next_detail_token;
    } while (offset !== undefined);

    if (scope !== requestScope()) {
      throw new DOMException('Request context changed', 'AbortError');
    }
    requests.forEach(({ key, resolve, reject, signal }) =>
      signal?.aborted
        ? reject(new DOMException('Aborted', 'AbortError'))
        : resolve(metrics.get(key) ?? { metrics: [] }),
    );
  } catch (error) {
    requests.forEach(({ reject }) => reject(error));
  } finally {
    requests.forEach(({ signal }) => signal?.removeEventListener('abort', cancel));
  }
}

/** Collect chart cards mounted in the same React commit without mixing workspaces or zoom ranges. */
export function fetchMetricHistory(
  runIds: string[],
  key: string,
  range?: [number, number],
  signal?: AbortSignal,
  axis?: TimeZoom['axis'],
) {
  const ids = Array.from(new Set(runIds)).sort();
  const scope = requestScope();
  const group = JSON.stringify([scope, ids, range, axis]);
  return new Promise<Series>((resolve, reject) => {
    if (!ids.length) {
      resolve({ metrics: [] });
      return;
    }
    const waiting = queues.get(group) ?? [];
    waiting.push({ key, signal, resolve, reject });
    if (queues.has(group)) {
      return;
    }
    queues.set(group, waiting);
    // Flush after React's commit, before layout and module evaluation can
    // delay the request for another frame.
    queueMicrotask(() => {
      queues.delete(group);
      const live = waiting.filter((entry) => {
        if (entry.signal?.aborted) {
          entry.reject(new DOMException('Aborted', 'AbortError'));
          return false;
        }
        return true;
      });
      const keys = Array.from(new Set(live.map((entry) => entry.key)));
      // At most 100 run IDs per call, 100 keys and 250k returned points.
      for (const subset of chunk(keys, Math.min(100, Math.floor(250 / ids.length)))) {
        void fetchBatch(
          scope,
          ids,
          subset,
          range,
          live.filter((item) => subset.includes(item.key)),
          axis,
        );
      }
    });
  });
}
