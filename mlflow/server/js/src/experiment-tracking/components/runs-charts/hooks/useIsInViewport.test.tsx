import { expect, jest, test } from '@jest/globals';
import { act, renderHook } from '@testing-library/react';
import { useIsInViewport } from './useIsInViewport';

test('measures visible cards once, keeps offscreen cards lazy and follows the shared observer', () => {
  const original = window.IntersectionObserver;
  const observe = jest.fn();
  const unobserve = jest.fn();
  let notify: (entries: Partial<IntersectionObserverEntry>[]) => void;
  window.IntersectionObserver = jest.fn().mockImplementation((callback: unknown) => {
    notify = callback as typeof notify;
    return { observe, unobserve };
  }) as unknown as typeof IntersectionObserver;

  const mount = (top: number, measureOnMount: boolean) => {
    const element = document.createElement('div');
    const measure = jest.spyOn(element, 'getBoundingClientRect').mockReturnValue({
      top,
      left: 10,
      bottom: top + 100,
      right: 110,
      width: 100,
      height: 100,
    } as DOMRect);
    const hook = renderHook(() => useIsInViewport<HTMLDivElement>({ measureOnMount }));
    act(() => hook.result.current.setElementRef(element));
    return { ...hook, element, measure };
  };

  try {
    const visible = mount(20, true);
    const offscreen = mount(window.innerHeight + 5, true);
    const ordinary = mount(20, false);
    expect(visible.result.current.isInViewport).toBe(true);
    expect(offscreen.result.current.isInViewport).toBe(false);
    expect(ordinary.result.current.isInViewport).toBe(false);
    expect(ordinary.measure).not.toHaveBeenCalled();
    expect(observe).toHaveBeenCalledTimes(3);

    act(() => {
      notify([
        { target: visible.element, isIntersecting: false },
        { target: offscreen.element, isIntersecting: true },
        { target: ordinary.element, isIntersecting: true },
      ]);
    });
    expect(visible.result.current.isInViewport).toBe(false);
    expect(offscreen.result.current.isInViewport).toBe(true);
    expect(ordinary.result.current.isInViewport).toBe(true);
    visible.rerender();
    expect(visible.measure).toHaveBeenCalledTimes(1);

    visible.unmount();
    offscreen.unmount();
    ordinary.unmount();
    expect(unobserve).toHaveBeenCalledTimes(3);
  } finally {
    window.IntersectionObserver = original;
  }
});
