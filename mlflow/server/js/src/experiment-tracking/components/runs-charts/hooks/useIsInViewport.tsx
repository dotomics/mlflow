import { useEffect, useLayoutEffect, useRef, useState } from 'react';

// Define a module-global observer and a WeakMap on elements to hold callbacks
let sharedObserver: IntersectionObserver | null = null;
const entryCallbackMap = new WeakMap();

const ensureSharedObserverExists = () => {
  if (!sharedObserver) {
    sharedObserver = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        const entryCallback = entryCallbackMap.get(entry.target);
        entryCallback?.(entry.isIntersecting);
      }
    });
  }
};

function observeElement(element: Element, callback: (isIntersecting: boolean) => void) {
  ensureSharedObserverExists();
  entryCallbackMap.set(element, callback);
  sharedObserver?.observe(element);

  return () => {
    if (element) {
      sharedObserver?.unobserve(element);
      entryCallbackMap.delete(element);
    }
  };
}

/**
 * Checks if the element is currently visible within the viewport using IntersectionObserver.
 * If "enabled" is set to false, the returned value will always be true.
 */
export const useIsInViewport = <T extends Element>({
  enabled = true,
  measureOnMount = false,
}: {
  enabled?: boolean;
  measureOnMount?: boolean;
} = {}) => {
  const [element, setElementRef] = useState<T | null>(null);
  const [isInViewport, setIsInViewport] = useState(!enabled);

  const measured = useRef(false);

  // Visible chart cards can start a shared request before the first observer
  // callback. Measure the placeholder only once. The observer remains the
  // authority on subsequent scrolls, including clipping by a nested panel.
  useLayoutEffect(() => {
    if (!enabled || !measureOnMount || !element || measured.current) {
      return;
    }
    measured.current = true;
    const rect = element.getBoundingClientRect();
    if (
      rect.width > 0 &&
      rect.height > 0 &&
      rect.bottom > 0 &&
      rect.right > 0 &&
      rect.top < window.innerHeight &&
      rect.left < window.innerWidth
    ) {
      setIsInViewport(true);
    }
  }, [enabled, element, measureOnMount]);

  useEffect(() => {
    // If the element is not available, do nothing
    if (!element) {
      return;
    }

    // If IntersectionObserver is not available, assume that the element is visible
    if (!window.IntersectionObserver || !enabled) {
      setIsInViewport(true);
      return;
    }

    return observeElement(element, setIsInViewport);
  }, [enabled, element]);

  // When the flag is disabled, deferred result is the same as the regular one
  return { isInViewport, setElementRef };
};
