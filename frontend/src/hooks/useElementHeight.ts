import { useCallback, useRef, useState } from "react";

/**
 * The rendered height of an element, kept current as it resizes.
 *
 * Returns a callback ref rather than a ref object so it works for an element
 * that mounts later (behind a loading state): the observer attaches when the
 * node appears and detaches when it goes. Height is 0 until measured.
 */
export function useElementHeight<T extends HTMLElement>(): [(node: T | null) => void, number] {
  const [height, setHeight] = useState(0);
  const observerRef = useRef<ResizeObserver | null>(null);

  const ref = useCallback((node: T | null) => {
    observerRef.current?.disconnect();
    observerRef.current = null;
    if (!node) return;
    setHeight(node.clientHeight);
    // ResizeObserver is absent in jsdom and older embedded webviews; the one
    // measurement above is the fallback there.
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(() => setHeight(node.clientHeight));
    observer.observe(node);
    observerRef.current = observer;
  }, []);

  return [ref, height];
}
