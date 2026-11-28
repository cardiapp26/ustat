/**
 * Keeping the active grid cell in view while the keyboard moves it.
 *
 * `scrollIntoView({ block: "nearest" })` treats a cell as visible as soon as
 * it is inside the scroll container, but the grid's header is sticky and so
 * are the row-number and frozen columns: a cell can be "in view" and still sit
 * underneath them. Moving up with the arrow keys walked the selection under
 * the header, row after row, without the grid ever scrolling.
 */

/** A span along one axis, in the scroll container's viewport coordinates. */
export interface Span {
  start: number;
  end: number;
}

/**
 * How far to scroll so `cell` lies inside `clear`, the part of the viewport
 * nothing sticky covers. Zero when it already does. A cell larger than the
 * clear span is aligned to its start, so its beginning stays readable.
 */
export function scrollDeltaToReveal(cell: Span, clear: Span): number {
  if (cell.start < clear.start) return cell.start - clear.start;
  if (cell.end > clear.end) {
    const overshoot = cell.end - clear.end;
    return Math.min(overshoot, cell.start - clear.start);
  }
  return 0;
}

export interface StickyInsets {
  /** Height the sticky header covers at the top of the container. */
  top: number;
  /** Width the sticky row-number and frozen columns cover on the left. */
  left: number;
}

export interface RevealOptions extends StickyInsets {
  /** The cell is itself pinned to the left, so it never needs a horizontal scroll. */
  pinnedHorizontally: boolean;
}

/** Scroll `container` just enough that `cell` clears the sticky header and columns. */
export function revealCell(container: HTMLElement, cell: HTMLElement, options: RevealOptions): void {
  const box = container.getBoundingClientRect();
  const rect = cell.getBoundingClientRect();
  const dy = scrollDeltaToReveal(
    { start: rect.top - box.top, end: rect.bottom - box.top },
    { start: options.top, end: container.clientHeight },
  );
  const dx = options.pinnedHorizontally ? 0 : scrollDeltaToReveal(
    { start: rect.left - box.left, end: rect.right - box.left },
    { start: options.left, end: container.clientWidth },
  );
  if (dy !== 0) container.scrollTop += awayFromZero(dy);
  if (dx !== 0) container.scrollLeft += awayFromZero(dx);
}

/** Scroll `container` horizontally so `headerCell` sits clearly in view past any frozen columns. */
export function revealColumn(
  container: HTMLElement,
  headerCell: HTMLElement,
  options: { left: number; pinnedHorizontally: boolean },
): void {
  if (options.pinnedHorizontally) return;
  const box = container.getBoundingClientRect();
  const rect = headerCell.getBoundingClientRect();
  const clearWidth = Math.max(0, container.clientWidth - options.left);
  const targetLeft = options.left + Math.max(0, (clearWidth - rect.width) / 2);
  const delta = (rect.left - box.left) - targetLeft;
  if (delta !== 0) {
    container.scrollLeft = Math.max(0, container.scrollLeft + Math.round(delta));
  }
}

/** Browsers round scroll offsets; rounding toward zero would leave a sliver of the cell covered. */
function awayFromZero(delta: number): number {
  return delta < 0 ? Math.floor(delta) : Math.ceil(delta);
}

/**
 * The scrollTop that puts row `displayIndex` inside the clear part of the
 * viewport, for a row the virtualised grid has not rendered yet (a jump to the
 * first or last row). Rows are `rowHeight` tall and start below the header, so
 * a row's top edge sits at `displayIndex * rowHeight` once the header's own
 * height is discounted.
 */
export function scrollTopForRow(displayIndex: number, rowHeight: number, current: number, viewport: number, headerHeight: number): number {
  const rowTop = displayIndex * rowHeight;
  const clearHeight = Math.max(rowHeight, viewport - headerHeight);
  if (rowTop < current) return rowTop;
  if (rowTop + rowHeight > current + clearHeight) return rowTop + rowHeight - clearHeight;
  return current;
}
