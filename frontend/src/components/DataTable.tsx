import { useState, useMemo, useRef, useEffect, useLayoutEffect } from "react";
import type { CSSProperties, Dispatch, ReactNode, RefObject, SetStateAction } from "react";
import { createPortal } from "react-dom";
import {
  ArrowDownToLine, ArrowLeftRight, ArrowLeftToLine, ArrowRightToLine, ArrowUpToLine, BookOpen, CalendarDays,
  ClipboardPaste, Copy, CopyMinus, CopyPlus, CornerRightDown, Eraser, Eye, EyeOff, Hash, Lightbulb, ListChecks,
  MapPin, MoveHorizontal, PaintBucket, Pencil, Plus, Replace, Scissors, Shapes, Snowflake, Tags, Trash2, X,
} from "lucide-react";
import { runColumnStructureMutation, useStore } from "../store";
import { revealCell, revealColumn, scrollTopForRow } from "../lib/gridScroll";
import type { CaseCondition, ColMeta, Session } from "../store";
import api from "../api";
import { renameColumn, getColumnBadges, selectCases, getGridRows } from "../api";
import DataDictionaryPanel from "./DataDictionaryPanel";

// ── Kind cycling ───────────────────────────────────────────────────────────────

interface ColumnBadge {
  n_missing: number;
  pct_missing: number;
  // Counted apart from n_missing: a value the sentinel heuristic finds
  // extreme is present data that may be a placeholder (999 for a heart rate)
  // or a real reading (348 for a glucose). Merging the two overstated
  // missingness and hid the observation.
  n_implausible?: number;
  pct_implausible?: number;
  min?: number;
  max?: number;
  n_valid?: number;
  // What the range would be if every flagged value were a placeholder. Only
  // present when something was flagged; shown in the tooltip so both
  // readings are available without the badge asserting either.
  min_excl_flagged?: number;
  max_excl_flagged?: number;
}

/** Keep a range badge to a few characters — the header has no room for
 *  full precision, and the exact bounds are in the tooltip. */
function fmtRange(v: number): string {
  if (!Number.isFinite(v)) return "—";
  if (Number.isInteger(v)) return String(v);
  const abs = Math.abs(v);
  if (abs >= 1000 || abs < 0.01) return v.toExponential(1);
  // Drop trailing zeros so a range does not read "8.10–217.9".
  return String(Number(v.toFixed(abs >= 10 ? 1 : 2)));
}

const KIND_CYCLE: ColMeta["kind"][] = ["numeric", "categorical", "ordinal", "text", "date"];

const KIND_STYLE: Record<string, string> = {
  numeric:     "bg-blue-100 text-blue-700 border-blue-300 hover:bg-blue-200",
  categorical: "bg-orange-100 text-orange-700 border-orange-300 hover:bg-orange-200",
  ordinal:     "bg-teal-100 text-teal-700 border-teal-300 hover:bg-teal-200",
  text:        "bg-gray-100 text-gray-500 border-gray-300 hover:bg-gray-200",
  date:        "bg-purple-100 text-purple-700 border-purple-300 hover:bg-purple-200",
};

const KIND_LABEL: Record<string, string> = {
  numeric: "num", categorical: "cat", ordinal: "ord", text: "txt", date: "date",
};

import { SelectCasesModal } from "./datatable/SelectCasesModal";
import WeightCasesModal from "./datatable/WeightCasesModal";
import SplitFileModal from "./datatable/SplitFileModal";
import { DeduplicateModal } from "./datatable/DeduplicateModal";
import { ValueLabelsModal } from "./datatable/ValueLabelsModal";
import { FormulaFillModal } from "./datatable/FormulaFillModal";
import { FindReplaceModal } from "./datatable/FindReplaceModal";
import { ParseDatesModal } from "./datatable/ParseDatesModal";
import { compareCells, type SortDir } from "../lib/cellSort";
import { dateSortKeys } from "../lib/dateSortKeys";
/** One sort key; the sheet is ordered by `sortKeys[0]`, its ties by `[1]`, and so on. */
type SortKey = { col: string; dir: SortDir };

type ContextMenuAnchor = { x: number; y: number };

const CONTEXT_MENU_MARGIN = 8;

function useViewportContextMenuStyle(
  anchor: ContextMenuAnchor | null,
  menuRef: RefObject<HTMLDivElement | null>,
  fallbackWidth: number,
): CSSProperties {
  const [position, setPosition] = useState({
    left: CONTEXT_MENU_MARGIN,
    top: CONTEXT_MENU_MARGIN,
    // Start tall, not 0 — a 0 here (or a transient innerHeight=0 in PWA/iframe
    // contexts) collapses the menu to ~nothing, so it looks like it closes the
    // instant you try to click an item.
    maxHeight: 9999,
  });

  useLayoutEffect(() => {
    if (!anchor) return;

    const updatePosition = () => {
      const menu = menuRef.current;
      const viewportWidth = window.innerWidth || document.documentElement.clientWidth || 1024;
      // innerHeight can briefly report 0 in embedded/PWA/iframe contexts; fall
      // back to the document height and never clamp below a usable minimum.
      const viewportHeight = window.innerHeight || document.documentElement.clientHeight || 768;
      const maxHeight = Math.max(200, viewportHeight - CONTEXT_MENU_MARGIN * 2);
      const menuWidth = menu?.offsetWidth || fallbackWidth;
      const menuHeight = Math.min(
        menu?.scrollHeight || menu?.offsetHeight || maxHeight,
        maxHeight,
      );

      const preferredLeft =
        anchor.x + menuWidth <= viewportWidth - CONTEXT_MENU_MARGIN
          ? anchor.x
          : anchor.x - menuWidth;
      const left = Math.max(
        CONTEXT_MENU_MARGIN,
        Math.min(preferredLeft, viewportWidth - menuWidth - CONTEXT_MENU_MARGIN),
      );

      const spaceBelow = viewportHeight - CONTEXT_MENU_MARGIN - anchor.y;
      const spaceAbove = anchor.y - CONTEXT_MENU_MARGIN;
      let top: number;
      if (menuHeight <= spaceBelow) {
        top = anchor.y;
      } else if (menuHeight <= spaceAbove) {
        top = anchor.y - menuHeight;
      } else {
        top = CONTEXT_MENU_MARGIN;
      }

      setPosition((current) =>
        current.left === left &&
        current.top === top &&
        current.maxHeight === maxHeight
          ? current
          : { left, top, maxHeight },
      );
    };

    updatePosition();
    window.addEventListener("resize", updatePosition);

    // ResizeObserver is absent in jsdom and in older embedded webviews — the
    // same reason the row virtualisation below guards its use. Unguarded, an
    // environment without it does not merely lose the repositioning: the
    // constructor throws while the menu is mounting and the context menu
    // never opens at all. The single position measurement above already
    // happened, so the menu is placed correctly either way.
    const resizeObserver = typeof ResizeObserver !== "undefined"
      ? new ResizeObserver(updatePosition)
      : null;
    const mutationObserver = typeof MutationObserver !== "undefined"
      ? new MutationObserver(updatePosition)
      : null;
    if (menuRef.current) {
      resizeObserver?.observe(menuRef.current);
      mutationObserver?.observe(menuRef.current, { childList: true, subtree: true });
    }

    return () => {
      window.removeEventListener("resize", updatePosition);
      resizeObserver?.disconnect();
      mutationObserver?.disconnect();
    };
  }, [anchor, fallbackWidth, menuRef]);

  return {
    ...position,
    maxWidth: `calc(100vw - ${CONTEXT_MENU_MARGIN * 2}px)`,
    overflowY: "auto",
    overscrollBehavior: "contain",
    scrollbarGutter: "stable",
  };
}

const MENU_ITEM_CLS =
  "w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2";

const MENU_ICON_CLS = "w-3.5 h-3.5 shrink-0 text-gray-400";

const FILL_ITEM_CLS = "w-full text-left px-3 py-1 text-xs text-gray-700 hover:bg-amber-50";

/** Small caption that opens a section of the column context menu. */
function MenuSection({ label }: { label: string }) {
  return (
    <div className="mt-1 border-t border-gray-100 px-3 pt-1.5 pb-0.5 text-[10px] uppercase tracking-wide text-gray-400 select-none">
      {label}
    </div>
  );
}

const SUBMENU_W = 192;

/** Width of the column context menu (Tailwind w-56). */
const COLUMN_MENU_W = 224;

/** One collapsible group in the column context menu. The menu had grown to ~20
 *  flat items; each group opens its items in a flyout on hover so the top level
 *  stays short.
 *
 *  The flyout is PORTALLED to <body>: the menu sets `overflow-y: auto`, and CSS
 *  makes that clip the x-axis too, so a nested absolute flyout was invisible.
 *  Portalling also means the flyout isn't a DOM descendant of the button, hence
 *  the small close delay (so the pointer can travel between the two) and the
 *  `data-colmenu-flyout` marker the outside-click handler looks for.
 *  `flip` opens leftwards when the menu sits near the right viewport edge. */
function ColMenuGroup({
  label, icon, groupKey, activeKey, setActiveKey, flip, tone = "default", children,
}: {
  label: string;
  icon?: ReactNode;
  groupKey: string;
  activeKey: string | null;
  setActiveKey: Dispatch<SetStateAction<string | null>>;
  flip: boolean;
  tone?: "default" | "amber";
  children: ReactNode;
}) {
  const open = activeKey === groupKey;
  const btnRef = useRef<HTMLButtonElement>(null);
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null);
  const closeTimer = useRef<number | null>(null);

  const cancelClose = () => {
    if (closeTimer.current !== null) { window.clearTimeout(closeTimer.current); closeTimer.current = null; }
  };
  const openNow = () => { cancelClose(); setActiveKey(groupKey); };
  const scheduleClose = () => {
    cancelClose();
    closeTimer.current = window.setTimeout(() => {
      // Only close if THIS group is still the open one — otherwise a pending
      // timer from the group we just left would slam shut the one the pointer
      // has already moved on to.
      setActiveKey((prev) => (prev === groupKey ? null : prev));
    }, 140);
  };
  useEffect(() => cancelClose, []);

  /* eslint-disable react-hooks/set-state-in-effect -- positioning a portal
     requires a synchronous DOM measurement before paint; this is the documented
     "synchronize with an external system" use of an effect. */
  useLayoutEffect(() => {
    if (!open || !btnRef.current) { setPos(null); return; }
    const btn = btnRef.current.getBoundingClientRect();
    // Anchor to the MENU's edge, not the button's: the menu reserves a
    // scrollbar gutter, so the button stops short and the flyout would overlap
    // the menu's border.
    const menuEl = btnRef.current.closest('[role="menu"]');
    const menuBox = menuEl ? menuEl.getBoundingClientRect() : btn;
    const left = Math.max(
      4,
      Math.min(
        flip ? menuBox.left - SUBMENU_W - 4 : menuBox.right + 4,
        window.innerWidth - SUBMENU_W - 4
      )
    );
    setPos({ top: Math.max(4, btn.top), left });
  }, [open, flip]);
  /* eslint-enable react-hooks/set-state-in-effect */

  return (
    <div className="relative" onMouseEnter={openNow} onMouseLeave={scheduleClose}>
      <button
        ref={btnRef}
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        className={`w-full text-left px-3 py-1.5 text-xs flex items-center justify-between gap-2 ${
          tone === "amber"
            ? "text-amber-700 hover:bg-amber-50"
            : "text-gray-700 hover:bg-gray-50"
        } ${open ? (tone === "amber" ? "bg-amber-50" : "bg-gray-50") : ""}`}
      >
        <span className="flex items-center gap-2">{icon}{label}</span>
        <span className="text-gray-400 text-[10px]">▸</span>
      </button>
      {open && pos && createPortal(
        <div
          role="menu"
          data-colmenu-flyout=""
          onMouseEnter={openNow}
          onMouseLeave={scheduleClose}
          className="fixed z-[60] overflow-y-auto bg-white border border-gray-200 rounded-xl shadow-xl py-1"
          style={{
            top: pos.top,
            left: pos.left,
            width: SUBMENU_W,
            maxHeight: `calc(100vh - ${pos.top + 8}px)`,
          }}
        >
          {children}
        </div>,
        document.body
      )}
    </div>
  );
}

export default function DataTable() {
  const session = useStore((s) => s.session);
  if (!session) return null;
  return <DataTableBody session={session} />;
}

function DataTableBody({ session }: { session: Session }) {
  const updateColumnKind = useStore((s) => s.updateColumnKind);
  const updatePreviewCell = useStore((s) => s.updatePreviewCell);
  const reorderColumns   = useStore((s) => s.reorderColumns);
  const removeSessionColumns = useStore((s) => s.removeSessionColumns);
  const caseFilter       = useStore((s) => s.caseFilter);
  const caseWeight       = useStore((s) => s.caseWeight);
  const splitFile        = useStore((s) => s.splitFile);
  const dataTableFocusColumn = useStore((s) => s.dataTableFocusColumn);
  const setDataTableFocusColumn = useStore((s) => s.setDataTableFocusColumn);
  // Set, not array: this is consulted once per rendered row.
  // Optional on the wire: a session restored from a saved file carries the
  // conditions without the counts the server computes when the filter runs.
  const unloadedExcluded = caseFilter?.excludedBeyondPreview ?? 0;

  const excludedRows = useMemo(
    () => new Set(caseFilter?.excludedRows ?? []),
    [caseFilter],
  );
  const setCaseFilter    = useStore((s) => s.setCaseFilter);
  const undo             = useStore((s) => s.undo);
  const redo             = useStore((s) => s.redo);
  const undoLen          = useStore((s) => s.undoDepth);
  const redoLen          = useStore((s) => s.redoDepth);
  const columnDecimals   = useStore((s) => s.columnDecimals);
  const setColumnDecimals = useStore((s) => s.setColumnDecimals);
  const clearColumnDecimals = useStore((s) => s.clearColumnDecimals);

  // Most recent sort first. SPSS semantics: a sort physically reorders the
  // cases, so sorting a second column reorders the sheet it finds and ties in
  // the new key keep the order the previous sort left them in. Keeping every
  // key, newest primary, is that same composition of stable sorts.
  const [sortKeys,    setSortKeys]    = useState<SortKey[]>([]);
  const sortCol = sortKeys[0]?.col ?? null;
  const [filters,     setFilters]     = useState<Record<string, string>>({});
  const [showFilters, setShowFilters] = useState(false);
  // SPSS offers "filter out" (the case stays, struck through) and "delete
  // unselected". This is the third, non-destructive reading of the same wish:
  // the excluded rows drop out of the view only, so a sort, a column filter or
  // a copy covers the selection alone, and the data underneath is untouched.
  const [hideUnselected, setHideUnselected] = useState(false);
  const [editCell,       setEditCell]      = useState<{ rowIdx: number; col: string } | null>(null);
  const [editValue,      setEditValue]     = useState("");
  const [saving,         setSaving]        = useState(false);
  const [showMissingOnly, setShowMissingOnly] = useState(false);
  const [showSelectCases, setShowSelectCases] = useState(false);
  const [showWeightCases, setShowWeightCases] = useState(false);
  const [showSplitFile, setShowSplitFile] = useState(false);
  const [showDedupe,      setShowDedupe]      = useState(false);
  const [showDictionary,  setShowDictionary]  = useState(false);

  // Drag & drop column reordering
  const [dragIdx,  setDragIdx]  = useState<number | null>(null);
  const [dropIdx,  setDropIdx]  = useState<number | null>(null);

  // Frozen (pinned-left) columns. `#` row-number column is always pinned.
  // `frozenCount` = number of leading data columns to freeze.
  const [frozenCount, setFrozenCount] = useState(0);
  const HASH_COL_W = 30;       // width of `#` (row-number) column — kept narrow
  const FROZEN_COL_W = 150;    // forced width per frozen data column
  const frozenLeft = (colIdx: number) => HASH_COL_W + colIdx * FROZEN_COL_W;
  const isFrozenCol = (colIdx: number) => colIdx < frozenCount;
  // Clamp frozenCount when columns are deleted
  useEffect(() => {
    const n = session?.columns.length ?? 0;
    setFrozenCount((c) => Math.min(c, n));
  }, [session?.columns.length]);

  // Column rename
  const [renameCol, setRenameCol] = useState<string | null>(null);
  const [renameVal, setRenameVal] = useState("");
  const renameRef = useRef<HTMLInputElement>(null);

  // Hover tooltip for a truncated column name. The header is narrow and long
  // names are clipped, so the full text is otherwise unreadable anywhere. It
  // is position:fixed because the grid scrolls inside overflow-auto, which
  // would clip anything positioned within the cell.
  const [nameTip, setNameTip] = useState<{ text: string; x: number; y: number } | null>(null);

  // Right-click context menu (columns)
  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number; col: string } | null>(null);
  const [openSub, setOpenSub] = useState<string | null>(null);  // expanded submenu group
  const [fillMode, setFillMode] = useState<string | null>(null);
  const [fillVal, setFillVal] = useState("");
  // The formula gets its own dialog rather than a box in the menu: building
  // an expression means clicking across a column list and a keypad, and a
  // menu closes on the first stray pointer move.
  const [formulaFor, setFormulaFor] = useState<string | null>(null);
  const [formulaBusy, setFormulaBusy] = useState(false);
  const [formulaErr, setFormulaErr] = useState<string | null>(null);
  const ctxRef = useRef<HTMLDivElement>(null);
  const fillRef = useRef<HTMLInputElement>(null);

  // Value labels editor
  const [valueLabelCol, setValueLabelCol] = useState<string | null>(null);
  const [findReplaceCol, setFindReplaceCol] = useState<string | null>(null);
  const [parseDateCol, setParseDateCol] = useState<string | null>(null);
  const [valueLabelDraft, setValueLabelDraft] = useState<Record<string, string>>({});

  // Analysis-exclude flag + move-to-position + name-suggestion modals
  const setColumnAnalysisExcluded = useStore((s) => s.setColumnAnalysisExcluded);
  const [moveCol, setMoveCol] = useState<string | null>(null);
  const [suggestOpen, setSuggestOpen] = useState(false);
  const [suggestDraft, setSuggestDraft] = useState<Record<string, string>>({});  // col → target name (editable)
  const [suggestAccept, setSuggestAccept] = useState<Record<string, boolean>>({});
  const [suggestBusy, setSuggestBusy] = useState(false);

  // Multi-cell selection
  const [selectedCells, setSelectedCells] = useState<Set<string>>(new Set());
  const [selAnchor, setSelAnchor] = useState<{ row: number; col: string } | null>(null);
  const [selFocus, setSelFocus] = useState<{ row: number; col: string } | null>(null);
  // Whichever row the user is working in: the cell being edited, else the
  // selection's focus, else its anchor.
  const activeRow = editCell?.rowIdx ?? selFocus?.row ?? selAnchor?.row ?? null;
  const gridRef = useRef<HTMLDivElement>(null);
  const dragSelectingRef = useRef(false);
  const dragAnchorRef = useRef<{ row: number; col: string } | null>(null);
  const dragAdditiveRef = useRef(false);
  const dragBaseSelectionRef = useRef<Set<string>>(new Set());

  // Right-click context menu (cells)
  const [cellCtx, setCellCtx] = useState<{ x: number; y: number; row: number; col: string } | null>(null);
  const cellCtxRef = useRef<HTMLDivElement>(null);

  // "Convert value" / "Fill blanks with" on a cell selection. Both write one
  // value into the selection; they differ only in which cells they touch, so
  // they share a dialog and an endpoint.
  const [cellOp, setCellOp] = useState<
    { kind: "convert" | "fill"; x: number; y: number } | null
  >(null);
  const [cellOpFrom, setCellOpFrom] = useState("");
  const [cellOpTo, setCellOpTo] = useState("");
  const [cellOpBusy, setCellOpBusy] = useState(false);
  const cellOpRef = useRef<HTMLDivElement>(null);

  // Right-click context menu (rows)
  const [rowCtx, setRowCtx] = useState<{ x: number; y: number; idx: number } | null>(null);
  const rowCtxRef = useRef<HTMLDivElement>(null);
  // Range spec typed into the row context menu ("100-500, 750")
  const [rowRangeInput, setRowRangeInput] = useState("");
  // Range spec typed into the column context menu ("3-10, 15")
  const [colRangeInput, setColRangeInput] = useState("");
  const columnMenuStyle = useViewportContextMenuStyle(ctxMenu, ctxRef, COLUMN_MENU_W);
  // Flyouts open rightwards by default; near the right edge there isn't room
  // for menu (192) + submenu (192), so flip them to the left instead.
  const subFlip = ctxMenu !== null
    && typeof window !== "undefined"
    && ctxMenu.x + COLUMN_MENU_W + SUBMENU_W > window.innerWidth;
  const cellMenuStyle = useViewportContextMenuStyle(cellCtx, cellCtxRef, 192);
  const rowMenuStyle = useViewportContextMenuStyle(rowCtx, rowCtxRef, 176);

  const inputRef   = useRef<HTMLInputElement>(null);
  const committingCellsRef = useRef<Set<string>>(new Set());

  // Paste notification
  const [pasteMsg, setPasteMsg] = useState<string | null>(null);

  // Bulk tick-and-delete: checkboxes in the row gutter and column headers.
  // checkedRows holds ORIGINAL (backend-positional) row indices; checkedCols
  // holds column names. Kept separate from the cell-selection Set above.
  const [checkedRows, setCheckedRows] = useState<Set<number>>(new Set());
  const [checkedCols, setCheckedCols] = useState<Set<string>>(new Set());

  useEffect(() => {
    if (editCell) setTimeout(() => inputRef.current?.focus(), 0);
  }, [editCell]);

  useEffect(() => {
    setSortKeys([]); setFilters({}); setShowMissingOnly(false); setSelectedCells(new Set());
    setHideUnselected(false);
    setSelAnchor(null); setSelFocus(null);
  }, [session?.session_id]);

  const { preview, columns } = session;

  type IndexedRow = Record<string, unknown> & { _idx: number };
  const indexedRows = useMemo(
    () => preview.map((row, idx): IndexedRow => ({ ...row, _idx: idx })),
    [preview]
  );

  // Per-column missing counts (computed once over full preview)
  // Per-column facts computed by the server over the whole dataframe. The
  // grid's own `preview` stops at 2000 rows, so anything derived from it
  // describes the top of the file rather than the column.
  const dataVersion = useStore((s) => s.dataVersion);
  const [columnBadges, setColumnBadges] = useState<Record<string, ColumnBadge>>({});
  const [badgeRows, setBadgeRows] = useState(0);
  useEffect(() => {
    const sid = session?.session_id;
    if (!sid) { setColumnBadges({}); setBadgeRows(0); return; }
    let cancelled = false;
    getColumnBadges(sid)
      .then((res) => {
        if (cancelled) return;
        setColumnBadges(res.data?.columns ?? {});
        setBadgeRows(Number(res.data?.n_rows ?? 0));
      })
      // Non-fatal: the header falls back to preview-derived counts and simply
      // shows no range.
      .catch(() => { if (!cancelled) { setColumnBadges({}); setBadgeRows(0); } });
    return () => { cancelled = true; };
  }, [session?.session_id, dataVersion]);

  // Excluded rows are POSITIONS, so deleting or adding a row shifts every one
  // below it and the marks would point at the wrong records — the filter
  // itself stays correct, since its conditions are evaluated on values, but
  // the shading would quietly lie about which rows they picked. Re-ask the
  // server whenever the data changes under it.
  const filterConditionsKey = caseFilter ? JSON.stringify(caseFilter.conditions) : null;
  useEffect(() => {
    if (!session || !filterConditionsKey) return;
    const conditions = JSON.parse(filterConditionsKey) as CaseCondition[];
    let cancelled = false;
    void selectCases(session.session_id, conditions, true)
      .then((res) => {
        if (cancelled) return;
        setCaseFilter({
          conditions,
          selected: res.data.selected,
          total: res.data.total,
          excludedRows: res.data.excluded_rows ?? [],
          excludedBeyondPreview: res.data.excluded_beyond_preview ?? 0,
        });
      })
      .catch(() => { /* the banner keeps the last known counts */ });
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session?.session_id, dataVersion, filterConditionsKey]);

  // Clearing Select Cases leaves the toggle stranded: it would sit on, hiding
  // nothing, until the next filter made rows vanish without the user asking.
  useEffect(() => {
    if (!caseFilter && hideUnselected) setHideUnselected(false);
  }, [caseFilter, hideUnselected]);

  const missingCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const col of columns) {
      counts[col.name] = preview.filter(
        (row) => row[col.name] === null || row[col.name] === undefined || row[col.name] === ""
      ).length;
    }
    return counts;
  }, [preview, columns]);

  const resolvedMissingCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const col of columns) {
      counts[col.name] = columnBadges[col.name]?.n_missing ?? missingCounts[col.name] ?? 0;
    }
    return counts;
  }, [columnBadges, columns, missingCounts]);

  const totalMissingRows = useMemo(
    () => indexedRows.filter((row) =>
      columns.some((col) => row[col.name] === null || row[col.name] === undefined || row[col.name] === "")
    ).length,
    [indexedRows, columns]
  );

  const filtered = useMemo(() => {
    const hasFilters = Object.values(filters).some(Boolean);
    let rows = indexedRows;

    if (showMissingOnly) {
      rows = rows.filter((row) =>
        columns.some((col) => row[col.name] === null || row[col.name] === undefined || row[col.name] === "")
      );
    }

    if (hideUnselected && excludedRows.size > 0) {
      rows = rows.filter((row) => !excludedRows.has(row._idx));
    }

    if (!hasFilters) return rows;
    return rows.filter((row) =>
      columns.every((col) => {
        const f = filters[col.name];
        if (!f) return true;
        const cell = row[col.name];
        if (cell === null || cell === undefined) return f === "";
        return String(cell).toLowerCase().includes(f.toLowerCase());
      })
    );
  }, [indexedRows, filters, columns, showMissingOnly, hideUnselected, excludedRows]);

  // Date columns sort chronologically. Keys come from the whole preview, not
  // the filtered rows, so day-first versus month-first is decided on the
  // column and cannot flip when a filter changes which rows are left.
  const dateKeysByCol = useMemo(() => {
    const out = new Map<string, Map<string, number>>();
    for (const { col } of sortKeys) {
      if (columns.find((c) => c.name === col)?.kind === "date") {
        out.set(col, dateSortKeys(indexedRows.map((r) => r[col])));
      }
    }
    return out;
  }, [sortKeys, columns, indexedRows]);

  // `preview` (and everything derived from it above — indexedRows, filtered,
  // dateKeysByCol) is capped at PREVIEW_ROWS server-side. For a file that fits
  // inside that cap, `preview` already IS the whole file and the client-side
  // sort/filter/missing-only below is exact. For a bigger file, sort/filter/
  // missing-only need to run over rows the client never received — ask the
  // server, which runs the same predicates over the full in-memory frame
  // (routers/session.py: /grid_rows) and hands back a page plus the true
  // matched count.
  const needsServerGrid = session.rows > preview.length &&
    (sortKeys.length > 0 || Object.values(filters).some(Boolean) || showMissingOnly);

  const [serverGrid, setServerGrid] = useState<{
    rows: Record<string, unknown>[];
    positions: number[];
    matchedTotal: number;
    truncated: boolean;
  } | null>(null);
  const [serverGridLoading, setServerGridLoading] = useState(false);

  useEffect(() => {
    const sid = session?.session_id;
    if (!needsServerGrid || !sid) { setServerGrid(null); setServerGridLoading(false); return; }
    let cancelled = false;
    setServerGridLoading(true);
    // Debounced: a text filter fires this on every keystroke otherwise.
    const timer = setTimeout(() => {
      getGridRows(sid, {
        sort: sortKeys,
        filters,
        missing_only: showMissingOnly,
        hide_unselected: hideUnselected,
      })
        .then((res) => {
          if (cancelled) return;
          setServerGrid({
            rows: res.data.rows,
            positions: res.data.positions,
            matchedTotal: res.data.matched_total,
            truncated: res.data.truncated,
          });
        })
        // Non-fatal: falls back to the preview-only client path below, same
        // as the column-badges fetch above.
        .catch(() => { if (!cancelled) setServerGrid(null); })
        .finally(() => { if (!cancelled) setServerGridLoading(false); });
    }, 300);
    return () => { cancelled = true; clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [needsServerGrid, session?.session_id, dataVersion, JSON.stringify(sortKeys), JSON.stringify(filters), showMissingOnly, hideUnselected]);

  const displayRows = useMemo(() => {
    if (needsServerGrid && serverGrid) {
      return serverGrid.rows.map((row, i): IndexedRow => ({ ...row, _idx: serverGrid.positions[i] }));
    }
    if (sortKeys.length === 0) return filtered;
    return [...filtered].sort((a, b) => {
      // Select Cases rows are not part of the sort. Ordering them in among the
      // selected ones scatters the cases the filter just set aside back
      // through the sheet, and the selection stops reading as a selection —
      // the user asked for "the selected cases, by name" and got every case by
      // name with some of them faded. They sink to the bottom instead, in
      // their original order, so the sorted block above them IS the selection.
      const aOut = excludedRows.has(a._idx), bOut = excludedRows.has(b._idx);
      if (aOut !== bOut) return aOut ? 1 : -1;
      if (aOut && bOut) return a._idx - b._idx;
      for (const { col, dir } of sortKeys) {
        const cmp = compareCells(a[col], b[col], dir, dateKeysByCol.get(col));
        if (cmp !== 0) return cmp;
      }
      return 0;
    });
  }, [needsServerGrid, serverGrid, filtered, sortKeys, excludedRows, dateKeysByCol]);

  // ── Row virtualisation ──────────────────────────────────────────────────
  // A 1000 x 125 sheet is 126,000 <td>s and ~256k DOM nodes; rendering them
  // all took ~5.8s before the grid became usable (the upload itself is 0.4s).
  // Rows are a uniform 33px, so a fixed-height window is exact — but only
  // because the cells below are forced to one line. A wrapping cell (a free-text
  // note column is the usual culprit) makes the real row taller than ROW_H, so
  // padTop + rendered + padBottom stops matching the scroll height. The
  // container then resizes under its own scrollbar as rows swap in and out, the
  // browser clamps scrollTop, and the grid judders and snaps back to the same
  // rows instead of scrolling. Hence `truncate` and a fixed row height, not a
  // comment asking for one.
  const ROW_H = 33;
  // Wide enough for a sentence, narrow enough that one long note cannot push
  // every other column off screen.
  const CELL_MAX_W = 260;
  const VIRTUALIZE_ABOVE = 150;
  const OVERSCAN = 12;

  const scrollRef = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [viewportH, setViewportH] = useState(0);

  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const measure = () => setViewportH(el.clientHeight);
    measure();
    // ResizeObserver is absent in jsdom and older embedded webviews; a single
    // measurement is a fine fallback there.
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Coalesce scroll events into one state update per frame.
  const rafRef = useRef<number | null>(null);
  const onGridScroll = () => {
    const el = scrollRef.current;
    if (!el || rafRef.current != null) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null;
      setScrollTop(el.scrollTop);
    });
  };
  useEffect(() => () => { if (rafRef.current != null) cancelAnimationFrame(rafRef.current); }, []);

  const virtualized = displayRows.length > VIRTUALIZE_ABOVE;
  const { startIdx, endIdx } = useMemo(() => {
    if (!virtualized) return { startIdx: 0, endIdx: displayRows.length };
    const visible = Math.ceil((viewportH || 800) / ROW_H);
    const first = Math.max(0, Math.floor(scrollTop / ROW_H) - OVERSCAN);
    return { startIdx: first, endIdx: Math.min(displayRows.length, first + visible + OVERSCAN * 2) };
  }, [virtualized, displayRows.length, viewportH, scrollTop]);

  const visibleRows = useMemo(
    () => (virtualized ? displayRows.slice(startIdx, endIdx) : displayRows),
    [virtualized, displayRows, startIdx, endIdx],
  );
  const padTop = virtualized ? startIdx * ROW_H : 0;
  const padBottom = virtualized ? (displayRows.length - endIdx) * ROW_H : 0;

  // A filter/sort change can leave the window scrolled past the new end.
  useEffect(() => {
    const el = scrollRef.current;
    if (el && el.scrollTop > displayRows.length * ROW_H) el.scrollTop = 0;
  }, [displayRows.length]);

  useEffect(() => {
    if (renameCol) setTimeout(() => renameRef.current?.focus(), 0);
  }, [renameCol]);

  // Keep the bulk-delete selections from going stale. Row indices are
  // positional, so any change to the row COUNT (add/delete/undo) invalidates
  // them — drop the row ticks. Column ticks survive as long as the column
  // still exists, so prune to current columns rather than clearing outright.
  useEffect(() => { setCheckedRows(new Set()); }, [session?.session_id, preview.length]);
  useEffect(() => {
    setCheckedCols((prev) => {
      const valid = new Set(columns.map((c) => c.name));
      const next = new Set([...prev].filter((name) => valid.has(name)));
      return next.size === prev.size ? prev : next;
    });
  }, [session?.session_id, columns]);

  const [focusedCol, setFocusedCol] = useState<string | null>(null);
  const focusRafRef = useRef<number | null>(null);
  const focusTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Jump to and briefly highlight a column requested from another tab (e.g.
  // Summary). Consume the store field immediately so later re-renders or
  // re-sorts never yank the scrollbar back.
  useEffect(() => {
    if (!dataTableFocusColumn) return;
    const targetName = dataTableFocusColumn;
    const colIdx = columns.findIndex((c) => c.name === targetName);
    setDataTableFocusColumn(null);
    if (colIdx < 0) return;

    const pinned = colIdx < frozenCount;
    const clearLeft = HASH_COL_W + frozenCount * FROZEN_COL_W;
    if (focusRafRef.current !== null) cancelAnimationFrame(focusRafRef.current);
    focusRafRef.current = requestAnimationFrame(() => {
      focusRafRef.current = null;
      const container = scrollRef.current;
      const th = container?.querySelector<HTMLElement>(`[data-grid-header-col="${colIdx}"]`);
      if (container && th) {
        revealColumn(container, th, { left: clearLeft, pinnedHorizontally: pinned });
      }
      setFocusedCol(targetName);
      if (focusTimerRef.current !== null) clearTimeout(focusTimerRef.current);
      focusTimerRef.current = setTimeout(() => {
        focusTimerRef.current = null;
        setFocusedCol((cur) => (cur === targetName ? null : cur));
      }, 3000);
    });
  }, [dataTableFocusColumn, columns, frozenCount, setDataTableFocusColumn]);

  useEffect(() => () => {
    if (focusRafRef.current !== null) cancelAnimationFrame(focusRafRef.current);
    if (focusTimerRef.current !== null) clearTimeout(focusTimerRef.current);
  }, []);

  // Never reopen the column menu with a stale submenu expanded.
  useEffect(() => { setOpenSub(null); }, [ctxMenu?.col, ctxMenu?.x, ctxMenu?.y]);

  // Close context menus on outside click
  useEffect(() => {
    if (!ctxMenu && !rowCtx && !cellCtx && !cellOp) return;
    const handler = (e: MouseEvent) => {
      // Submenu flyouts are portalled to <body>, so they're outside ctxRef —
      // without this the menu would close on mousedown and the click would
      // never reach the flyout's button.
      if ((e.target as Element | null)?.closest?.("[data-colmenu-flyout]")) return;
      if (ctxMenu && ctxRef.current && !ctxRef.current.contains(e.target as Node)) setCtxMenu(null);
      if (rowCtx && rowCtxRef.current && !rowCtxRef.current.contains(e.target as Node)) setRowCtx(null);
      if (cellCtx && cellCtxRef.current && !cellCtxRef.current.contains(e.target as Node)) setCellCtx(null);
      // The dialog owns text inputs, so only a click genuinely outside it
      // closes — otherwise selecting text inside would dismiss the thing
      // being typed into.
      if (cellOp && cellOpRef.current && !cellOpRef.current.contains(e.target as Node)) setCellOp(null);
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [ctxMenu, rowCtx, cellCtx, cellOp]);

  // Bump undo depth after each backend mutation
  const bumpUndo = (bumpDataVersion = true) => useStore.setState((s) => ({
    undoDepth: s.undoDepth + 1,
    redoDepth: 0,
    columnMutationRedo: [],
    dataVersion: s.dataVersion + (bumpDataVersion ? 1 : 0),
  }));

  const commitColumnReorder = (fromIndex: number, toIndex: number) => {
    void reorderColumns(fromIndex, toIndex).catch((error: unknown) => {
      const detail =
        (error as { response?: { data?: { detail?: string } } })?.response?.data?.detail
        ?? (error instanceof Error ? error.message : String(error));
      alert(`Reorder failed: ${detail}`);
    });
  };

  const deleteColumn = async (colName: string) => {
    if (!session) return;

    const sessionId = session.session_id;
    setCtxMenu(null);
    try {
      await runColumnStructureMutation(sessionId, async () => {
        const res = await api.delete(
          `/api/compute/${sessionId}/column/${encodeURIComponent(colName)}`,
        );
        if (useStore.getState().session?.session_id !== sessionId) return;
        useStore.getState().removeSessionColumn(colName, res.data.case_filter);
        bumpUndo(false);
      });
    } catch { /* ignore */ }
  };

  const copyRow = (rowIdx: number) => {
    if (!session) return;
    setRowCtx(null);
    const row = preview[rowIdx];
    if (!row) return;
    const headers = columns.map((c) => c.name);
    const vals = headers.map((h) => String(row[h] ?? ""));
    const tsv = headers.join("\t") + "\n" + vals.join("\t");
    navigator.clipboard.writeText(tsv).catch(() => {});
  };

  const copyColumn = async (colName: string) => {
    if (!session) return;
    setCtxMenu(null);
    try {
      // Pull the WHOLE column from the backend: `preview` is capped at 2000
      // rows, so copying from it silently truncated bigger datasets.
      const res = await api.get(
        `/api/compute/${session.session_id}/column_values/${encodeURIComponent(colName)}`
      );
      const values = (res.data.values as unknown[]).map((v) => (v === null || v === undefined ? "" : String(v)));
      await navigator.clipboard.writeText(colName + "\n" + values.join("\n"));
      setPasteMsg(`Column "${colName}" copied (${values.length} values)`);
      setTimeout(() => setPasteMsg(null), 2500);
    } catch {
      // Previously this failed silently, so a denied clipboard looked like a
      // broken menu item.
      setPasteMsg("Copy failed — clipboard access was denied");
      setTimeout(() => setPasteMsg(null), 3500);
    }
  };

  /** Paste the clipboard as a NEW column (the paste side of "Copy column").
   *  Works across windows/sessions since the clipboard is the only channel. */
  const pasteColumn = async (afterCol?: string) => {
    if (!session) return;
    setCtxMenu(null);
    try {
      const text = await navigator.clipboard.readText();
      const body = text.replace(/\r\n?/g, "\n").replace(/\n+$/, "");
      if (!body.trim()) {
        setPasteMsg("Clipboard is empty");
        setTimeout(() => setPasteMsg(null), 3000);
        return;
      }
      const lines = body.split("\n");
      if (lines.some((l) => l.includes("\t"))) {
        setPasteMsg("Clipboard holds multiple columns — select a cell and press Ctrl/Cmd+V instead");
        setTimeout(() => setPasteMsg(null), 4000);
        return;
      }
      if (lines.length < 2) {
        setPasteMsg("Clipboard needs a header line plus values to paste as a column");
        setTimeout(() => setPasteMsg(null), 4000);
        return;
      }
      // "Copy column" always writes the name on the first line.
      const [rawName, ...values] = lines;
      let name = rawName.trim() || "PASTED";
      const existing = new Set(columns.map((c) => c.name));
      if (existing.has(name)) {
        let i = 2;
        while (existing.has(`${name}_${i}`)) i++;
        name = `${name}_${i}`;
      }
      const position = afterCol ? columns.findIndex((c) => c.name === afterCol) + 1 : -1;
      const res = await api.post(`/api/compute/${session.session_id}/paste_column`, { name, values, position });
      const refresh = await api.get(`/api/stats/${session.session_id}/refresh`);
      useStore.getState().setSession({ ...session, ...refresh.data }); bumpUndo();
      const { n_truncated: truncated, n_padded: padded } = res.data;
      const note = truncated ? ` · ${truncated} extra value${truncated > 1 ? "s" : ""} dropped`
                 : padded    ? ` · ${padded} row${padded > 1 ? "s" : ""} left blank`
                 : "";
      setPasteMsg(`Column "${name}" pasted${note}`);
      setTimeout(() => setPasteMsg(null), 4000);
    } catch (err: unknown) {
      setPasteMsg((err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ?? "Paste column failed");
      setTimeout(() => setPasteMsg(null), 3500);
    }
  };

  const addRow = async (position: number) => {
    if (!session) return;
    setRowCtx(null);
    try {
      await api.post(`/api/compute/${session.session_id}/add_row`, { position });
      const res = await api.get(`/api/stats/${session.session_id}/refresh`);
      useStore.getState().setSession({ ...session, ...res.data }); bumpUndo();
    } catch { /* ignore */ }
  };

  const addColumn = async (position?: number) => {
    if (!session) return;
    const name = prompt("New column name:");
    const trimmed = name?.trim();
    if (!trimmed) return;
    // Client-side duplicate guard so the user sees the conflict before the
    // round-trip; backend also validates as a safety net.
    if (session.columns.some((c) => c.name === trimmed)) {
      alert(`Column "${trimmed}" already exists. Pick a different name.`);
      return;
    }
    try {
      await api.post(`/api/compute/${session.session_id}/add_column`, { name: trimmed, position: position ?? -1 });
      const res = await api.get(`/api/stats/${session.session_id}/refresh`);
      useStore.getState().setSession({ ...session, ...res.data }); bumpUndo();
    } catch (e: unknown) {
      alert((e as { response?: { data?: { detail?: string } } })?.response?.data?.detail ?? "Failed to add column");
    }
  };

  const deleteRow = async (rowIdx: number) => {
    if (!session) return;

    setRowCtx(null);
    try {
      await api.post(`/api/compute/${session.session_id}/delete_rows`, { row_indices: [rowIdx] });
      const res = await api.get(`/api/stats/${session.session_id}/refresh`);
      useStore.getState().setSession({ ...session, ...res.data }); bumpUndo();
    } catch { /* ignore */ }
  };

  // Row positions move when rows are dropped, and ticks, cell selections and
  // Select Cases marks are all stored as positions. Keeping them would point
  // at whichever records slid into those slots, so they go.
  const afterRowsDropped = async (deleted: number) => {
    if (!session || deleted <= 0) return;
    setCheckedRows(new Set());
    setSelectedCells(new Set());
    setSelAnchor(null); setSelFocus(null);
    try {
      const res = await api.get(`/api/stats/${session.session_id}/refresh`);
      useStore.getState().setSession({ ...session, ...res.data });
      bumpUndo();
    } catch { /* the grid keeps the rows it has; the next refresh corrects it */ }
  };

  // ── Bulk tick-and-delete (row gutter + column header checkboxes) ────────────
  const toggleCheckedRow = (idx: number) => setCheckedRows((prev) => {
    const next = new Set(prev);
    if (next.has(idx)) next.delete(idx); else next.add(idx);
    return next;
  });
  const toggleCheckedCol = (name: string) => setCheckedCols((prev) => {
    const next = new Set(prev);
    if (next.has(name)) next.delete(name); else next.add(name);
    return next;
  });
  const allRowsChecked = displayRows.length > 0 && displayRows.every((r) => checkedRows.has(r._idx as number));
  const toggleAllRows = () => setCheckedRows(() =>
    allRowsChecked ? new Set() : new Set(displayRows.map((r) => r._idx as number)));
  const allColsChecked = columns.length > 0 && columns.every((c) => checkedCols.has(c.name));
  const toggleAllCols = () => setCheckedCols(() =>
    allColsChecked ? new Set() : new Set(columns.map((c) => c.name)));
  const clearChecks = () => { setCheckedRows(new Set()); setCheckedCols(new Set()); };

  // Shift+click extends the tick from the last-clicked row/column (Excel-style
  // range selection). Anchors live in refs — they never need a re-render.
  const lastRowTickRef = useRef<number | null>(null);
  const lastColTickRef = useRef<string | null>(null);

  const tickRow = (origIdx: number, shiftKey: boolean) => {
    const anchor = lastRowTickRef.current;
    if (shiftKey && anchor !== null && anchor !== origIdx) {
      const ids = displayRows.map((r) => r._idx as number);
      const a = ids.indexOf(anchor);
      const b = ids.indexOf(origIdx);
      if (a >= 0 && b >= 0) {
        // The whole range takes the anchor's state, so shift-extending after an
        // untick clears the range rather than re-ticking it.
        const on = checkedRows.has(anchor);
        setCheckedRows((prev) => {
          const next = new Set(prev);
          for (let i = Math.min(a, b); i <= Math.max(a, b); i++) {
            if (on) next.add(ids[i]); else next.delete(ids[i]);
          }
          return next;
        });
        lastRowTickRef.current = origIdx;
        return;
      }
    }
    toggleCheckedRow(origIdx);
    lastRowTickRef.current = origIdx;
  };

  const tickCol = (name: string, shiftKey: boolean) => {
    const anchor = lastColTickRef.current;
    if (shiftKey && anchor !== null && anchor !== name) {
      const names = columns.map((c) => c.name);
      const a = names.indexOf(anchor);
      const b = names.indexOf(name);
      if (a >= 0 && b >= 0) {
        const on = checkedCols.has(anchor);
        setCheckedCols((prev) => {
          const next = new Set(prev);
          for (let i = Math.min(a, b); i <= Math.max(a, b); i++) {
            if (on) next.add(names[i]); else next.delete(names[i]);
          }
          return next;
        });
        lastColTickRef.current = name;
        return;
      }
    }
    toggleCheckedCol(name);
    lastColTickRef.current = name;
  };

  // Range spec from the row context menu: "100-500, 750, 900-950". Numbers are
  // the DISPLAYED gutter numbers (1-based), so an active filter/sort is
  // respected. Returns how many rows the spec matched (0 = nothing valid).
  const applyRowRangeSpec = (spec: string): number => {
    const n = displayRows.length;
    const picked: number[] = [];
    for (const raw of spec.split(/[,;]+/)) {
      const tok = raw.trim();
      if (!tok) continue;
      const m = /^(\d+)(?:\s*[-–:]\s*(\d+))?$/.exec(tok);
      if (!m) continue;
      let a = parseInt(m[1], 10);
      let b = m[2] ? parseInt(m[2], 10) : a;
      if (a > b) [a, b] = [b, a];
      for (let i = Math.max(1, a); i <= Math.min(n, b); i++) {
        picked.push(displayRows[i - 1]._idx as number);
      }
    }
    if (picked.length === 0) return 0;
    setCheckedRows((prev) => new Set([...prev, ...picked]));
    return picked.length;
  };

  // Tick every displayed row from the given display position downwards.
  const tickRowsFromHere = (fromVisualIdx: number) => {
    if (fromVisualIdx < 0) return;
    setCheckedRows((prev) => {
      const next = new Set(prev);
      for (let i = fromVisualIdx; i < displayRows.length; i++) {
        next.add(displayRows[i]._idx as number);
      }
      return next;
    });
  };

  // Invert the tick over the displayed rows (hidden rows drop out).
  const invertCheckedRows = () =>
    setCheckedRows((prev) => new Set(
      displayRows.map((r) => r._idx as number).filter((i) => !prev.has(i)),
    ));

  // Column counterparts — numbers are the 1-based column numbers shown in the
  // column-number row.
  const applyColRangeSpec = (spec: string): number => {
    const n = columns.length;
    const picked: string[] = [];
    for (const raw of spec.split(/[,;]+/)) {
      const tok = raw.trim();
      if (!tok) continue;
      const m = /^(\d+)(?:\s*[-–:]\s*(\d+))?$/.exec(tok);
      if (!m) continue;
      let a = parseInt(m[1], 10);
      let b = m[2] ? parseInt(m[2], 10) : a;
      if (a > b) [a, b] = [b, a];
      for (let i = Math.max(1, a); i <= Math.min(n, b); i++) {
        picked.push(columns[i - 1].name);
      }
    }
    if (picked.length === 0) return 0;
    setCheckedCols((prev) => new Set([...prev, ...picked]));
    return picked.length;
  };

  const tickColsFromHere = (fromIdx: number) => {
    if (fromIdx < 0) return;
    setCheckedCols((prev) => {
      const next = new Set(prev);
      for (let i = fromIdx; i < columns.length; i++) next.add(columns[i].name);
      return next;
    });
  };

  const invertCheckedCols = () =>
    setCheckedCols((prev) => new Set(
      columns.map((c) => c.name).filter((name) => !prev.has(name)),
    ));

  // Escape clears the tick selection (unless the user is typing in a field —
  // the cell editor's own Escape must win).
  useEffect(() => {
    if (checkedRows.size === 0 && checkedCols.size === 0) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      clearChecks();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [checkedRows.size, checkedCols.size]);

  const deleteChecked = async () => {
    if (!session) return;
    const sessionId = session.session_id;
    const rows = [...checkedRows];
    const cols = [...checkedCols];
    if (rows.length === 0 && cols.length === 0) return;
    if (cols.length >= columns.length) {
      alert("You can't delete every column.");
      return;
    }
    const parts: string[] = [];
    if (rows.length) parts.push(`${rows.length} row${rows.length > 1 ? "s" : ""}`);
    if (cols.length) parts.push(`${cols.length} column${cols.length > 1 ? "s" : ""}`);
    if (!window.confirm(`Delete ${parts.join(" and ")}? You can undo this with Ctrl/Cmd+Z.`)) return;
    try {
      // Rows first: delete_rows drops by position and resets the index; column
      // deletion is unaffected by that, so the order is safe.
      if (rows.length) {
        await api.post(`/api/compute/${sessionId}/delete_rows`, { row_indices: rows });
        if (useStore.getState().session?.session_id !== sessionId) return;
        bumpUndo();
      }
      if (cols.length) {
        await runColumnStructureMutation(sessionId, async () => {
          const deleted = await api.post(
            `/api/compute/${sessionId}/delete_columns`,
            { columns: cols },
          );
          if (useStore.getState().session?.session_id !== sessionId) return;
          removeSessionColumns(cols, deleted.data.case_filter);
          bumpUndo(false);
        });
      }
      const res = await api.get(`/api/stats/${sessionId}/refresh`);
      const currentSession = useStore.getState().session;
      if (currentSession?.session_id !== sessionId) return;
      useStore.getState().setSession({ ...currentSession, ...res.data });
      clearChecks();
    } catch (e: unknown) {
      const currentSession = useStore.getState().session;
      if (currentSession?.session_id === sessionId) {
        try {
          const refreshed = await api.get(`/api/stats/${sessionId}/refresh`);
          const latestSession = useStore.getState().session;
          if (latestSession?.session_id === sessionId) {
            useStore.getState().setSession({
              ...latestSession,
              ...refreshed.data,
            });
          }
        } catch {
          // Preserve original mutation error below if reconciliation also fails.
        }
      }
      alert((e as { response?: { data?: { detail?: string } } })?.response?.data?.detail ?? "Bulk delete failed");
    }
  };

  // ── Cell selection helpers ──────────────────────────────────────────────────
  const cellKey = (row: number, col: string) => `${row}:${col}`;

  type CellPosition = { row: number; col: string };

  const visibleRowIds = () => displayRows.map((row) => row._idx as number);

  const rangeKeys = (anchor: CellPosition, focus: CellPosition): Set<string> => {
    const rowIds = visibleRowIds();
    const colNames = columns.map((c) => c.name);
    const r1 = rowIds.indexOf(anchor.row);
    const r2 = rowIds.indexOf(focus.row);
    const c1 = colNames.indexOf(anchor.col);
    const c2 = colNames.indexOf(focus.col);
    const next = new Set<string>();
    if (r1 < 0 || r2 < 0 || c1 < 0 || c2 < 0) return next;
    for (let r = Math.min(r1, r2); r <= Math.max(r1, r2); r++) {
      for (let c = Math.min(c1, c2); c <= Math.max(c1, c2); c++) {
        next.add(cellKey(rowIds[r], colNames[c]));
      }
    }
    return next;
  };

  const selectRange = (anchor: CellPosition, focus: CellPosition, additive = false) => {
    const range = rangeKeys(anchor, focus);
    setSelectedCells((prev) => additive ? new Set([...prev, ...range]) : range);
    setSelAnchor(anchor);
    setSelFocus(focus);
  };

  const selectSingleCell = (row: number, col: string) => {
    const pos = { row, col };
    setSelectedCells(new Set([cellKey(row, col)]));
    setSelAnchor(pos);
    setSelFocus(pos);
  };

  const beginCellSelection = (row: number, col: string, e: React.MouseEvent) => {
    if (e.button !== 0) return;
    e.preventDefault();
    gridRef.current?.focus({ preventScroll: true });
    const mod = e.ctrlKey || e.metaKey;
    const pos = { row, col };
    dragBaseSelectionRef.current = new Set(selectedCells);

    if (e.shiftKey) {
      const anchor = selAnchor ?? pos;
      selectRange(anchor, pos, mod && selAnchor !== null);
      dragAnchorRef.current = anchor;
      dragAdditiveRef.current = mod && selAnchor !== null;
    } else if (mod) {
      setSelectedCells((prev) => {
        const next = new Set(prev);
        const key = cellKey(row, col);
        if (next.has(key)) next.delete(key); else next.add(key);
        return next;
      });
      setSelAnchor(pos);
      setSelFocus(pos);
      dragAnchorRef.current = null;
      dragSelectingRef.current = false;
      return;
    } else {
      selectSingleCell(row, col);
      dragAnchorRef.current = pos;
      dragAdditiveRef.current = false;
    }
    dragSelectingRef.current = true;
  };

  const extendMouseSelection = (row: number, col: string, e: React.MouseEvent) => {
    if (!dragSelectingRef.current || e.buttons !== 1 || !dragAnchorRef.current) {
      if (e.buttons !== 1) dragSelectingRef.current = false;
      return;
    }
    const focus = { row, col };
    const range = rangeKeys(dragAnchorRef.current, focus);
    setSelectedCells(
      dragAdditiveRef.current
        ? new Set([...dragBaseSelectionRef.current, ...range])
        : range
    );
    setSelFocus(focus);
  };

  const selectVisibleRow = (row: number, additive: boolean) => {
    const keys = columns.map((c) => cellKey(row, c.name));
    setSelectedCells((prev) => additive ? new Set([...prev, ...keys]) : new Set(keys));
    const anchor = { row, col: columns[0]?.name ?? "" };
    const focus = { row, col: columns[columns.length - 1]?.name ?? "" };
    setSelAnchor(anchor);
    setSelFocus(focus);
    gridRef.current?.focus({ preventScroll: true });
  };

  const selectVisibleColumn = (col: string, additive: boolean) => {
    const rows = visibleRowIds();
    const keys = rows.map((row) => cellKey(row, col));
    setSelectedCells((prev) => additive ? new Set([...prev, ...keys]) : new Set(keys));
    if (rows.length > 0) {
      setSelAnchor({ row: rows[0], col });
      setSelFocus({ row: rows[rows.length - 1], col });
    }
    gridRef.current?.focus({ preventScroll: true });
  };

  const moveSelectionFocus = (rowDelta: number, colDelta: number, extend: boolean, toEdge: boolean) => {
    if (!selFocus || columns.length === 0 || displayRows.length === 0) return;
    const rows = visibleRowIds();
    const currentRow = Math.max(0, rows.indexOf(selFocus.row));
    const currentCol = Math.max(0, columns.findIndex((c) => c.name === selFocus.col));
    const nextRow = toEdge
      ? (rowDelta < 0 ? 0 : rowDelta > 0 ? rows.length - 1 : currentRow)
      : Math.max(0, Math.min(rows.length - 1, currentRow + rowDelta));
    const nextCol = toEdge
      ? (colDelta < 0 ? 0 : colDelta > 0 ? columns.length - 1 : currentCol)
      : Math.max(0, Math.min(columns.length - 1, currentCol + colDelta));
    const next = { row: rows[nextRow], col: columns[nextCol].name };
    if (extend) selectRange(selAnchor ?? selFocus, next);
    else selectSingleCell(next.row, next.col);
    requestAnimationFrame(() => revealGridCell(next.row, nextRow, nextCol, true));
  };

  /** Bring a cell out from under the sticky header and frozen columns.
   *  `displayIndex` is the row's position in the sorted, filtered list. */
  const revealGridCell = (rowId: number, displayIndex: number, colIdx: number, retry: boolean) => {
    const container = scrollRef.current;
    if (!container) return;
    const headerHeight = container.querySelector("thead")?.getBoundingClientRect().height ?? 0;
    const cell = container.querySelector<HTMLElement>(`[data-grid-row="${rowId}"][data-grid-col="${colIdx}"]`);
    if (cell) {
      revealCell(container, cell, {
        top: headerHeight,
        left: frozenLeft(frozenCount),
        pinnedHorizontally: isFrozenCol(colIdx),
      });
      return;
    }
    // A jump to a row the virtualised window has not rendered: scroll by
    // arithmetic, then settle on the real cell once it exists.
    container.scrollTop = scrollTopForRow(displayIndex, ROW_H, container.scrollTop, container.clientHeight, headerHeight);
    if (retry) requestAnimationFrame(() => requestAnimationFrame(() => revealGridCell(rowId, displayIndex, colIdx, false)));
  };

  const clearSelectedCells = async () => {
    if (!session || selectedCells.size === 0) return;
    const cells = Array.from(selectedCells).map((k) => {
      const [r, ...cParts] = k.split(":");
      return { row_index: Number(r), column: cParts.join(":") };
    });
    try {
      await api.post(`/api/sessions/${session.session_id}/clear_cells`, { cells });
      const res = await api.get(`/api/stats/${session.session_id}/refresh`);
      useStore.getState().setSession({ ...session, ...res.data }); bumpUndo();
      setSelectedCells(new Set());
      setSelAnchor(null);
      setSelFocus(null);
    } catch { /* ignore */ }
  };

  const applyCellOp = async () => {
    if (!session || !cellOp || selectedCells.size === 0) return;
    const cells = Array.from(selectedCells).map((k) => {
      const [r, ...cParts] = k.split(":");
      return { row_index: Number(r), column: cParts.join(":") };
    });
    // "Convert" with an empty From is "set every selected cell": there is no
    // value to match, so nothing is filtered out.
    const from = cellOpFrom.trim();
    const body = cellOp.kind === "fill"
      ? { cells, value: cellOpTo, only_blank: true }
      : { cells, value: cellOpTo, ...(from ? { match_value: from } : {}) };
    setCellOpBusy(true);
    try {
      const res = await api.post(`/api/sessions/${session.session_id}/set_cells`, body);
      const refresh = await api.get(`/api/stats/${session.session_id}/refresh`);
      useStore.getState().setSession({ ...session, ...refresh.data }); bumpUndo();
      const n = res.data?.changed ?? 0;
      setPasteMsg(n === 0
        ? "No cells matched — nothing changed"
        : `${n} cell${n === 1 ? "" : "s"} updated`);
      setTimeout(() => setPasteMsg(null), 2500);
      setCellOp(null);
    } catch (err: unknown) {
      setPasteMsg((err as { response?: { data?: { detail?: string } } })?.response?.data?.detail
        ?? "Update failed");
      setTimeout(() => setPasteMsg(null), 3500);
    } finally {
      setCellOpBusy(false);
    }
  };

  // ── Clipboard for cell copy/paste ──────────────────────────────────────────
  const [copiedCells, setCopiedCells] = useState<{ tsv: string; rows: number; cols: number } | null>(null);

  const selectedCellsTsv = (): { tsv: string; rows: number; cols: number } | null => {
    if (!session || selectedCells.size === 0) return null;
    const cells = Array.from(selectedCells).map((k) => {
      const [r, ...cParts] = k.split(":");
      return { row: Number(r), col: cParts.join(":") };
    });
    const visibleOrder = visibleRowIds();
    const rows = [...new Set(cells.map((c) => c.row))].sort(
      (a, b) => visibleOrder.indexOf(a) - visibleOrder.indexOf(b)
    );
    const cols = [...new Set(cells.map((c) => c.col))];
    const colOrder = columns.map((c) => c.name);
    cols.sort((a, b) => colOrder.indexOf(a) - colOrder.indexOf(b));
    const tsv = rows.map((r) =>
      cols.map((c) => {
        if (!selectedCells.has(cellKey(r, c))) return "";
        const val = preview[r]?.[c];
        return val === null || val === undefined ? "" : String(val);
      }).join("\t")
    ).join("\n");
    return { tsv, rows: rows.length, cols: cols.length };
  };

  const copyCells = async (): Promise<boolean> => {
    const copied = selectedCellsTsv();
    if (!copied) return false;
    try {
      await navigator.clipboard.writeText(copied.tsv);
      setCopiedCells(copied);
      setPasteMsg(`${copied.rows}×${copied.cols} cells copied`);
      setTimeout(() => setPasteMsg(null), 2500);
      return true;
    } catch {
      setPasteMsg("Clipboard access was denied");
      setTimeout(() => setPasteMsg(null), 3000);
      return false;
    }
  };

  const cutCells = async () => {
    if (await copyCells()) {
      await clearSelectedCells();
      setPasteMsg("Cells cut to clipboard");
      setTimeout(() => setPasteMsg(null), 2500);
    }
  };

  const pasteCellsAt = async (startRow: number, startCol: string, tsv: string) => {
    if (!session) return;
    try {
      const rowOrder = visibleRowIds();
      const rowPos = rowOrder.indexOf(startRow);
      const colPos = columns.findIndex((c) => c.name === startCol);
      const res = await api.post(`/api/compute/${session.session_id}/paste_cells`, {
        start_row: startRow,
        start_col: startCol,
        row_indices: rowPos >= 0 ? rowOrder.slice(rowPos) : undefined,
        target_columns: colPos >= 0 ? columns.slice(colPos).map((c) => c.name) : undefined,
        tsv,
      });
      const refresh = await api.get(`/api/stats/${session.session_id}/refresh`);
      useStore.getState().setSession({ ...session, ...refresh.data }); bumpUndo();
      setPasteMsg(`${res.data.pasted} cells pasted`);
      setTimeout(() => setPasteMsg(null), 2500);
    } catch (err: unknown) {
      setPasteMsg((err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ?? "Paste failed");
      setTimeout(() => setPasteMsg(null), 3500);
    }
  };

  const duplicateColumn = async (colName: string) => {
    if (!session) return;
    setCtxMenu(null);
    try {
      await api.post(`/api/compute/${session.session_id}/duplicate_column`, { column: colName });
      const res = await api.get(`/api/stats/${session.session_id}/refresh`);
      useStore.getState().setSession({ ...session, ...res.data }); bumpUndo();
    } catch { /* ignore */ }
  };

  const sendToEnd = (colName: string) => {
    if (!session) return;

    setCtxMenu(null);
    const idx = session.columns.findIndex((c) => c.name === colName);
    if (idx < 0 || idx === session.columns.length - 1) return;
    commitColumnReorder(idx, session.columns.length - 1);
  };

  // Move a column to an explicit 1-based position (shifts the rest along).
  const moveToPosition = (colName: string, oneBased: number) => {
    if (!session) return;
    const idx = session.columns.findIndex((c) => c.name === colName);
    if (idx < 0) return;
    const target = Math.max(0, Math.min(oneBased - 1, session.columns.length - 1));
    if (target !== idx) commitColumnReorder(idx, target);
    setMoveCol(null);
  };

  // Open the bulk rename modal seeded with Sentence-case suggestions for EVERY
  // column (editable, so the user can also rename acronyms the auto-suggester
  // intentionally leaves untouched). Columns with a suggestion are pre-ticked.
  const openSuggestNames = async () => {
    if (!session) return;
    setCtxMenu(null);
    setSuggestBusy(true);
    try {
      const { getNameSuggestions } = await import("../api");
      const res = await getNameSuggestions(session.session_id);
      const s: Record<string, string> = res.data?.suggestions ?? {};
      const draft: Record<string, string> = {};
      const acc: Record<string, boolean> = {};
      for (const c of session.columns) {
        draft[c.name] = s[c.name] ?? c.name;
        acc[c.name] = c.name in s;  // pre-tick only the ones we actually changed
      }
      setSuggestDraft(draft);
      setSuggestAccept(acc);
      setSuggestOpen(true);
    } catch { /* ignore */ } finally { setSuggestBusy(false); }
  };

  // Apply ticked rows whose target differs from the current name, then refresh.
  const applySuggestions = async () => {
    if (!session) return;
    const pairs = session.columns
      .map((c) => c.name)
      .filter((n) => suggestAccept[n] && suggestDraft[n]?.trim() && suggestDraft[n].trim() !== n)
      .map((n) => [n, suggestDraft[n].trim()] as [string, string]);
    if (pairs.length === 0) { setSuggestOpen(false); return; }
    setSuggestBusy(true);
    const sessionId = session.session_id;
    try {
      await runColumnStructureMutation(sessionId, async () => {
        const { renameColumn } = await import("../api");
        for (const [oldName, newName] of pairs) {
          try {
            const renamed = await renameColumn(sessionId, oldName, newName);
            if (useStore.getState().session?.session_id !== sessionId) return;
            useStore.getState().renameSessionColumn(
              oldName,
              newName,
              renamed.data.case_filter,
            );
            bumpUndo(false);
          } catch {
            // Skip duplicate/invalid suggestion and continue valid rows.
          }
        }
        const res = await api.get(`/api/stats/${sessionId}/refresh`);
        const current = useStore.getState().session;
        if (current?.session_id === sessionId) {
          useStore.getState().setSession({ ...current, ...res.data });
        }
      });
    } catch { /* ignore */ } finally { setSuggestBusy(false); setSuggestOpen(false); }
  };

  /** Returns true when the fill succeeded, so a caller with its own error
   *  surface (the compute-blanks dialog) can stay open on failure. */
  const fillBlanks = async (colName: string, fillValue: string, formula?: string): Promise<boolean> => {
    if (!session || !fillValue.trim()) return false;
    if (fillValue === "__formula__" && !formula?.trim()) return false;

    setCtxMenu(null);
    try {
      await api.post(`/api/compute/${session.session_id}/fill_blanks`, {
        column: colName, value: fillValue.trim(),
        ...(formula?.trim() ? { formula: formula.trim() } : {}),
      });
      // Refresh preview
      const res = await api.get(`/api/stats/${session.session_id}/refresh`);
      useStore.getState().setSession({ ...session, ...res.data }); bumpUndo();
      return true;
    } catch (e: unknown) {
      // Surface the failure — previously swallowed, so MICE/fill errors looked
      // like nothing happened.
      const detail = (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail;
      const msg = detail ?? "Could not fill blanks for this column.";
      // The dialog shows the message inline next to the expression that
      // caused it; an alert on top of it would say the same thing twice and
      // hide the box being corrected.
      if (fillValue === "__formula__") setFormulaErr(msg);
      else alert(msg);
      return false;
    }
  };

  const startRename = (colName: string) => {
    setRenameCol(colName);
    setRenameVal(colName);
  };

  const commitRename = async () => {
    if (!renameCol || !session) return;
    const oldName = renameCol;  // capture before clearing state
    const newName = renameVal.trim();
    if (!newName || newName === oldName) {
      setRenameCol(null);
      return;
    }

    // Client-side duplicate-name guard. Keeps editor open so the user can
    // adjust the name instead of losing the input on a silent revert.
    const existingNames = new Set(session.columns.map((c) => c.name));
    if (existingNames.has(newName)) {
      alert(`Column "${newName}" already exists. Pick a different name.`);
      // Keep the input open with the rejected name selected for quick re-edit.
      setTimeout(() => renameRef.current?.select(), 0);
      return;
    }

    setRenameCol(null);
    const sessionId = session.session_id;
    try {
      await runColumnStructureMutation(sessionId, async () => {
        const res = await renameColumn(sessionId, oldName, newName);
        if (useStore.getState().session?.session_id !== sessionId) return;
        useStore.getState().renameSessionColumn(
          oldName,
          newName,
          res.data.case_filter,
        );
        bumpUndo(false);
      });
    } catch (e: unknown) {
      // Surface backend errors (422 duplicate, network, etc.) instead of
      // silently dropping the rename. Falls back to a generic message.
      const detail =
        (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail
        ?? (e instanceof Error ? e.message : String(e));
      alert(`Rename failed: ${detail}`);
    }
  };

  // One button per direction. Pressing a direction sorts by that column: it
  // becomes the primary key and the keys before it turn into tie-breakers.
  // Pressing the direction that is already the primary key removes it.
  const sortBy = (colName: string, dir: SortDir) => {
    setSortKeys((keys) => {
      const [primary, ...rest] = keys;
      if (primary?.col === colName && primary.dir === dir) return rest;
      return [{ col: colName, dir }, ...keys.filter((k) => k.col !== colName)];
    });
  };

  const cycleKind = (colName: string) => {
    const cur = columns.find((c) => c.name === colName)?.kind ?? "numeric";
    const next = KIND_CYCLE[(KIND_CYCLE.indexOf(cur) + 1) % KIND_CYCLE.length];
    updateColumnKind(colName, next);
  };

  const startEdit = (rowIdx: number, col: string, initialValue?: string) => {
    const val = preview[rowIdx]?.[col];
    selectSingleCell(rowIdx, col);
    setEditCell({ rowIdx, col });
    setEditValue(initialValue ?? (val === null || val === undefined ? "" : String(val)));
  };

  const commitEdit = async (restoreGridFocus = false) => {
    if (!editCell) return;

    const { rowIdx, col } = editCell;
    const commitKey = cellKey(rowIdx, col);
    if (committingCellsRef.current.has(commitKey)) return;
    committingCellsRef.current.add(commitKey);
    setEditCell(null);
    if (restoreGridFocus) {
      requestAnimationFrame(() => gridRef.current?.focus({ preventScroll: true }));
    }

    const original = preview[rowIdx]?.[col];
    const rawVal   = editValue.trim();
    const newVal   = rawVal === "" ? null : rawVal;

    if (String(original ?? "") === String(newVal ?? "")) {
      committingCellsRef.current.delete(commitKey);
      return;
    }

    const colKind = columns.find((c) => c.name === col)?.kind;
    const parsedNumber = rawVal === "" ? null : Number(rawVal);
    const optimisticValue =
      colKind === "numeric" && parsedNumber !== null && Number.isFinite(parsedNumber)
        ? parsedNumber
        : newVal;

    // Show the edit immediately; the backend response below normalizes the
    // value to the column dtype. Revert only when persistence fails.
    updatePreviewCell(rowIdx, col, optimisticValue);
    setSaving(true);
    try {
      const res = await api.patch(`/api/sessions/${session.session_id}/cell`, {
        row_index: rowIdx,
        column: col,
        value: newVal,
      });
      updatePreviewCell(rowIdx, col, res.data.value);
      bumpUndo();
    } catch {
      updatePreviewCell(rowIdx, col, original);
      setPasteMsg("Cell update failed; the previous value was restored");
      setTimeout(() => setPasteMsg(null), 3500);
    } finally {
      committingCellsRef.current.delete(commitKey);
      setSaving(false);
    }
  };

  const handleGridKeyDown = async (e: React.KeyboardEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement;
    if (
      editCell || renameCol ||
      target instanceof HTMLInputElement ||
      target instanceof HTMLTextAreaElement ||
      target instanceof HTMLSelectElement ||
      target instanceof HTMLButtonElement ||
      target instanceof HTMLAnchorElement ||
      target.isContentEditable
    ) return;

    const mod = e.metaKey || e.ctrlKey;

    if (mod && e.key.toLowerCase() === "z") {
      e.preventDefault();
      if (e.shiftKey) redo(); else undo();
      return;
    }
    if (mod && e.key.toLowerCase() === "y") {
      e.preventDefault();
      redo();
      return;
    }
    if (mod && e.key.toLowerCase() === "a") {
      e.preventDefault();
      const all = new Set<string>();
      for (const row of visibleRowIds()) {
        for (const col of columns) all.add(cellKey(row, col.name));
      }
      setSelectedCells(all);
      if (displayRows.length && columns.length) {
        setSelAnchor({ row: displayRows[0]._idx as number, col: columns[0].name });
        setSelFocus({
          row: displayRows[displayRows.length - 1]._idx as number,
          col: columns[columns.length - 1].name,
        });
      }
      return;
    }
    if (mod && e.key.toLowerCase() === "c" && selectedCells.size > 0) {
      e.preventDefault();
      await copyCells();
      return;
    }
    if (mod && e.key.toLowerCase() === "x" && selectedCells.size > 0) {
      e.preventDefault();
      await cutCells();
      return;
    }
    if (mod && e.key.toLowerCase() === "v" && session) {
      e.preventDefault();
      try {
        const text = await navigator.clipboard.readText();
        if (!text.trim()) return;
        const destination = selAnchor ?? selFocus;
        if (destination) {
          await pasteCellsAt(destination.row, destination.col, text);
          return;
        }
        // A single-column clipboard (no tabs) with no cell selected is almost
        // always a "Copy column" payload. Appending it as ROWS — which is what
        // this used to fall through to — tacked a pile of blank rows onto the
        // bottom of the dataset. Treat it as a column paste instead; only a
        // genuine multi-column grid still appends rows.
        const singleColumn = !text.includes("\t")
          && text.replace(/\r\n?/g, "\n").replace(/\n+$/, "").split("\n").length > 1;
        if (singleColumn) {
          await pasteColumn();
          return;
        }
        const res = await api.post(`/api/compute/${session.session_id}/paste`, {
          tsv: text, has_header: true, mode: "append",
        });
        const refresh = await api.get(`/api/stats/${session.session_id}/refresh`);
        useStore.getState().setSession({ ...session, ...refresh.data }); bumpUndo();
        setPasteMsg(`${res.data.n_pasted} rows pasted`);
        setTimeout(() => setPasteMsg(null), 3000);
      } catch (err: unknown) {
        setPasteMsg((err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ?? "Paste failed");
        setTimeout(() => setPasteMsg(null), 4000);
      }
      return;
    }

    if ((e.key === "Delete" || e.key === "Backspace") && selectedCells.size > 0) {
      e.preventDefault();
      await clearSelectedCells();
      return;
    }
    if (e.key === "Escape" && selectedCells.size > 0) {
      e.preventDefault();
      setSelectedCells(new Set());
      setSelAnchor(null);
      setSelFocus(null);
      return;
    }

    const directions: Record<string, [number, number]> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    // Seed a focus cell the first time an arrow / Tab / Enter is pressed while
    // the grid has keyboard focus but nothing is selected yet — otherwise the
    // whole navigation scheme silently does nothing until the user clicks a cell.
    const ensureSeedFocus = (): { row: number; col: string } | null => {
      if (selFocus) return selFocus;
      const rows = visibleRowIds();
      if (rows.length === 0 || columns.length === 0) return null;
      const seed = { row: rows[0], col: columns[0].name };
      selectSingleCell(seed.row, seed.col);
      return seed;
    };

    if (e.key in directions) {
      e.preventDefault();
      if (!ensureSeedFocus()) return;
      const [rowDelta, colDelta] = directions[e.key];
      moveSelectionFocus(rowDelta, colDelta, e.shiftKey, mod);
      return;
    }
    if (e.key === "Tab") {
      e.preventDefault();
      if (!ensureSeedFocus()) return;
      moveSelectionFocus(0, e.shiftKey ? -1 : 1, false, false);
      return;
    }
    if (e.key === "Enter" || e.key === "F2") {
      e.preventDefault();
      const focus = ensureSeedFocus();
      if (focus) startEdit(focus.row, focus.col);
      return;
    }
    if (!mod && !e.altKey && e.key.length === 1) {
      e.preventDefault();
      const focus = ensureSeedFocus();
      if (focus) startEdit(focus.row, focus.col, e.key);
    }
  };

  const activeFilters = Object.values(filters).filter(Boolean).length;

  return (
    <div
      ref={gridRef}
      tabIndex={0}
      onKeyDown={handleGridKeyDown}
      onMouseUp={() => { dragSelectingRef.current = false; }}
      className="relative flex flex-col gap-2 h-full focus:outline-none"
      style={{ minHeight: 0 }}
    >
      {showSplitFile && session && (
        <SplitFileModal
          columns={columns}
          sessionId={session.session_id}
          current={splitFile}
          onClose={() => setShowSplitFile(false)}
        />
      )}
      {showWeightCases && session && (
        <WeightCasesModal
          columns={columns}
          sessionId={session.session_id}
          current={caseWeight}
          onClose={() => setShowWeightCases(false)}
        />
      )}
      {showSelectCases && session && (
        <SelectCasesModal
          columns={columns}
          sessionId={session.session_id}
          existing={caseFilter?.conditions ?? []}
          onApply={(conditions, selected, total, excludedRows, excludedBeyondPreview) => {
            setCaseFilter({ conditions, selected, total, excludedRows, excludedBeyondPreview });
            setShowSelectCases(false);
          }}
          onClear={() => {
            setCaseFilter(null);
            setShowSelectCases(false);
          }}
          onClose={() => setShowSelectCases(false)}
        />
      )}

      {showDedupe && session && (
        <DeduplicateModal
          columns={columns}
          sessionId={session.session_id}
          onDone={(deleted) => {
            setShowDedupe(false);
            void afterRowsDropped(deleted);
          }}
          onClose={() => setShowDedupe(false)}
        />
      )}

      {/* ── Toolbar ── */}
      <div className="flex flex-wrap items-center justify-between gap-2 flex-shrink-0">
        <p className="text-sm text-gray-500 whitespace-nowrap">
          Showing{" "}
          <span className="text-gray-900 font-medium">{displayRows.length}</span>
          {needsServerGrid && serverGrid ? (
            displayRows.length !== serverGrid.matchedTotal && (
              <span className="text-gray-400"> of {serverGrid.matchedTotal.toLocaleString()} matching</span>
            )
          ) : (
            displayRows.length !== preview.length && (
              <span className="text-gray-400"> of {preview.length} previewed</span>
            )
          )}{" "}rows
          {serverGridLoading && <span className="ml-1 text-indigo-400 text-xs animate-pulse">updating…</span>}
          {" "}·{" "}
          {/* A column's missing badge turns on the global missing-only filter
              AND adds a filter on that column, so one click on a small badge
              in a header can drop 371 rows to 33. That is what was asked for,
              but nothing said so where the row count is read, and the state
              was two separate controls to find and undo. Say it here, and
              undo it in one click. */}
          {(showMissingOnly || Object.values(filters).some(Boolean)) && (
            <button
              onClick={() => { setShowMissingOnly(false); setFilters({}); }}
              title="Rows are being filtered — click to show all of them again"
              className="mr-2 rounded border border-amber-300 bg-amber-50 px-1.5 py-0.5 text-xs font-medium text-amber-700 hover:bg-amber-100 transition-colors"
            >
              filtered · clear
            </button>
          )}
          <span className="text-gray-900 font-medium">{session.rows.toLocaleString()}</span> total
          {" "}· {columns.length} columns
          {saving && <span className="ml-3 text-indigo-500 text-xs animate-pulse">saving…</span>}
          {pasteMsg && <span className="ml-3 text-emerald-600 text-xs">{pasteMsg}</span>}
          {selectedCells.size > 1 && (
            <span className="ml-3 text-blue-600 text-xs font-medium">
              {selectedCells.size} cells selected
              <button onClick={() => setSelectedCells(new Set())} className="ml-1 text-blue-400 hover:text-blue-600">✕</button>
            </span>
          )}
          {copiedCells && (
            <span className="ml-2 text-green-600 text-xs">
              {copiedCells.rows}x{copiedCells.cols} copied
            </span>
          )}
        </p>

        <div className="flex flex-wrap items-center gap-2">
          {/* Dictionary modal opener — moved from the Compute combo so the
              variable-metadata view sits next to the data grid it describes. */}
          <button
            onClick={() => setShowDictionary(true)}
            title="Edit variable labels, value labels, and column metadata"
            className="text-xs px-2 py-1 rounded-lg border border-indigo-300 text-indigo-600 hover:bg-indigo-50 transition-colors flex items-center gap-1"
          >
            <BookOpen size={12} /> Dictionary
          </button>

          <div className="w-px h-5 bg-gray-200" />

          {/* Add Row / Add Column */}
          <button onClick={() => addRow(-1)}
            className="text-xs px-2 py-1 rounded-lg border border-emerald-300 text-emerald-600 hover:bg-emerald-50 transition-colors">
            + Row
          </button>
          <button onClick={() => addColumn()}
            className="text-xs px-2 py-1 rounded-lg border border-emerald-300 text-emerald-600 hover:bg-emerald-50 transition-colors">
            + Column
          </button>

          <div className="w-px h-5 bg-gray-200" />

          {/* Undo / Redo */}
          <button onClick={undo} disabled={undoLen === 0}
            title="Undo (Ctrl+Z)"
            className={`text-xs px-2 py-1 rounded-lg border transition-colors ${undoLen > 0 ? "text-gray-600 border-gray-300 hover:bg-gray-100" : "text-gray-300 border-gray-200 cursor-default"}`}>
            ↩ Undo
          </button>
          <button onClick={redo} disabled={redoLen === 0}
            title="Redo (Ctrl+Y)"
            className={`text-xs px-2 py-1 rounded-lg border transition-colors ${redoLen > 0 ? "text-gray-600 border-gray-300 hover:bg-gray-100" : "text-gray-300 border-gray-200 cursor-default"}`}>
            ↪ Redo
          </button>

          <div className="w-px h-5 bg-gray-200" />

          {/* Freeze (pin-left) columns */}
          <div className="flex items-center gap-0.5 text-xs">
            <span className="text-gray-500 mr-1" title="Freeze leading columns so they stay visible while scrolling right">❄ Freeze</span>
            <button
              onClick={() => setFrozenCount((n) => Math.max(0, n - 1))}
              disabled={frozenCount === 0}
              title="Freeze one fewer column"
              className={`w-6 h-6 rounded border transition-colors flex items-center justify-center ${frozenCount > 0 ? "text-gray-600 border-gray-300 hover:bg-gray-100" : "text-gray-300 border-gray-200 cursor-default"}`}
            >−</button>
            <span className="w-6 text-center font-medium text-gray-700">{frozenCount}</span>
            <button
              onClick={() => setFrozenCount((n) => Math.min(columns.length, n + 1))}
              disabled={frozenCount >= columns.length}
              title="Freeze one more column"
              className={`w-6 h-6 rounded border transition-colors flex items-center justify-center ${frozenCount < columns.length ? "text-gray-600 border-gray-300 hover:bg-gray-100" : "text-gray-300 border-gray-200 cursor-default"}`}
            >+</button>
            {frozenCount > 0 && (
              <button
                onClick={() => setFrozenCount(0)}
                title="Unfreeze all"
                className="ml-1 text-[10px] text-orange-600 hover:text-orange-700 border border-orange-300 rounded px-1.5 py-0.5"
              >✕</button>
            )}
          </div>

          {sortKeys.length > 0 && (
            <button
              onClick={() => setSortKeys([])}
              className="text-xs text-orange-600 hover:text-orange-700 border border-orange-300 rounded-lg px-2.5 py-1 transition-colors bg-orange-50"
            >
              ✕ Sort: {sortKeys[0].col} {sortKeys[0].dir === "asc" ? "▲" : "▼"}
              {sortKeys.slice(1).map((k) => (
                <span key={k.col} className="text-orange-500/80"> · then {k.col} {k.dir === "asc" ? "▲" : "▼"}</span>
              ))}
              {/* The rows sorted are the SELECTED ones; saying so beats
                  leaving the user to work out why the struck-through rows all
                  sit at the end. */}
              {caseFilter && <span className="text-orange-500/80"> · selected cases only</span>}
            </button>
          )}
          {activeFilters > 0 && (
            <button
              onClick={() => setFilters({})}
              className="text-xs text-gray-600 hover:text-gray-800 border border-gray-300 rounded-lg px-2.5 py-1 transition-colors"
            >
              ✕ Clear {activeFilters} filter{activeFilters > 1 ? "s" : ""}
            </button>
          )}

          {/* ── Missing value button — always visible, fixed position before Filter ── */}
          <button
            onClick={() => totalMissingRows > 0 && setShowMissingOnly((v) => !v)}
            title={totalMissingRows > 0
              ? `${totalMissingRows} rows have missing values — click to show only those rows`
              : "No missing values in this dataset"}
            className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border transition-colors
              ${totalMissingRows === 0
                ? "text-gray-300 border-gray-200 cursor-default"
                : showMissingOnly
                  ? "bg-amber-100 text-amber-700 border-amber-400"
                  : "text-amber-600 border-amber-300 bg-amber-50 hover:bg-amber-100"}`}
          >
            ⚠ Missing
            {totalMissingRows > 0 && (
              <span className={`text-[9px] font-bold rounded-full px-1.5 py-0.5
                ${showMissingOnly ? "bg-amber-600 text-white" : "bg-amber-200 text-amber-800"}`}>
                {totalMissingRows}
              </span>
            )}
          </button>

          {/* Select Cases */}
          <button
            onClick={() => setShowSelectCases(true)}
            className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border transition-colors
              ${caseFilter
                ? "bg-violet-100 text-violet-700 border-violet-400"
                : "text-gray-500 border-gray-300 hover:text-gray-700 hover:border-gray-400"}`}
          >
            ⊂ Select Cases
            {caseFilter && (
              <span className="bg-violet-600 text-white text-[9px] font-bold rounded-full px-1.5 py-0.5">
                {caseFilter.selected.toLocaleString()}
              </span>
            )}
          </button>

          {/* Split File */}
          <button
            onClick={() => setShowSplitFile(true)}
            title={splitFile ? `Split by ${splitFile.column}` : "Run analyses separately for each group of a variable"}
            className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border transition-colors
              ${splitFile
                ? "bg-emerald-100 text-emerald-700 border-emerald-400"
                : "text-gray-500 border-gray-300 hover:text-gray-700 hover:border-gray-400"}`}
          >
            ⫴ Split File
            {splitFile && (
              <span className="bg-emerald-600 text-white text-[9px] font-bold rounded-full px-1.5 py-0.5">
                {splitFile.levels.length}
              </span>
            )}
          </button>

          {/* Weight Cases */}
          <button
            onClick={() => setShowWeightCases(true)}
            title={caseWeight ? `Weighted by ${caseWeight.column}` : "Weight cases by a frequency column"}
            className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border transition-colors
              ${caseWeight
                ? (caseWeight.error ? "bg-red-50 text-red-700 border-red-300" : "bg-sky-100 text-sky-700 border-sky-400")
                : "text-gray-500 border-gray-300 hover:text-gray-700 hover:border-gray-400"}`}
          >
            ⚖ Weight Cases
            {caseWeight?.sum_weights != null && (
              <span className="bg-sky-600 text-white text-[9px] font-bold rounded-full px-1.5 py-0.5">
                N={caseWeight.sum_weights.toLocaleString()}
              </span>
            )}
          </button>

          {/* Only offered while a selection exists — with no filter there is
              nothing to hide, and a dead toggle invites the user to hunt for
              the rows it did not remove. */}
          {caseFilter && (
            <button
              onClick={() => setHideUnselected((v) => !v)}
              title={hideUnselected
                ? "Showing only the selected cases. The excluded rows are still in the data — this hides them from the grid."
                : "Hide the excluded cases from the grid. Nothing is deleted; the rows come back when you switch this off."}
              className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border transition-colors
                ${hideUnselected
                  ? "bg-violet-600 text-white border-violet-600"
                  : "text-violet-600 border-violet-300 bg-violet-50 hover:bg-violet-100"}`}
            >
              {hideUnselected ? "◉" : "◎"} Only selected
              {hideUnselected && unloadedExcluded > 0 && (
                <span
                  className="text-[9px] font-bold rounded-full px-1.5 py-0.5 bg-white/25"
                  title={`${unloadedExcluded.toLocaleString()} excluded rows sit past the loaded preview and were never in the grid to hide.`}
                >
                  +{unloadedExcluded.toLocaleString()} unloaded
                </span>
              )}
            </button>
          )}

          <button
            onClick={() => setShowFilters((v) => !v)}
            className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border transition-colors
              ${showFilters || activeFilters > 0
                ? "bg-indigo-50 text-indigo-600 border-indigo-300"
                : "text-gray-500 border-gray-300 hover:text-gray-700 hover:border-gray-400"}`}
          >
            ⟁ Filter
            {activeFilters > 0 && (
              <span className="bg-indigo-600 text-white text-[9px] font-bold rounded-full w-4 h-4 flex items-center justify-center">
                {activeFilters}
              </span>
            )}
          </button>

        </div>
      </div>

      {/* ── Table ── */}
      <div ref={scrollRef} onScroll={onGridScroll}
        className="overflow-auto rounded-xl border border-gray-200 flex-1" style={{ minHeight: 0 }}>
        <table className="w-full text-sm border-collapse">
          <thead className="sticky top-0 z-10">

            {/* Column-number row (1, 2, 3 … above each column) — also carries the
                per-column bulk-select checkboxes + the "select all columns" master. */}
            <tr className="bg-gray-50 border-b border-gray-100">
              <th
                className="py-0 text-center border-r border-gray-200 select-none sticky left-0 bg-gray-50 z-20"
                style={{ width: HASH_COL_W, minWidth: HASH_COL_W, maxWidth: HASH_COL_W }}
              >
                <span className="inline-flex h-4 items-center justify-center">
                  <input
                    type="checkbox"
                    className={`h-3 w-3 accent-indigo-500 cursor-pointer transition-opacity ${checkedCols.size > 0 ? "opacity-100" : "opacity-30 hover:opacity-100"}`}
                    checked={allColsChecked}
                    ref={(el) => { if (el) el.indeterminate = checkedCols.size > 0 && !allColsChecked; }}
                    onChange={toggleAllCols}
                    title="Select / clear all columns"
                  />
                </span>
              </th>
              {columns.map((col, colIdx) => {
                const frozen = isFrozenCol(colIdx);
                const isChecked = checkedCols.has(col.name);
                return (
                  <th
                    key={col.name}
                    className={`group py-0 text-center text-gray-400 text-[9px] font-normal border-r border-gray-200 select-none cursor-pointer ${isChecked ? "bg-indigo-100/80" : ""} ${frozen ? "sticky z-20" : ""} ${frozen && !isChecked ? "bg-gray-50" : ""}`}
                    style={frozen ? { left: frozenLeft(colIdx), width: FROZEN_COL_W, minWidth: FROZEN_COL_W, maxWidth: FROZEN_COL_W } : undefined}
                    onClick={(e) => tickCol(col.name, e.shiftKey)}
                    onMouseDown={(e) => { if (e.shiftKey) e.preventDefault(); }}
                    onContextMenu={(e) => { e.preventDefault(); setColRangeInput(""); setCtxMenu({ x: e.clientX, y: e.clientY, col: col.name }); }}
                    title={`Click to select column "${col.name}" · Shift+click extends the range · Right-click for range select`}
                  >
                    {/* Fixed-height swap: the number shows at rest, the checkbox on
                        hover or when ticked — the row never changes height. */}
                    <span className="inline-flex h-4 items-center justify-center">
                      <input
                        type="checkbox"
                        tabIndex={-1}
                        className={`h-3 w-3 accent-indigo-500 cursor-pointer pointer-events-none ${isChecked ? "inline-block" : "hidden group-hover:inline-block"}`}
                        checked={isChecked}
                        readOnly
                      />
                      <span className={isChecked ? "hidden" : "group-hover:hidden"}>{colIdx + 1}</span>
                    </span>
                  </th>
                );
              })}
            </tr>

            {/* Column headers */}
            <tr className="bg-gray-50 border-b border-gray-200">
              <th
                className="px-1 py-2 text-center text-gray-400 text-xs font-normal border-r border-gray-200 select-none sticky left-0 bg-gray-50 z-20 align-top"
                style={{ width: HASH_COL_W, minWidth: HASH_COL_W, maxWidth: HASH_COL_W }}
                title="Select / clear all visible rows"
              >
                {/* h-5 matches the sort button, so this sits on the same line as
                    the column names rather than centring against the tallest
                    header (the ones carrying a missing-value badge). */}
                <span className="flex h-5 items-center justify-center">
                  <input
                    type="checkbox"
                    className={`h-3 w-3 accent-indigo-500 cursor-pointer transition-opacity ${checkedRows.size > 0 ? "opacity-100" : "opacity-30 hover:opacity-100"}`}
                    checked={allRowsChecked}
                    ref={(el) => { if (el) el.indeterminate = checkedRows.size > 0 && !allRowsChecked; }}
                    onChange={toggleAllRows}
                  />
                </span>
              </th>
              {columns.map((col, colIdx) => {
                const sortKey = sortKeys.find((k) => k.col === col.name);
                const isPrimarySort = sortCol === col.name;
                const serverBadge = columnBadges[col.name];
                // Server counts cover the whole frame; the preview-derived
                // count is the fallback until that request lands.
                const nMissing = resolvedMissingCounts[col.name] ?? 0;
                const nImplausible = serverBadge?.n_implausible ?? 0;
                const range =
                  serverBadge && serverBadge.min != null && serverBadge.max != null
                    ? {
                        min: serverBadge.min,
                        max: serverBadge.max,
                        n_valid: serverBadge.n_valid ?? 0,
                        minExcl: serverBadge.min_excl_flagged,
                        maxExcl: serverBadge.max_excl_flagged,
                      }
                    : null;
                const isDragOver = dropIdx === colIdx && dragIdx !== colIdx;
                const frozen = isFrozenCol(colIdx);
                const draggable = !frozen && renameCol !== col.name;
                const isFocused = focusedCol === col.name;
                return (
                  <th
                    key={col.name}
                    data-grid-header-col={colIdx}
                    data-focused-col={isFocused ? "true" : undefined}
                    draggable={draggable}
                    onMouseDown={(e) => {
                      if ((e.ctrlKey || e.metaKey) && e.shiftKey) {
                        e.preventDefault();
                        e.stopPropagation();
                        selectVisibleColumn(col.name, true);
                      }
                    }}
                    onClickCapture={(e) => {
                      if ((e.ctrlKey || e.metaKey) && e.shiftKey) {
                        e.preventDefault();
                        e.stopPropagation();
                      }
                    }}
                    onDragStart={(e) => {
                      if ((e.ctrlKey || e.metaKey) && e.shiftKey) {
                        e.preventDefault();
                        return;
                      }
                      if (!draggable) { e.preventDefault(); return; }
                      setDragIdx(colIdx);
                      e.dataTransfer.effectAllowed = "move";
                      e.dataTransfer.setData("text/plain", String(colIdx));
                    }}
                    onDragOver={(e) => {
                      // Block dropping unfrozen → frozen region and vice versa
                      if (dragIdx === null) return;
                      const srcFrozen = isFrozenCol(dragIdx);
                      if (srcFrozen !== frozen) return;
                      e.preventDefault();
                      e.dataTransfer.dropEffect = "move";
                      setDropIdx(colIdx);
                    }}
                    onDragLeave={() => { if (dropIdx === colIdx) setDropIdx(null); }}
                    onDrop={(e) => {
                      e.preventDefault();
                      if (dragIdx !== null && dragIdx !== colIdx && isFrozenCol(dragIdx) === frozen) {
                        commitColumnReorder(dragIdx, colIdx);
                      }
                      setDragIdx(null);
                      setDropIdx(null);
                    }}
                    onDragEnd={() => { setDragIdx(null); setDropIdx(null); }}
                    onContextMenu={(e) => { e.preventDefault(); setColRangeInput(""); setCtxMenu({ x: e.clientX, y: e.clientY, col: col.name }); }}
                    className={`relative px-2 py-2 border-r border-gray-200 align-top transition-colors
                      ${frozen ? `sticky z-20 ${isFocused ? "bg-indigo-100 ring-2 ring-inset ring-indigo-400" : "bg-gray-50"}` : "min-w-[130px] max-w-[200px]"}
                      ${!frozen && isFocused ? "bg-indigo-100 ring-2 ring-inset ring-indigo-400" : !frozen && checkedCols.has(col.name) ? "bg-indigo-100/60" : ""}
                      ${renameCol === col.name || frozen ? "" : "cursor-grab active:cursor-grabbing select-none"}
                      ${dragIdx === colIdx ? "opacity-40" : ""}
                      ${isDragOver ? "border-l-2 border-l-indigo-500" : ""}`}
                    style={frozen ? { left: frozenLeft(colIdx), width: FROZEN_COL_W, minWidth: FROZEN_COL_W, maxWidth: FROZEN_COL_W } : undefined}
                    title="Ctrl/Cmd+Shift+click selects the visible column"
                  >
                    {/* Drag handle, pulled out of the flow and pinned to the
                        top edge. Inline it pushed the type badge and the name
                        right by its own width, so headers no longer lined up
                        with each other or with the cells below. */}
                    <span
                      className="absolute top-0 left-1/2 -translate-x-1/2 text-gray-300 text-[8px] leading-none cursor-grab select-none"
                      title="Drag to reorder"
                      aria-hidden="true"
                    >
                      ⠿
                    </span>
                    <div className="flex flex-col gap-1">
                      <div className="flex items-center gap-1 justify-between">
                        <div className="flex items-center gap-1.5 min-w-0">
                          <button
                            onClick={() => cycleKind(col.name)}
                            title={`Type: ${col.kind} — click to change`}
                            className={`text-[9px] font-bold px-1.5 py-0.5 rounded border flex-shrink-0 transition-colors ${KIND_STYLE[col.kind] ?? KIND_STYLE.text}`}
                          >
                            {KIND_LABEL[col.kind] ?? col.kind}
                          </button>
                          {renameCol === col.name ? (
                            <input ref={renameRef}
                              className="text-xs font-medium text-gray-900 bg-white border border-indigo-400 rounded px-1 py-0 w-24 focus:outline-none select-text"
                              value={renameVal}
                              onClick={(e) => e.stopPropagation()}
                              onMouseDown={(e) => e.stopPropagation()}
                              onChange={(e) => setRenameVal(e.target.value)}
                              onKeyDown={(e) => { e.stopPropagation(); if (e.key === "Enter") commitRename(); if (e.key === "Escape") setRenameCol(null); }}
                              onBlur={commitRename}
                            />
                          ) : (
                            <span
                              className={`text-left text-xs font-medium truncate cursor-text ${
                                col.analysis_excluded
                                  ? "text-gray-400 line-through"
                                  : /^Column_\d+$/.test(col.name)
                                  ? "text-gray-400 italic"
                                  : "text-gray-700"
                              }`}
                              onDoubleClick={() => startRename(col.name)}
                              onMouseEnter={(e) => {
                                const el = e.currentTarget;
                                // Only when the text is actually clipped —
                                // a tooltip repeating a fully visible name is
                                // noise.
                                if (el.scrollWidth <= el.clientWidth) return;
                                const r = el.getBoundingClientRect();
                                setNameTip({
                                  text: col.label && col.label !== col.name
                                    ? `${col.name} — ${col.label}`
                                    : col.name,
                                  x: r.left,
                                  y: r.bottom + 6,
                                });
                              }}
                              onMouseLeave={() => setNameTip(null)}
                              title={col.analysis_excluded ? "Excluded from analysis · double-click to rename" : "Double-click to rename"}>
                              {col.name}
                            </span>
                          )}
                          {col.analysis_excluded && (
                            <span className="flex-shrink-0 text-[8px] font-bold px-1 py-0.5 rounded bg-violet-100 text-violet-600 border border-violet-300"
                              title="Excluded from analysis (kept in the dataset)">excl</span>
                          )}
                        </div>
                        <span className="flex-shrink-0 flex h-5 items-center rounded overflow-hidden">
                          {(["asc", "desc"] as const).map((dir) => {
                            const active = sortKey?.dir === dir;
                            return (
                              <button
                                key={dir}
                                onClick={() => sortBy(col.name, dir)}
                                title={dir === "asc" ? "Sort ascending" : "Sort descending"}
                                aria-pressed={active}
                                className={`text-[10px] w-4 h-5 flex items-center justify-center transition-colors
                                  ${active && isPrimarySort
                                    ? "text-indigo-600 bg-indigo-100"
                                    : active
                                      ? "text-indigo-400 bg-indigo-50"
                                      : "text-gray-300 hover:text-gray-500 hover:bg-gray-100"}`}
                              >
                                {dir === "asc" ? "▲" : "▼"}
                              </button>
                            );
                          })}
                        </span>
                      </div>
                      {(nMissing > 0 || nImplausible > 0 || range) && (
                        <div className="flex justify-start items-center gap-1 flex-wrap">
                          {nMissing > 0 && (() => {
                            // Denominator: the server counts over the whole
                            // frame; preview is capped at 2000 rows, so falling
                            // back to it would state a percentage of the top of
                            // the file as if it described the column.
                            const denom = badgeRows || preview.length;
                            const pct = denom ? (nMissing / denom) * 100 : 0;
                            const pctLabel = pct >= 10 ? pct.toFixed(0) : pct.toFixed(1);
                            return (
                              <button
                                onClick={() => {
                                  setShowMissingOnly(true);
                                  setFilters((prev) => ({ ...prev, [col.name]: "" }));
                                }}
                                title={`${nMissing} missing values (${pctLabel}% of ${denom} rows) — click to filter`}
                                className="flex-shrink-0 text-[8px] font-semibold px-1 py-0.5 rounded bg-amber-100 text-amber-700 border border-amber-300 hover:bg-amber-200 transition-colors"
                              >
                                {nMissing}✕ · {pctLabel}%
                              </button>
                            );
                          })()}
                          {nImplausible > 0 && (() => {
                            const denom = badgeRows || preview.length;
                            const pct = denom ? (nImplausible / denom) * 100 : 0;
                            const pctLabel = pct >= 10 ? pct.toFixed(0) : pct.toFixed(1);
                            return (
                              <span
                                title={
                                  `${nImplausible} value(s) far outside the rest of the column `
                                  + `(${pctLabel}% of ${denom} rows). These are PRESENT, not missing — `
                                  + `they may be placeholder codes (999) or genuine extremes `
                                  + `(a glucose of 348). Check them before treating them either way. `
                                  + `They are excluded from the range shown beside this.`
                                }
                                className="flex-shrink-0 text-[8px] font-semibold px-1 py-0.5 rounded bg-orange-100 text-orange-700 border border-orange-300"
                              >
                                {nImplausible}⚠ · {pctLabel}%
                              </span>
                            );
                          })()}
                          {range && (
                            <span
                              title={
                                `Range across all ${badgeRows} rows: minimum ${range.min}, `
                                + `maximum ${range.max} (${range.n_valid} values; blanks excluded).`
                                + (range.minExcl != null
                                    ? ` Excluding the ${nImplausible} flagged value(s): `
                                      + `${range.minExcl}–${range.maxExcl}.`
                                    : "")
                              }
                              className="flex-shrink-0 text-[8px] font-semibold px-1 py-0.5 rounded bg-sky-100 text-sky-700 border border-sky-300"
                            >
                              {fmtRange(range.min)}–{fmtRange(range.max)}
                            </span>
                          )}
                        </div>
                      )}
                    </div>
                  </th>
                );
              })}
            </tr>

            {/* Filter row */}
            {showFilters && (
              <tr className="bg-gray-50 border-b border-gray-200">
                <td
                  className="border-r border-gray-200 sticky left-0 bg-gray-50 z-20"
                  style={{ width: HASH_COL_W, minWidth: HASH_COL_W, maxWidth: HASH_COL_W }}
                />
                {columns.map((col, colIdx) => {
                  const frozen = isFrozenCol(colIdx);
                  return (
                    <td
                      key={col.name}
                      className={`px-1.5 py-1 border-r border-gray-200 ${frozen ? "sticky bg-gray-50 z-20" : ""}`}
                      style={frozen ? { left: frozenLeft(colIdx), width: FROZEN_COL_W, minWidth: FROZEN_COL_W, maxWidth: FROZEN_COL_W } : undefined}
                    >
                      <input
                        className="w-full bg-white border border-gray-300 rounded px-2 py-0.5 text-xs text-gray-700
                          placeholder-gray-300 focus:outline-none focus:border-indigo-400"
                        placeholder="filter…"
                        value={filters[col.name] ?? ""}
                        onChange={(e) =>
                          setFilters((prev) => ({ ...prev, [col.name]: e.target.value }))
                        }
                      />
                    </td>
                  );
                })}
              </tr>
            )}
          </thead>

          <tbody>
            {padTop > 0 && (
              <tr aria-hidden="true"><td colSpan={columns.length + 1} style={{ height: padTop, padding: 0, border: 0 }} /></tr>
            )}
            {visibleRows.map((row, windowIdx) => {
              const visualIdx = startIdx + windowIdx;
              const origIdx = row._idx as number;
              const rowChecked = checkedRows.has(origIdx);
              // Excluded by Select Cases. By default the row stays and reads
              // as excluded, which is what SPSS does with a filtered case —
              // hiding by default would make the sheet's row count disagree
              // with the file for a filter the user may have forgotten. The
              // "Only selected" toggle drops them on request; edits survive
              // either way because every one of them addresses `_idx`, the
              // position in the unfiltered frame.
              const rowExcluded = excludedRows.has(origIdx);
              // The row the cursor is in. On a wide sheet the cell you are
              // editing scrolls out of sight long before its row does, and
              // without a band there is nothing left tying the values under
              // the cursor to the row they belong to.
              const rowActive = activeRow === origIdx;
              return (
                <tr
                  key={origIdx}
                  className={`group border-t border-gray-100 transition-colors ${rowExcluded ? "opacity-40" : ""} ${rowActive ? "bg-indigo-50/70" : "hover:bg-gray-50"}`}
                  style={{ height: ROW_H }}
                  title={rowExcluded ? "Excluded by Select Cases — analyses skip this row" : undefined}
                >
                  <td
                    className={`px-1 py-1.5 text-gray-400 text-[11px] border-r border-gray-200 select-none text-center cursor-pointer sticky left-0 z-10 whitespace-nowrap ${rowChecked ? "bg-indigo-100/80" : rowActive ? "bg-indigo-100/70 text-indigo-700 font-medium" : "bg-white group-hover:bg-gray-50"}`}
                    style={{ width: HASH_COL_W, minWidth: HASH_COL_W, maxWidth: HASH_COL_W }}
                    onMouseDown={(e) => {
                      if ((e.ctrlKey || e.metaKey) && e.shiftKey) {
                        e.preventDefault();
                        selectVisibleRow(origIdx, true);
                        return;
                      }
                      // Prevent shift+click text selection before the range-tick
                      if (e.shiftKey) e.preventDefault();
                    }}
                    onClick={(e) => {
                      if ((e.ctrlKey || e.metaKey) && e.shiftKey) return;
                      tickRow(origIdx, e.shiftKey);
                    }}
                    onContextMenu={(e) => { e.preventDefault(); setRowRangeInput(""); setRowCtx({ x: e.clientX, y: e.clientY, idx: origIdx }); }}
                    title={`Original row #${origIdx + 1}${rowExcluded ? " · excluded by Select Cases" : ""} · Click to select the row · Shift+click extends the range · Right-click for range select`}
                  >
                    {/* Checkbox reveals on row hover or when checked; otherwise the
                        row number shows. Keeps the 30px gutter uncluttered. The
                        whole gutter cell is the click target — the checkbox itself
                        is display-only. */}
                    <input
                      type="checkbox"
                      tabIndex={-1}
                      className={`h-3 w-3 accent-indigo-500 cursor-pointer pointer-events-none ${rowChecked ? "inline-block" : "hidden group-hover:inline-block"}`}
                      checked={rowChecked}
                      readOnly
                    />
                    {/* Struck through when excluded, the way SPSS marks a
                        filtered case — the row is present but not in the
                        analysis, and that distinction has to be visible
                        without hovering. */}
                    <span className={`${rowChecked ? "hidden" : "group-hover:hidden"} ${rowExcluded ? "line-through" : ""}`}>{visualIdx + 1}</span>
                  </td>

                  {columns.map((col, colIdx) => {
                    const isEditing = editCell?.rowIdx === origIdx && editCell?.col === col.name;
                    const cellVal   = row[col.name];
                    const isNull    = cellVal === null || cellVal === undefined;
                    const isSel     = selectedCells.has(cellKey(origIdx, col.name));
                    const frozen    = isFrozenCol(colIdx);
                    // Whole-line tint when the row or the column is ticked for
                    // bulk delete — the selection must be visible along its full
                    // length, not only at the gutter checkbox.
                    const ticked    = rowChecked || checkedCols.has(col.name);
                    const isFocused = focusedCol === col.name;

                    return (
                      <td
                        key={col.name}
                        data-grid-row={origIdx}
                        data-grid-col={colIdx}
                        onMouseDown={(e) => {
                          if (!isEditing) beginCellSelection(origIdx, col.name, e);
                        }}
                        onMouseEnter={(e) => {
                          if (!isEditing) extendMouseSelection(origIdx, col.name, e);
                        }}
                        onDoubleClick={() => {
                          if (!isEditing) startEdit(origIdx, col.name);
                        }}
                        onContextMenu={(e) => {
                          e.preventDefault();
                          // If right-clicking an unselected cell, select just that cell
                          if (!selectedCells.has(cellKey(origIdx, col.name))) {
                            setSelectedCells(new Set([cellKey(origIdx, col.name)]));
                            setSelAnchor({ row: origIdx, col: col.name });
                            setSelFocus({ row: origIdx, col: col.name });
                          }
                          gridRef.current?.focus({ preventScroll: true });
                          setCellCtx({ x: e.clientX, y: e.clientY, row: origIdx, col: col.name });
                        }}
                        className={`border-r border-gray-200 font-mono text-xs transition-colors
                          ${frozen ? "sticky z-10 group-hover:bg-gray-50" : ""}
                          ${isEditing
                            ? "p-0 bg-indigo-50"
                            : isSel
                              ? "px-3 py-1.5 cursor-pointer bg-blue-100 outline outline-1 outline-blue-400"
                              : isNull
                                ? `px-3 py-1.5 cursor-pointer ${ticked ? "bg-indigo-50" : "bg-amber-50/60 hover:bg-amber-100/60"}`
                                : `px-3 py-1.5 cursor-pointer hover:bg-indigo-50/50 ${ticked ? "bg-indigo-50" : isFocused ? "bg-indigo-50/50" : frozen ? (rowActive ? "bg-indigo-50/70" : "bg-white") : ""}`}
                          ${isEditing ? "" : "whitespace-nowrap overflow-hidden"}`}
                        style={frozen ? { left: frozenLeft(colIdx), width: FROZEN_COL_W, minWidth: FROZEN_COL_W, maxWidth: FROZEN_COL_W } : undefined}
                      >
                        {isEditing ? (
                          <input
                            ref={inputRef}
                            className="w-full bg-white border border-indigo-400 rounded-sm px-3 py-1.5 text-xs text-gray-900 focus:outline-none"
                            value={editValue}
                            onChange={(e) => setEditValue(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") {
                                e.preventDefault();
                                void commitEdit(true);
                                moveSelectionFocus(1, 0, false, false);
                              }
                              if (e.key === "Tab") {
                                e.preventDefault();
                                void commitEdit(true);
                                moveSelectionFocus(0, e.shiftKey ? -1 : 1, false, false);
                              }
                              // Arrow keys commit the edit and move the selection
                              // so navigation keeps flowing after a value change
                              // (Excel-style). Left/Right only navigate when the
                              // text cursor is at the boundary, so in-value cursor
                              // movement still works.
                              if (e.key === "ArrowUp") {
                                e.preventDefault();
                                void commitEdit(true);
                                moveSelectionFocus(-1, 0, false, false);
                              }
                              if (e.key === "ArrowDown") {
                                e.preventDefault();
                                void commitEdit(true);
                                moveSelectionFocus(1, 0, false, false);
                              }
                              if (e.key === "ArrowLeft" && e.currentTarget.selectionStart === 0) {
                                e.preventDefault();
                                void commitEdit(true);
                                moveSelectionFocus(0, -1, false, false);
                              }
                              if (e.key === "ArrowRight" && e.currentTarget.selectionStart === e.currentTarget.value.length) {
                                e.preventDefault();
                                void commitEdit(true);
                                moveSelectionFocus(0, 1, false, false);
                              }
                              if (e.key === "Escape") {
                                setEditCell(null);
                                requestAnimationFrame(() => gridRef.current?.focus({ preventScroll: true }));
                              }
                            }}
                            onBlur={() => { void commitEdit(false); }}
                          />
                        ) : isNull ? (
                          <span className="text-amber-400 italic text-[10px] font-medium">null</span>
                        ) : (
                          <span
                            className={`block truncate ${col.kind === "numeric" ? "text-gray-700" : "text-gray-600"}`}
                            style={{ maxWidth: frozen ? undefined : CELL_MAX_W }}
                            // Clipped text is unreadable without this; the cell
                            // editor still holds the whole value.
                            title={String(cellVal)}
                          >
                            {(() => {
                              // Always derive display from the raw stored value + the
                              // CURRENT decimals setting — never trust a stale display
                              // string. A hand-typed value can be stored as a string
                              // (e.g. right after edit, before the next full reload),
                              // so coerce with Number() rather than gating on typeof.
                              if (col.name in columnDecimals) {
                                const n = typeof cellVal === "number" ? cellVal : Number(cellVal);
                                if (Number.isFinite(n)) return n.toFixed(columnDecimals[col.name]);
                              }
                              return String(cellVal);
                            })()}
                          </span>
                        )}
                      </td>
                    );
                  })}
                </tr>
              );
            })}

            {padBottom > 0 && (
              <tr aria-hidden="true"><td colSpan={columns.length + 1} style={{ height: padBottom, padding: 0, border: 0 }} /></tr>
            )}
            {displayRows.length === 0 && (
              <tr>
                <td
                  colSpan={columns.length + 1}
                  className="px-6 py-16 text-center text-gray-400 text-sm"
                >
                  No rows match the current filters
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* ── Legend ── */}
      <div className="flex-shrink-0 flex items-center gap-4 text-[10px] text-gray-400 px-1">
        <span>Click a <span className="text-blue-600">type badge</span> to toggle num / cat / txt / date</span>
        <span>·</span>
        <span>Double-click <span className="text-gray-500">header</span> to rename · Right-click to delete</span>
        <span>·</span>
        <span>Click to select · Double-click / Enter to edit · Drag or Shift+arrows for range · Ctrl/Cmd+C/X/V</span>
      </div>

      {/* ── Right-click context menu ──
          Sections, top to bottom: values in the column, its type, the column
          as a whole (clipboard and placement), selection, then delete. */}
      {ctxMenu && (() => {
        const menuCol = columns.find((c) => c.name === ctxMenu.col);
        const menuColIdx = columns.findIndex((c) => c.name === ctxMenu.col);
        const missingCount = resolvedMissingCounts[ctxMenu.col] ?? 0;
        return (
        <div ref={ctxRef}
          className="fixed z-50 bg-white border border-gray-200 rounded-xl shadow-xl py-1 w-56"
          style={columnMenuStyle}
          role="menu">
          <div className="sticky top-0 z-10 bg-white px-3 py-1.5 border-b border-gray-100 flex items-center gap-1.5">
            <span className="text-xs font-semibold text-gray-700 truncate">{ctxMenu.col}</span>
            {menuCol && (
              <span className="shrink-0 text-[10px] px-1 rounded bg-gray-100 text-gray-500">{menuCol.kind}</span>
            )}
            {missingCount > 0 && (
              <span className="shrink-0 ml-auto text-[10px] text-amber-600">{missingCount} missing</span>
            )}
          </div>

          <button onClick={() => { startRename(ctxMenu.col); setCtxMenu(null); }}
            className={MENU_ITEM_CLS}>
            <Pencil className={MENU_ICON_CLS} /> Rename
          </button>

          <MenuSection label="Values" />
          <button onClick={() => {
            setValueLabelDraft(menuCol?.value_labels ? { ...menuCol.value_labels } : {});
            setValueLabelCol(ctxMenu.col);
            setCtxMenu(null);
          }}
            className={MENU_ITEM_CLS}>
            <Tags className={MENU_ICON_CLS} /> Value Labels
          </button>
          <button onClick={() => { setFindReplaceCol(ctxMenu.col); setCtxMenu(null); }}
            title="Convert value: swap codes (e.g. 1 ↔ 2) or recode missing → 0"
            className={MENU_ITEM_CLS}>
            <Replace className={MENU_ICON_CLS} /> Convert value…
          </button>
          {missingCount > 0 && (
            <ColMenuGroup
              icon={<PaintBucket className="w-3.5 h-3.5 shrink-0" />}
              label={`Fill ${missingCount} blanks`}
              groupKey="fill" activeKey={openSub} setActiveKey={setOpenSub} flip={subFlip} tone="amber">
              <button onClick={() => { fillBlanks(ctxMenu.col, "__mean__"); }} className={FILL_ITEM_CLS}>Mean</button>
              <button onClick={() => { fillBlanks(ctxMenu.col, "__median__"); }} className={FILL_ITEM_CLS}>Median</button>
              <button onClick={() => { fillBlanks(ctxMenu.col, "0"); }} className={FILL_ITEM_CLS}>Zero</button>
              <button onClick={() => { fillBlanks(ctxMenu.col, "__mice__"); }} className={FILL_ITEM_CLS}>
                MICE (multiple imputation)
              </button>
              <button onClick={() => { fillBlanks(ctxMenu.col, "__rownum__"); }} className={FILL_ITEM_CLS}>
                Case number (1…n)
              </button>
              <button onClick={() => { setFormulaFor(ctxMenu.col); setFormulaErr(null); setCtxMenu(null); }}
                className={FILL_ITEM_CLS}>
                Compute from other columns...
              </button>
              {fillMode === ctxMenu.col ? (
                <div className="px-3 py-1 flex items-center gap-1">
                  <input ref={fillRef} autoFocus
                    className="text-xs border border-gray-300 rounded px-1.5 py-0.5 w-20 focus:outline-none focus:border-indigo-400"
                    placeholder="value"
                    value={fillVal}
                    onChange={(e) => setFillVal(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") { fillBlanks(ctxMenu.col, fillVal); setFillMode(null); setFillVal(""); }
                      if (e.key === "Escape") { setFillMode(null); setFillVal(""); }
                    }}
                  />
                  <button onClick={() => { fillBlanks(ctxMenu.col, fillVal); setFillMode(null); setFillVal(""); }}
                    className="text-[10px] px-1.5 py-0.5 bg-indigo-600 text-white rounded hover:bg-indigo-700">Fill</button>
                </div>
              ) : (
                <button onClick={() => { setFillMode(ctxMenu.col); setFillVal(""); }} className={FILL_ITEM_CLS}>
                  Custom value...
                </button>
              )}
            </ColMenuGroup>
          )}

          <MenuSection label="Type and format" />
          <button onClick={() => { cycleKind(ctxMenu.col); setCtxMenu(null); }}
            className={MENU_ITEM_CLS}>
            <Shapes className={MENU_ICON_CLS} /> Change type
          </button>
          <button onClick={() => { setParseDateCol(ctxMenu.col); setCtxMenu(null); }}
            className={MENU_ITEM_CLS}>
            <CalendarDays className={MENU_ICON_CLS} /> Parse as date…
          </button>
          {menuCol?.kind === "numeric" && (
            <div className="px-3 py-1 flex items-center gap-2"
              title={'Also applied to Summary, Histogram and Table 1 metrics. "A" = automatic (0 decimals for integer columns, 2 otherwise).'}>
              <Hash className={MENU_ICON_CLS} />
              <span className="text-xs text-gray-700">Decimals</span>
              <div className="flex items-center gap-px ml-auto">
                {[0, 1, 2, 3, 4, "auto"].map((d) => (
                  <button key={String(d)}
                    onClick={() => {
                      if (d === "auto") {
                        clearColumnDecimals(ctxMenu.col);
                      } else {
                        setColumnDecimals(ctxMenu.col, d as number);
                      }
                      setCtxMenu(null);
                    }}
                    className={`text-[10px] w-4 h-5 rounded flex items-center justify-center transition-colors ${
                      (d === "auto" && !(ctxMenu.col in columnDecimals)) || columnDecimals[ctxMenu.col] === d
                        ? "bg-indigo-600 text-white"
                        : "bg-gray-100 text-gray-600 hover:bg-gray-200"
                    }`}>
                    {d === "auto" ? "A" : d}
                  </button>
                ))}
              </div>
            </div>
          )}
          <button onClick={() => {
            setColumnAnalysisExcluded(ctxMenu.col, !(menuCol?.analysis_excluded ?? false));
            setCtxMenu(null);
          }}
            className={MENU_ITEM_CLS}>
            {menuCol?.analysis_excluded
              ? <><Eye className={MENU_ICON_CLS} /> Include in analysis</>
              : <><EyeOff className={MENU_ICON_CLS} /> Exclude from analysis</>}
          </button>

          <MenuSection label="Column" />
          <button onClick={() => { void copyColumn(ctxMenu.col); }}
            className={MENU_ITEM_CLS}>
            <Copy className={MENU_ICON_CLS} /> Copy column
          </button>
          <button onClick={() => { void pasteColumn(ctxMenu.col); }}
            title="Paste a copied column from the clipboard as a new column after this one (works across windows)"
            className={MENU_ITEM_CLS}>
            <ClipboardPaste className={MENU_ICON_CLS} /> Paste column
          </button>
          <button onClick={() => duplicateColumn(ctxMenu.col)}
            className={MENU_ITEM_CLS}>
            <CopyPlus className={MENU_ICON_CLS} /> Duplicate column
          </button>
          <ColMenuGroup icon={<Plus className={MENU_ICON_CLS} />} label="Insert"
            groupKey="insert" activeKey={openSub} setActiveKey={setOpenSub} flip={subFlip}>
            <button onClick={() => { setCtxMenu(null); addColumn(menuColIdx); }}
              className={MENU_ITEM_CLS}>
              <ArrowLeftToLine className={MENU_ICON_CLS} /> Insert column left
            </button>
            <button onClick={() => { setCtxMenu(null); addColumn(menuColIdx + 1); }}
              className={MENU_ITEM_CLS}>
              <ArrowRightToLine className={MENU_ICON_CLS} /> Insert column right
            </button>
          </ColMenuGroup>
          <ColMenuGroup icon={<MoveHorizontal className={MENU_ICON_CLS} />} label="Move and freeze"
            groupKey="position" activeKey={openSub} setActiveKey={setOpenSub} flip={subFlip}>
            <button onClick={() => sendToEnd(ctxMenu.col)}
              className={MENU_ITEM_CLS}>
              <ArrowRightToLine className={MENU_ICON_CLS} /> Send to end
            </button>
            <button onClick={() => { setMoveCol(ctxMenu.col); setCtxMenu(null); }}
              className={MENU_ITEM_CLS}>
              <MapPin className={MENU_ICON_CLS} /> Send to position…
            </button>
            <div className="border-t border-gray-100 my-0.5" />
            <button
              onClick={() => {
                if (menuColIdx >= 0) setFrozenCount(menuColIdx + 1);
                setCtxMenu(null);
              }}
              className={MENU_ITEM_CLS}>
              <Snowflake className={MENU_ICON_CLS} /> Freeze up to here
            </button>
            {frozenCount > 0 && (
              <button
                onClick={() => { setFrozenCount(0); setCtxMenu(null); }}
                className={MENU_ITEM_CLS}>
                <Snowflake className={MENU_ICON_CLS} /> Unfreeze all
              </button>
            )}
          </ColMenuGroup>

          <MenuSection label="Table" />
          <ColMenuGroup icon={<ListChecks className={MENU_ICON_CLS} />} label="Select columns"
            groupKey="select" activeKey={openSub} setActiveKey={setOpenSub} flip={subFlip}>
            {/* Range spec uses the 1-based numbers of the column-number row */}
            <div className="px-3 py-1.5">
              <input
                type="text"
                value={colRangeInput}
                onChange={(e) => setColRangeInput(e.target.value)}
                onKeyDown={(e) => {
                  e.stopPropagation();
                  if (e.key === "Enter" && applyColRangeSpec(colRangeInput) > 0) setCtxMenu(null);
                  if (e.key === "Escape") setCtxMenu(null);
                }}
                placeholder="Select e.g. 3-10, 15"
                className="w-full border border-gray-200 rounded px-1.5 py-1 text-[11px]
                  placeholder-gray-300 focus:outline-none focus:border-indigo-400"
              />
            </div>
            <button onClick={() => {
              if (applyColRangeSpec(colRangeInput) > 0) setCtxMenu(null);
            }}
              className={MENU_ITEM_CLS}>
              Select column range
            </button>
            <button onClick={() => {
              tickColsFromHere(menuColIdx);
              setCtxMenu(null);
            }}
              className={MENU_ITEM_CLS}>
              Select here → end
            </button>
            <button onClick={() => { invertCheckedCols(); setCtxMenu(null); }}
              className={MENU_ITEM_CLS}>
              Invert selection
            </button>
            {(checkedCols.size > 0 || checkedRows.size > 0) && (
              <button onClick={() => { clearChecks(); setCtxMenu(null); }}
                className={MENU_ITEM_CLS}>
                Clear selection
              </button>
            )}
          </ColMenuGroup>
          <button onClick={openSuggestNames}
            className={MENU_ITEM_CLS}>
            <Lightbulb className={MENU_ICON_CLS} /> Suggest names…
          </button>

          <div className="border-t border-gray-100 mt-1" />
          <button onClick={() => deleteColumn(ctxMenu.col)}
            className="w-full text-left px-3 py-1.5 text-xs text-red-600 hover:bg-red-50 flex items-center gap-2">
            <Trash2 className="w-3.5 h-3.5 shrink-0" /> Delete column
          </button>
        </div>
        );
      })()}

      {/* ── Cell right-click context menu ── */}
      {cellCtx && (
        <div ref={cellCtxRef}
          className="fixed z-50 bg-white border border-gray-200 rounded-xl shadow-xl py-1 w-48"
          style={cellMenuStyle}
          role="menu">
          <div className="sticky top-0 z-10 bg-white px-3 py-1.5 text-xs text-gray-400 font-medium border-b border-gray-100 truncate">
            {selectedCells.size > 1
              ? `${selectedCells.size} cells selected`
              : `Row ${cellCtx.row + 1}, ${cellCtx.col}`}
          </div>
          <button onClick={() => { clearSelectedCells(); setCellCtx(null); }}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <Eraser className={MENU_ICON_CLS} /> Clear {selectedCells.size > 1 ? `${selectedCells.size} cells` : "cell"}
          </button>
          <button onClick={() => { copyCells(); setCellCtx(null); }}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <Copy className={MENU_ICON_CLS} /> Copy {selectedCells.size > 1 ? `${selectedCells.size} cells` : "cell"}
          </button>
          <button onClick={() => { void cutCells(); setCellCtx(null); }}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <Scissors className={MENU_ICON_CLS} /> Cut {selectedCells.size > 1 ? `${selectedCells.size} cells` : "cell"}
          </button>
          <button onClick={async () => {
            setCellCtx(null);
            try {
              const text = await navigator.clipboard.readText();
              if (text.trim()) await pasteCellsAt(cellCtx.row, cellCtx.col, text);
            } catch { /* clipboard denied */ }
          }}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <ClipboardPaste className={MENU_ICON_CLS} /> Paste here
          </button>
          <div className="border-t border-gray-100 mt-0.5" />
          <button onClick={() => {
            setCellOpFrom(""); setCellOpTo("");
            setCellOp({ kind: "convert", x: cellCtx.x, y: cellCtx.y });
            setCellCtx(null);
          }}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <Replace className={MENU_ICON_CLS} /> Convert value…
          </button>
          <button onClick={() => {
            setCellOpFrom(""); setCellOpTo("");
            setCellOp({ kind: "fill", x: cellCtx.x, y: cellCtx.y });
            setCellCtx(null);
          }}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <PaintBucket className={MENU_ICON_CLS} /> Fill blanks with…
          </button>
        </div>
      )}

      {/* ── Convert value / Fill blanks dialog ── */}
      {cellOp && (
        <div ref={cellOpRef}
          className="fixed z-50 w-64 rounded-xl border border-gray-200 bg-white py-2 shadow-xl"
          style={{ left: Math.min(cellOp.x, (typeof window !== "undefined" ? window.innerWidth : 0) - 272), top: cellOp.y }}
          role="dialog"
          aria-label={cellOp.kind === "fill" ? "Fill blanks with" : "Convert value"}>
          <div className="border-b border-gray-100 px-3 pb-1.5 text-xs font-medium text-gray-500">
            {cellOp.kind === "fill" ? "Fill blanks with" : "Convert value"}
            <span className="ml-1 text-gray-400">
              · {selectedCells.size} cell{selectedCells.size === 1 ? "" : "s"} selected
            </span>
          </div>
          <div className="space-y-2 px-3 pt-2">
            {cellOp.kind === "convert" && (
              <label className="block text-[11px] text-gray-500">
                From
                <input
                  autoFocus
                  aria-label="Convert from"
                  value={cellOpFrom}
                  onChange={(e) => setCellOpFrom(e.target.value)}
                  placeholder="leave empty to set every selected cell"
                  className="mt-0.5 w-full rounded border border-gray-300 px-1.5 py-1 text-xs text-gray-800 outline-none focus:border-indigo-400"
                />
              </label>
            )}
            <label className="block text-[11px] text-gray-500">
              {cellOp.kind === "fill" ? "Value" : "To"}
              <input
                autoFocus={cellOp.kind === "fill"}
                aria-label={cellOp.kind === "fill" ? "Fill value" : "Convert to"}
                value={cellOpTo}
                onChange={(e) => setCellOpTo(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") { e.preventDefault(); void applyCellOp(); }
                  if (e.key === "Escape") { e.preventDefault(); setCellOp(null); }
                }}
                className="mt-0.5 w-full rounded border border-gray-300 px-1.5 py-1 text-xs text-gray-800 outline-none focus:border-indigo-400"
              />
            </label>
            <p className="text-[10px] leading-snug text-gray-400">
              {cellOp.kind === "fill"
                ? "Only cells that are currently empty are written; everything else is left alone."
                : cellOpFrom.trim()
                  ? "Only selected cells holding that value are changed."
                  : "Every selected cell is set to this value."}
            </p>
            <div className="flex justify-end gap-1.5 pt-0.5">
              <button onClick={() => setCellOp(null)}
                className="rounded px-2 py-1 text-xs text-gray-500 hover:bg-gray-100">
                Cancel
              </button>
              <button onClick={() => void applyCellOp()} disabled={cellOpBusy}
                className="rounded bg-indigo-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-50">
                {cellOpBusy ? "Applying…" : "Apply"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ── Row right-click context menu ── */}
      {rowCtx && (
        <div ref={rowCtxRef}
          className="fixed z-50 bg-white border border-gray-200 rounded-xl shadow-xl py-1 w-44"
          style={rowMenuStyle}
          role="menu">
          <div className="sticky top-0 z-10 bg-white px-3 py-1.5 text-xs text-gray-400 font-medium border-b border-gray-100">Row {rowCtx.idx + 1}</div>
          <button onClick={() => copyRow(rowCtx.idx)}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <Copy className={MENU_ICON_CLS} /> Copy row
          </button>
          <div className="border-t border-gray-100 mt-0.5" />
          <button onClick={() => addRow(rowCtx.idx)}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <ArrowUpToLine className={MENU_ICON_CLS} /> Insert row above
          </button>
          <button onClick={() => addRow(rowCtx.idx + 1)}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <ArrowDownToLine className={MENU_ICON_CLS} /> Insert row below
          </button>
          {/* Bulk tick helpers — range spec uses the displayed gutter numbers */}
          <MenuSection label="Select rows" />
          <div className="px-3 py-1">
            <input
              type="text"
              value={rowRangeInput}
              onChange={(e) => setRowRangeInput(e.target.value)}
              onKeyDown={(e) => {
                e.stopPropagation();
                if (e.key === "Enter" && applyRowRangeSpec(rowRangeInput) > 0) setRowCtx(null);
                if (e.key === "Escape") setRowCtx(null);
              }}
              placeholder="Select e.g. 100-500, 750"
              className="w-full border border-gray-200 rounded px-1.5 py-1 text-[11px]
                placeholder-gray-300 focus:outline-none focus:border-indigo-400"
              autoFocus
            />
          </div>
          <button onClick={() => {
            if (applyRowRangeSpec(rowRangeInput) > 0) setRowCtx(null);
          }}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <ListChecks className={MENU_ICON_CLS} /> Select row range
          </button>
          <button onClick={() => {
            tickRowsFromHere(displayRows.findIndex((r) => (r._idx as number) === rowCtx.idx));
            setRowCtx(null);
          }}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <CornerRightDown className={MENU_ICON_CLS} /> Select here → end
          </button>
          <button onClick={() => { invertCheckedRows(); setRowCtx(null); }}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <ArrowLeftRight className={MENU_ICON_CLS} /> Invert selection
          </button>
          {checkedRows.size > 0 && (
            <button onClick={() => { clearChecks(); setRowCtx(null); }}
              className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
              <X className={MENU_ICON_CLS} /> Clear selection
            </button>
          )}
          <div className="border-t border-gray-100 mt-0.5" />
          <button onClick={() => { setRowCtx(null); setShowDedupe(true); }}
            className="w-full text-left px-3 py-1.5 text-xs text-gray-700 hover:bg-gray-50 flex items-center gap-2">
            <CopyMinus className={MENU_ICON_CLS} /> Delete duplicates…
          </button>
          <button onClick={() => deleteRow(rowCtx.idx)}
            className="w-full text-left px-3 py-1.5 text-xs text-red-600 hover:bg-red-50 flex items-center gap-2">
            <Trash2 className="w-3.5 h-3.5 shrink-0" /> Delete row
          </button>
        </div>
      )}

      {/* ── Compute-blanks Modal ── */}
      {formulaFor && (
        <FormulaFillModal
          colName={formulaFor}
          columns={columns}
          nBlanks={resolvedMissingCounts[formulaFor] ?? 0}
          busy={formulaBusy}
          error={formulaErr}
          onCancel={() => { setFormulaFor(null); setFormulaErr(null); }}
          onSubmit={async (formula) => {
            setFormulaBusy(true);
            setFormulaErr(null);
            const ok = await fillBlanks(formulaFor, "__formula__", formula);
            setFormulaBusy(false);
            // Stay open on failure so the expression is still there to fix;
            // retyping it from scratch after a typo is the whole complaint
            // this dialog exists to answer.
            if (ok) setFormulaFor(null);
          }}
        />
      )}

      {/* ── Value Labels Modal ── */}
      {valueLabelCol && (
        <ValueLabelsModal
          colName={valueLabelCol}
          columns={columns}
          preview={preview}
          draft={valueLabelDraft}
          setDraft={setValueLabelDraft}
          session={session}
          onClose={() => setValueLabelCol(null)}
          onApplied={bumpUndo}
        />
      )}

      {/* ── Find & Replace Modal ── */}
      {findReplaceCol && (
        <FindReplaceModal
          colName={findReplaceCol}
          columns={columns}
          preview={preview}
          session={session}
          onClose={() => setFindReplaceCol(null)}
          onApplied={bumpUndo}
        />
      )}

      {/* ── Parse as Date Modal ── */}
      {parseDateCol && (
        <ParseDatesModal
          colName={parseDateCol}
          columns={columns}
          session={session}
          onClose={() => setParseDateCol(null)}
          onApplied={bumpUndo}
        />
      )}

      {/* ── Send column to position ── */}
      {moveCol && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/30"
          onMouseDown={(e) => { if (e.target === e.currentTarget) setMoveCol(null); }}>
          <div className="bg-white rounded-xl shadow-2xl w-72" onMouseDown={(e) => e.stopPropagation()}>
            <div className="px-4 py-3 border-b border-gray-200">
              <h3 className="text-sm font-semibold text-gray-800">Send column to position</h3>
              <p className="text-[11px] text-gray-400 mt-0.5 truncate">{moveCol}</p>
            </div>
            <div className="px-4 py-3 space-y-2">
              <label className="text-xs text-gray-500">New position (1–{columns.length})</label>
              <input type="number" min={1} max={columns.length} autoFocus
                defaultValue={columns.findIndex((c) => c.name === moveCol) + 1}
                onKeyDown={(e) => { if (e.key === "Enter") moveToPosition(moveCol, parseInt((e.target as HTMLInputElement).value, 10)); if (e.key === "Escape") setMoveCol(null); }}
                id="move-pos-input"
                className="w-full text-sm border border-gray-300 rounded-lg px-3 py-1.5 focus:outline-none focus:border-indigo-400" />
              <p className="text-[10px] text-gray-400">Other columns shift to make room. The “#” and frozen columns stay pinned.</p>
            </div>
            <div className="px-4 py-3 border-t border-gray-200 flex justify-end gap-2">
              <button onClick={() => setMoveCol(null)} className="px-3 py-1.5 text-xs text-gray-500 border border-gray-200 rounded-lg hover:bg-gray-50">Cancel</button>
              <button onClick={() => { const el = document.getElementById("move-pos-input") as HTMLInputElement | null; moveToPosition(moveCol, el ? parseInt(el.value, 10) : 1); }}
                className="px-3 py-1.5 text-xs bg-indigo-600 text-white rounded-lg hover:bg-indigo-700">Send</button>
            </div>
          </div>
        </div>
      )}

      {/* ── Suggest names (bulk review) ── */}
      {suggestOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/30" onClick={() => setSuggestOpen(false)}>
          <div className="bg-white rounded-xl shadow-2xl w-[28rem] max-h-[80vh] flex flex-col" onClick={(e) => e.stopPropagation()}>
            <div className="px-5 py-3.5 border-b border-gray-200">
              <h3 className="text-sm font-semibold text-gray-800">Rename columns</h3>
              <p className="text-[11px] text-gray-400 mt-0.5">Edit any target name. Sentence-case suggestions are pre-filled and ticked; medical acronyms (LDL, DM…) keep their case — tick &amp; edit to change them too. Applying renames the ticked rows.</p>
            </div>
            <div className="flex-1 overflow-y-auto px-5 py-3 space-y-1">
              {(session?.columns ?? []).map((c) => {
                const changed = (suggestDraft[c.name] ?? c.name).trim() !== c.name;
                return (
                  <div key={c.name} className="flex items-center gap-2 text-xs">
                    <input type="checkbox" checked={suggestAccept[c.name] ?? false}
                      onChange={(e) => setSuggestAccept((p) => ({ ...p, [c.name]: e.target.checked }))}
                      className="accent-indigo-500 flex-shrink-0" />
                    <span className="font-mono text-gray-400 truncate w-32 flex-shrink-0" title={c.name}>{c.name}</span>
                    <span className="text-gray-300 flex-shrink-0">→</span>
                    <input
                      value={suggestDraft[c.name] ?? c.name}
                      onChange={(e) => {
                        setSuggestDraft((p) => ({ ...p, [c.name]: e.target.value }));
                        setSuggestAccept((p) => ({ ...p, [c.name]: e.target.value.trim() !== c.name }));
                      }}
                      className={`flex-1 text-xs border rounded px-2 py-0.5 focus:outline-none focus:border-indigo-400 ${changed ? "border-indigo-300 text-gray-900" : "border-gray-200 text-gray-500"}`} />
                  </div>
                );
              })}
            </div>
            <div className="px-5 py-3 border-t border-gray-200 flex items-center justify-between">
              <button onClick={() => setSuggestAccept((session?.columns ?? []).reduce((a, c) => ({ ...a, [c.name]: false }), {}))}
                className="text-xs text-gray-400 hover:text-gray-700">Untick all</button>
              <div className="flex gap-2">
                <button onClick={() => setSuggestOpen(false)} className="px-3 py-1.5 text-xs text-gray-500 border border-gray-200 rounded-lg hover:bg-gray-50">Cancel</button>
                <button onClick={applySuggestions} disabled={suggestBusy}
                  className="px-3 py-1.5 text-xs bg-indigo-600 text-white rounded-lg hover:bg-indigo-700 disabled:opacity-50">
                  {suggestBusy ? "Applying…" : "Apply ticked"}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ── Dictionary modal ────────────────────────────────────────────── */}
      {showDictionary && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40"
          onClick={() => setShowDictionary(false)}
        >
          <div
            className="bg-white rounded-2xl shadow-2xl w-full max-w-5xl max-h-[90vh] flex flex-col"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between px-5 pt-4 pb-3 border-b border-gray-100">
              <div className="flex flex-wrap items-center gap-2">
                <BookOpen size={18} className="text-indigo-500" />
                <h2 className="font-semibold text-gray-800">Variable Dictionary</h2>
                <span className="text-xs text-gray-400">
                  Edit labels, value codings, and metadata for every column.
                </span>
              </div>
              <button
                onClick={() => setShowDictionary(false)}
                className="p-1.5 rounded-lg text-gray-400 hover:text-gray-700 hover:bg-gray-100"
                aria-label="Close dictionary"
              >
                <X size={18} />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-4">
              <DataDictionaryPanel />
            </div>
          </div>
        </div>
      )}

      {/* Bulk-delete action bar — appears when any rows/columns are ticked. */}
      {(checkedRows.size > 0 || checkedCols.size > 0) && (
        <div className="absolute bottom-4 left-1/2 -translate-x-1/2 z-30 flex items-center gap-2 rounded-full bg-gray-900/95 backdrop-blur text-white pl-4 pr-1.5 py-1.5 shadow-xl text-xs">
          <span className="font-medium whitespace-nowrap">
            {[
              checkedRows.size > 0 ? `${checkedRows.size} row${checkedRows.size > 1 ? "s" : ""}` : null,
              checkedCols.size > 0 ? `${checkedCols.size} column${checkedCols.size > 1 ? "s" : ""}` : null,
            ].filter(Boolean).join(" · ")}
          </span>
          <button
            onClick={deleteChecked}
            className="rounded-full bg-red-500 hover:bg-red-600 px-3 py-1 font-medium transition-colors"
          >
            Delete
          </button>
          <button
            onClick={clearChecks}
            title="Clear selection (Esc)"
            className="w-6 h-6 rounded-full flex items-center justify-center text-gray-400 hover:text-white hover:bg-white/10 transition-colors"
          >
            ✕
          </button>
        </div>
      )}

      {/* Full column name for a header whose text is clipped. Fixed-position
          and pointer-events-none so it can escape the grid's scroll clipping
          without ever swallowing a click meant for the header. */}
      {nameTip && (
        <div
          role="tooltip"
          className="fixed z-50 pointer-events-none max-w-sm rounded-lg bg-gray-900/95 px-2.5 py-1.5 text-xs text-white shadow-lg"
          style={{
            left: Math.min(nameTip.x, window.innerWidth - 320),
            top: nameTip.y,
          }}
        >
          {nameTip.text}
        </div>
      )}
    </div>
  );
}
