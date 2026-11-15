import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { Link, useParams } from "react-router-dom";

import { Loading, Notice, PageHeader, StatusBadge } from "../components/ui";
import { useAsync } from "../hooks/useJob";
import { api, ApiError } from "../services/api";
import type { LayoutEdit, LineBox, PageDetail } from "../types/api";

type Box = [number, number, number, number];
type DragKind = "move" | "nw" | "ne" | "sw" | "se" | "draw";

interface DragState {
  kind: DragKind;
  startX: number;
  startY: number;
  origin: Box;
}

const MIN_BOX = 12;

function sourceBadge(line: LineBox): { label: string; tone: "ok" | "warn" | "busy" | "neutral" | "bad" } {
  if (line.excluded) return { label: "Dropped", tone: "bad" };
  if (line.source === "manual") return { label: "Reviewed", tone: "ok" };
  if (line.source === "ocr") return { label: `TrOCR ${Math.round(line.confidence * 100)}%`, tone: "warn" };
  if (line.source === "model") return { label: `Model ${Math.round(line.confidence * 100)}%`, tone: "busy" };
  return { label: "No text", tone: "neutral" };
}

export function ReviewPage() {
  const { profileId = "", pageId = "" } = useParams();
  const [texts, setTexts] = useState<Record<string, string>>({});
  const [initial, setInitial] = useState<Record<string, string>>({});
  const [activeLine, setActiveLine] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [mode, setMode] = useState<"select" | "draw">("select");
  const [draft, setDraft] = useState<Box | null>(null);
  const [drag, setDrag] = useState<DragState | null>(null);
  const [page, setPage] = useState<PageDetail | null>(null);
  const rowRefs = useRef<Record<number, HTMLDivElement | null>>({});
  const canvasRef = useRef<HTMLDivElement | null>(null);

  const loaded = useAsync(async () => {
    const [profile, pageDetail] = await Promise.all([
      api.getProfile(profileId),
      api.getPage(profileId, pageId),
    ]);
    return { profile, page: pageDetail };
  }, [profileId, pageId]);

  useEffect(() => {
    if (loaded.data?.page) setPage(loaded.data.page);
  }, [loaded.data?.page]);

  useEffect(() => {
    if (!page) return;
    const next: Record<string, string> = {};
    for (const line of page.lines) next[String(line.index)] = line.text ?? "";
    setTexts(next);
    setInitial(next);
  }, [page]);

  const dirty = useMemo(() => {
    const keys = new Set([...Object.keys(texts), ...Object.keys(initial)]);
    for (const key of keys) if ((texts[key] ?? "") !== (initial[key] ?? "")) return true;
    return false;
  }, [texts, initial]);

  const counts = useMemo(() => {
    const lines = page?.lines ?? [];
    return {
      reviewed: lines.filter((l) => l.source === "manual" && !l.excluded).length,
      dropped: lines.filter((l) => l.excluded).length,
    };
  }, [page]);

  const run = async (action: () => Promise<void>, success?: string) => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await action();
      if (success) setNotice(success);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "That change could not be saved.");
    } finally {
      setBusy(false);
    }
  };

  const saveTexts = (changes: Record<string, string>, message: string) =>
    run(async () => {
      if (!page) return;
      setPage(await api.updatePage(profileId, page.id, { line_texts: changes }));
    }, message);

  const save = () => {
    const changes: Record<string, string> = {};
    for (const [key, value] of Object.entries(texts)) {
      if (value !== (initial[key] ?? "")) changes[key] = value;
    }
    return saveTexts(changes, `Saved ${Object.keys(changes).length} line(s) as reviewed.`);
  };

  const applyEdit = (edit: LayoutEdit, message: string) =>
    run(async () => {
      if (!page) return;
      const updated = await api.editLayout(profileId, page.id, edit);
      setPage(updated);
      setDraft(null);
      setMode("select");
    }, message);

  // ---- pointer geometry (page pixels) -----------------------------------
  const toPage = useCallback(
    (clientX: number, clientY: number): [number, number] => {
      const rect = canvasRef.current?.getBoundingClientRect();
      if (!rect || !page) return [0, 0];
      return [
        ((clientX - rect.left) / rect.width) * page.width_px,
        ((clientY - rect.top) / rect.height) * page.height_px,
      ];
    },
    [page],
  );

  const startDrag = (event: ReactPointerEvent, kind: DragKind, origin: Box) => {
    event.preventDefault();
    event.stopPropagation();
    const [x, y] = toPage(event.clientX, event.clientY);
    canvasRef.current?.setPointerCapture(event.pointerId);
    setDrag({ kind, startX: x, startY: y, origin });
    if (kind === "draw") setDraft([x, y, 0, 0]);
  };

  const onPointerMove = (event: ReactPointerEvent) => {
    if (!drag || !page) return;
    const [x, y] = toPage(event.clientX, event.clientY);
    const dx = x - drag.startX;
    const dy = y - drag.startY;
    const [ox, oy, ow, oh] = drag.origin;
    let box: Box;
    switch (drag.kind) {
      case "move":
        box = [ox + dx, oy + dy, ow, oh];
        break;
      case "nw":
        box = [ox + dx, oy + dy, ow - dx, oh - dy];
        break;
      case "ne":
        box = [ox, oy + dy, ow + dx, oh - dy];
        break;
      case "sw":
        box = [ox + dx, oy, ow - dx, oh + dy];
        break;
      case "se":
        box = [ox, oy, ow + dx, oh + dy];
        break;
      default: {
        const x0 = Math.min(drag.startX, x);
        const y0 = Math.min(drag.startY, y);
        box = [x0, y0, Math.abs(dx), Math.abs(dy)];
      }
    }
    box = [
      Math.max(0, box[0]),
      Math.max(0, box[1]),
      Math.max(MIN_BOX, Math.min(box[2], page.width_px)),
      Math.max(MIN_BOX, Math.min(box[3], page.height_px)),
    ];
    setDraft(box);
  };

  const onPointerUp = (event: ReactPointerEvent) => {
    if (drag) canvasRef.current?.releasePointerCapture(event.pointerId);
    setDrag(null);
  };

  if (loaded.loading && !page) return <Loading label="Loading page" />;
  if (loaded.error && !page) {
    return (
      <Notice tone="danger" title="Page unavailable">
        {loaded.error}
      </Notice>
    );
  }
  if (!page) return null;

  const pct = (value: number, total: number) => `${(value / Math.max(1, total)) * 100}%`;
  const boxStyle = ([x, y, w, h]: Box) => ({
    left: pct(x, page.width_px),
    top: pct(y, page.height_px),
    width: pct(w, page.width_px),
    height: pct(h, page.height_px),
  });
  const active = activeLine !== null ? page.lines[activeLine] : undefined;
  const editingBox: Box | null = draft ?? null;
  const cropUrl = (index: number) =>
    page.line_crop_url_template?.replace("{index}", String(index));

  return (
    <div className="page">
      <Link className="back-link" to={`/profiles/${profileId}`}>
        ← {loaded.data?.profile.name ?? "Profile"}
      </Link>

      <PageHeader
        eyebrow="Review page"
        title={`Page ${page.page_index + 1}`}
        description={
          <span className="muted">
            {page.line_count} lines · {counts.reviewed} reviewed · {counts.dropped} dropped. Blue
            text is the model&apos;s reading — fix it or press ✓ when it is right.
          </span>
        }
        actions={
          <>
            <label className="checkbox">
              <input
                type="checkbox"
                checked={page.include}
                disabled={page.status !== "processed" || busy}
                onChange={(event) =>
                  void run(async () => {
                    setPage(await api.updatePage(profileId, page.id, { include: event.target.checked }));
                  })
                }
              />
              <span>Use this page</span>
            </label>
            <button
              type="button"
              className="button button--primary"
              onClick={() => void save()}
              disabled={busy || !dirty}
            >
              {busy ? "Saving…" : dirty ? "Save changes" : "Saved"}
            </button>
          </>
        }
      />

      {error && (
        <Notice tone="danger" title="Could not save" onClose={() => setError(null)}>
          {error}
        </Notice>
      )}
      {notice && (
        <Notice tone="success" onClose={() => setNotice(null)}>
          {notice}
        </Notice>
      )}

      <div className="review">
        <div className="review__preview">
          <div className="layout-tools" role="toolbar" aria-label="Line boxes">
            <button
              type="button"
              className={`button button--small ${mode === "draw" ? "button--primary" : "button--ghost"}`}
              onClick={() => {
                setMode(mode === "draw" ? "select" : "draw");
                setDraft(null);
              }}
              disabled={busy}
            >
              {mode === "draw" ? "Cancel drawing" : "+ Draw a line box"}
            </button>
            {mode === "draw" && draft && !drag && (
              <button
                type="button"
                className="button button--primary button--small"
                disabled={busy}
                onClick={() =>
                  void applyEdit(
                    { op: "add_line", bbox: draft.map(Math.round) as Box },
                    "New line box added. Retrain to use it.",
                  )
                }
              >
                Add this line
              </button>
            )}
            {mode === "select" && active && (
              <>
                {draft ? (
                  <>
                    <button
                      type="button"
                      className="button button--primary button--small"
                      disabled={busy}
                      onClick={() =>
                        void applyEdit(
                          { op: "set_line_box", index: active.index, bbox: draft.map(Math.round) as Box },
                          `Line ${active.index + 1} re-detected inside your box.`,
                        )
                      }
                    >
                      Apply box
                    </button>
                    <button type="button" className="button button--ghost button--small" onClick={() => setDraft(null)}>
                      Undo
                    </button>
                  </>
                ) : (
                  <span className="muted small">Drag the selected box or its corners to fix it.</span>
                )}
                {active.user_box && !draft && (
                  <button
                    type="button"
                    className="button button--ghost button--small"
                    disabled={busy}
                    onClick={() =>
                      void applyEdit({ op: "reset_line", index: active.index }, "Back to automatic detection.")
                    }
                  >
                    Use automatic box
                  </button>
                )}
                <button
                  type="button"
                  className="button button--ghost button--small"
                  disabled={busy}
                  onClick={() =>
                    void applyEdit(
                      { op: "exclude_line", index: active.index, value: !active.excluded },
                      active.excluded ? "Line restored." : "Line dropped — it will not be used.",
                    )
                  }
                >
                  {active.excluded ? "Restore line" : "Drop line"}
                </button>
              </>
            )}
          </div>

          <div className="page-viewer">
            <div
              ref={canvasRef}
              className={`page-viewer__canvas ${mode === "draw" ? "is-drawing" : ""}`}
              onPointerDown={(event) => {
                if (mode === "draw") startDrag(event, "draw", [0, 0, 0, 0]);
              }}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
            >
              {page.image_url ? (
                <img src={page.image_url} alt={`Scanned page ${page.page_index + 1}`} draggable={false} />
              ) : (
                <p className="muted">The page image is not available.</p>
              )}
              {page.image_url &&
                page.lines.map((line) => {
                  const selected = activeLine === line.index;
                  if (selected && editingBox && mode === "select") return null;
                  return (
                    <button
                      key={line.index}
                      type="button"
                      className={[
                        "page-viewer__box",
                        selected ? "is-active" : "",
                        line.excluded ? "is-excluded" : "",
                        line.source === "manual" ? "is-labelled" : "",
                        line.user_box ? "is-user" : "",
                      ].join(" ")}
                      style={boxStyle(line.bbox)}
                      title={`Line ${line.index + 1}${line.excluded ? " (dropped)" : ""}`}
                      onPointerDown={(event) => {
                        if (mode !== "select") return;
                        if (selected) startDrag(event, "move", line.bbox);
                      }}
                      onClick={() => {
                        if (mode !== "select") return;
                        setActiveLine(line.index);
                        setDraft(null);
                        rowRefs.current[line.index]?.scrollIntoView({ behavior: "smooth", block: "center" });
                      }}
                    >
                      <span>{line.index + 1}</span>
                    </button>
                  );
                })}
              {mode === "select" && active && (
                <div className="page-viewer__edit" style={boxStyle(editingBox ?? active.bbox)}>
                  <div
                    className="page-viewer__edit-body"
                    onPointerDown={(event) => startDrag(event, "move", editingBox ?? active.bbox)}
                  />
                  {(["nw", "ne", "sw", "se"] as const).map((corner) => (
                    <span
                      key={corner}
                      className={`page-viewer__handle page-viewer__handle--${corner}`}
                      onPointerDown={(event) => startDrag(event, corner, editingBox ?? active.bbox)}
                    />
                  ))}
                </div>
              )}
              {mode === "draw" && draft && (
                <div className="page-viewer__edit page-viewer__edit--new" style={boxStyle(draft)} />
              )}
            </div>
          </div>
          <p className="muted small">
            Click a box to select it. Drag it or its corners to cover exactly one line, then Apply.
            Use “Draw a line box” for a line that was missed. Dropped lines are never used.
          </p>
        </div>

        <div className="review__lines">
          {page.lines.length === 0 && (
            <Notice tone="info" title="No lines detected">
              Draw a line box on the scan, or exclude this page.
            </Notice>
          )}
          {page.lines.map((line) => {
            const badge = sourceBadge(line);
            const key = String(line.index);
            const value = texts[key] ?? "";
            return (
              <div
                key={line.index}
                ref={(element) => {
                  rowRefs.current[line.index] = element;
                }}
                className={`line-row ${activeLine === line.index ? "line-row--active" : ""} ${
                  line.excluded ? "line-row--excluded" : ""
                }`}
                onFocus={() => setActiveLine(line.index)}
                onClick={() => setActiveLine(line.index)}
              >
                <div className="line-row__head">
                  <span className="line-row__index">{line.index + 1}</span>
                  <StatusBadge status={line.source} tone={badge.tone} label={badge.label} />
                  {line.user_box && <span className="muted small">your box</span>}
                  <span className="line-row__spacer" />
                  {!line.excluded && line.source !== "manual" && value.trim() && (
                    <button
                      type="button"
                      className="button button--ghost button--small"
                      disabled={busy}
                      title="The text below is exactly what is written"
                      onClick={(event) => {
                        event.stopPropagation();
                        void saveTexts({ [key]: value }, `Line ${line.index + 1} marked correct.`);
                      }}
                    >
                      ✓ Correct
                    </button>
                  )}
                  <button
                    type="button"
                    className="button button--ghost button--small"
                    disabled={busy}
                    onClick={(event) => {
                      event.stopPropagation();
                      void applyEdit(
                        { op: "exclude_line", index: line.index, value: !line.excluded },
                        line.excluded ? "Line restored." : "Line dropped.",
                      );
                    }}
                  >
                    {line.excluded ? "Restore" : "Drop"}
                  </button>
                </div>
                {cropUrl(line.index) && (
                  <img
                    className="line-row__crop"
                    src={cropUrl(line.index)}
                    alt={`Line ${line.index + 1} handwriting`}
                    loading="lazy"
                  />
                )}
                {!line.excluded && (
                  <>
                    <div className="word-chips" aria-label="Words found on this line">
                      {line.words.map((word, wi) => (
                        <button
                          key={`${word.wid ?? wi}`}
                          type="button"
                          className={`word-chip ${word.excluded ? "word-chip--excluded" : ""}`}
                          title={word.excluded ? "Dropped — click to use again" : "Click to drop this word box"}
                          disabled={busy}
                          onClick={(event) => {
                            event.stopPropagation();
                            void applyEdit(
                              { op: "exclude_word", line: line.index, word: wi, value: !word.excluded },
                              word.excluded ? "Word restored." : "Word dropped.",
                            );
                          }}
                        >
                          {word.text && word.source === "manual" ? word.text : word.model_text || "·"}
                        </button>
                      ))}
                    </div>
                    <textarea
                      className={`line-row__input ${line.source === "model" && value === initial[key] ? "is-draft" : ""}`}
                      rows={2}
                      value={value}
                      placeholder="Type exactly what is written on this line"
                      onChange={(event) =>
                        setTexts((current) => ({ ...current, [key]: event.target.value }))
                      }
                      onKeyDown={(event) => {
                        if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
                          event.preventDefault();
                          void save();
                        }
                      }}
                    />
                  </>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <div className="sticky-actions">
        <span className="muted">
          {dirty ? "Unsaved changes" : "All changes saved"} · Ctrl+Enter saves · retrain to use
          your corrections
        </span>
        <div className="sticky-actions__buttons">
          <Link className="button button--ghost" to={`/profiles/${profileId}`}>
            Back to profile
          </Link>
          <button
            type="button"
            className="button button--primary"
            onClick={() => void save()}
            disabled={busy || !dirty}
          >
            {busy ? "Saving…" : "Save changes"}
          </button>
        </div>
      </div>
    </div>
  );
}
