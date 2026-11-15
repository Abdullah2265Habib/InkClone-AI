import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { Loading, Notice, PageHeader, StatusBadge } from "../components/ui";
import { useAsync } from "../hooks/useJob";
import { api, ApiError } from "../services/api";
import type { PageDetail } from "../types/api";

export function ReviewPage() {
  const { profileId = "", pageId = "" } = useParams();
  const [texts, setTexts] = useState<Record<string, string>>({});
  const [initial, setInitial] = useState<Record<string, string>>({});
  const [activeLine, setActiveLine] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const rowRefs = useRef<Record<number, HTMLDivElement | null>>({});

  const loaded = useAsync(async () => {
    const [profile, page] = await Promise.all([
      api.getProfile(profileId),
      api.getPage(profileId, pageId),
    ]);
    return { profile, page };
  }, [profileId, pageId]);

  const page: PageDetail | undefined = loaded.data?.page;

  useEffect(() => {
    if (!page) return;
    const next: Record<string, string> = {};
    for (const line of page.lines) {
      next[String(line.index)] = line.text ?? "";
    }
    setTexts(next);
    setInitial(next);
  }, [page]);

  const dirty = useMemo(() => {
    const keys = new Set([...Object.keys(texts), ...Object.keys(initial)]);
    for (const key of keys) {
      if ((texts[key] ?? "") !== (initial[key] ?? "")) return true;
    }
    return false;
  }, [texts, initial]);

  const labelled = useMemo(
    () => Object.values(texts).filter((value) => value.trim().length > 0).length,
    [texts],
  );

  const save = async () => {
    if (!page) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    const changes: Record<string, string> = {};
    for (const [key, value] of Object.entries(texts)) {
      if (value !== (initial[key] ?? "")) changes[key] = value;
    }
    try {
      const updated = await api.updatePage(profileId, page.id, { line_texts: changes });
      const next: Record<string, string> = {};
      for (const line of updated.lines) next[String(line.index)] = line.text ?? "";
      setTexts(next);
      setInitial(next);
      setNotice(`Saved ${Object.keys(changes).length} change(s).`);
      loaded.reload();
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "The transcription could not be saved.");
    } finally {
      setBusy(false);
    }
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

  const cropUrl = (index: number) =>
    page.line_crop_url_template
      ? page.line_crop_url_template.replace("{index}", String(index))
      : undefined;

  return (
    <div className="page">
      <Link className="back-link" to={`/profiles/${profileId}`}>
        ← {loaded.data?.profile.name ?? "Profile"}
      </Link>

      <PageHeader
        eyebrow="Review transcription"
        title={`Page ${page.page_index + 1}`}
        description={
          <>
            <StatusBadge status={page.status ?? "draft"} />{" "}
            <span className="muted">
              {page.line_count} detected lines · {labelled} labelled · OCR text is a draft, correct
              anything that looks wrong.
            </span>
          </>
        }
        actions={
          <>
            <label className="checkbox">
              <input
                type="checkbox"
                checked={page.include}
                disabled={page.status !== "processed" || busy}
                onChange={async (event) => {
                  setBusy(true);
                  try {
                    await api.updatePage(profileId, page.id, { include: event.target.checked });
                    loaded.reload();
                  } catch (caught) {
                    setError(caught instanceof ApiError ? caught.message : "Could not update page.");
                  } finally {
                    setBusy(false);
                  }
                }}
              />
              <span>Use this page</span>
            </label>
            <button
              type="button"
              className="button button--ghost"
              onClick={() => {
                const cleared: Record<string, string> = {};
                for (const key of Object.keys(texts)) cleared[key] = "";
                setTexts(cleared);
              }}
              disabled={busy}
            >
              Clear all
            </button>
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
          <div className="page-viewer">
            {page.image_url ? (
              <img src={page.image_url} alt={`Scanned page ${page.page_index + 1}`} />
            ) : (
              <p className="muted">The page image is not available.</p>
            )}
            {page.image_url &&
              page.lines.map((line) => {
                const [x, y, width, height] = line.bbox;
                return (
                  <button
                    key={line.index}
                    type="button"
                    className={`page-viewer__box ${activeLine === line.index ? "is-active" : ""} ${
                      (texts[String(line.index)] ?? "").trim() ? "is-labelled" : ""
                    }`}
                    style={{
                      left: `${(x / Math.max(1, page.width_px)) * 100}%`,
                      top: `${(y / Math.max(1, page.height_px)) * 100}%`,
                      width: `${(width / Math.max(1, page.width_px)) * 100}%`,
                      height: `${(height / Math.max(1, page.height_px)) * 100}%`,
                    }}
                    title={`Line ${line.index + 1}`}
                    onClick={() => {
                      setActiveLine(line.index);
                      rowRefs.current[line.index]?.scrollIntoView({
                        behavior: "smooth",
                        block: "center",
                      });
                    }}
                  >
                    <span>{line.index + 1}</span>
                  </button>
                );
              })}
          </div>
          <p className="muted small">
            Click a box on the scan to jump to that line. Green boxes already have text.
          </p>
        </div>

        <div className="review__lines">
          {page.lines.length === 0 && (
            <Notice tone="info" title="No lines detected">
              This page produced no usable text lines. Try a clearer scan or exclude the page.
            </Notice>
          )}
          {page.lines.map((line) => (
            <div
              key={line.index}
              ref={(element) => {
                rowRefs.current[line.index] = element;
              }}
              className={`line-row ${activeLine === line.index ? "line-row--active" : ""}`}
              onFocus={() => setActiveLine(line.index)}
            >
              <div className="line-row__head">
                <span className="line-row__index">{line.index + 1}</span>
                <StatusBadge
                  status={line.source === "ocr" ? "review" : line.source}
                  label={
                    line.source === "ocr"
                      ? `OCR ${Math.round(line.confidence * 100)}%`
                      : line.source === "manual"
                        ? "Reviewed"
                        : "No text"
                  }
                />
                <span className="muted small">
                  {line.words.length} word box{line.words.length === 1 ? "" : "es"}
                </span>
              </div>
              {cropUrl(line.index) && (
                <img
                  className="line-row__crop"
                  src={cropUrl(line.index)}
                  alt={`Line ${line.index + 1} handwriting`}
                  loading="lazy"
                />
              )}
              <textarea
                className="line-row__input"
                rows={2}
                value={texts[String(line.index)] ?? ""}
                placeholder="Type exactly what is written on this line"
                onChange={(event) =>
                  setTexts((current) => ({ ...current, [String(line.index)]: event.target.value }))
                }
                onKeyDown={(event) => {
                  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
                    event.preventDefault();
                    void save();
                  }
                }}
              />
            </div>
          ))}
        </div>
      </div>

      <div className="sticky-actions">
        <span className="muted">
          {dirty ? "Unsaved changes" : "All changes saved"} · Ctrl+Enter saves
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
