import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";

import {
  ConfirmDialog,
  Loading,
  Notice,
  PageHeader,
  StatCard,
  StatusBadge,
} from "../components/ui";
import { useAsync } from "../hooks/useJob";
import { api, ApiError } from "../services/api";
import { formatDate } from "../services/format";

export function DocumentPage() {
  const { documentId = "" } = useParams();
  const navigate = useNavigate();
  const [zoom, setZoom] = useState<number | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loaded = useAsync(() => api.getDocument(documentId), [documentId]);
  const document = loaded.data;

  if (loaded.loading && !document) return <Loading label="Loading document" />;
  if (loaded.error && !document) {
    return (
      <Notice tone="danger" title="Document unavailable">
        {loaded.error}
      </Notice>
    );
  }
  if (!document) return null;

  const svgValid = document.stats?.svg_validation?.every((entry) => entry.valid);
  const pdfValid = document.stats?.pdf_validation?.valid;

  return (
    <div className="page">
      <Link className="back-link" to="/documents">
        ← All documents
      </Link>

      <PageHeader
        eyebrow="Generated document"
        title={document.name}
        description={
          <>
            <StatusBadge status={document.status} />{" "}
            <span className="muted">
              {document.profile_name ?? "Deleted profile"} · {document.page_count} page
              {document.page_count === 1 ? "" : "s"} · {formatDate(document.created_at)} · seed{" "}
              {document.seed}
            </span>
          </>
        }
        actions={
          <>
            <a
              className={`button button--primary ${document.pdf_url ? "" : "is-disabled"}`}
              href={document.pdf_url ?? "#"}
              aria-disabled={!document.pdf_url}
            >
              Download PDF
            </a>
            <a
              className={`button button--ghost ${document.svg_url ? "" : "is-disabled"}`}
              href={document.svg_url ?? "#"}
              aria-disabled={!document.svg_url}
            >
              {document.page_count > 1 ? "SVG bundle" : "Download SVG"}
            </a>
            <button
              type="button"
              className="button button--danger-ghost"
              onClick={() => setConfirmDelete(true)}
            >
              Delete
            </button>
          </>
        }
      />

      {error && (
        <Notice tone="danger" onClose={() => setError(null)}>
          {error}
        </Notice>
      )}

      {document.status === "failed" && (
        <Notice tone="danger" title="Generation failed">
          {document.error ?? "This document could not be generated. Try again with less text."}
        </Notice>
      )}

      {document.status !== "ready" ? (
        <Notice tone="info" title="Still working">
          This document has not finished generating yet. Refresh in a moment.
        </Notice>
      ) : (
        <>
          <section className="panel" aria-labelledby="pages-heading">
            <div className="panel__head">
              <div>
                <h2 id="pages-heading">Pages</h2>
                <p className="muted">
                  PNG previews are for viewing only. The downloads are vector SVG and PDF built
                  from the same page model.
                </p>
              </div>
            </div>
            <div className="previews previews--large">
              {document.preview_urls.map((url, index) => (
                <button
                  key={url}
                  type="button"
                  className="preview"
                  onClick={() => setZoom(index)}
                  aria-label={`Zoom page ${index + 1}`}
                >
                  <img src={url} alt={`Page ${index + 1} of ${document.name}`} />
                  <span>Page {index + 1}</span>
                </button>
              ))}
            </div>
          </section>

          <div className="columns">
            <div className="columns__main">
              <section className="panel" aria-labelledby="stats-heading">
                <h2 id="stats-heading">Composition</h2>
                <div className="result__stats">
                  <StatCard label="Glyphs" value={document.stats?.glyphs ?? 0} />
                  <StatCard label="Observed words" value={document.stats?.observed_words ?? 0} />
                  <StatCard label="Composed words" value={document.stats?.composed_words ?? 0} />
                  <StatCard
                    label="Fallback glyphs"
                    value={document.stats?.fallback_glyphs ?? 0}
                    hint="not present in your samples"
                  />
                </div>
                <div className="validation">
                  <StatusBadge
                    status={svgValid ? "ready" : "failed"}
                    label={svgValid ? "SVG validated" : "SVG needs attention"}
                  />
                  <StatusBadge
                    status={pdfValid ? "ready" : "failed"}
                    label={pdfValid ? "PDF validated" : "PDF needs attention"}
                  />
                </div>
              </section>

              <section className="panel" aria-labelledby="text-heading">
                <h2 id="text-heading">Source text</h2>
                <pre className="source-text">{document.text ?? document.text_preview}</pre>
              </section>
            </div>

            <aside className="columns__side">
              <section className="panel" aria-labelledby="warnings-heading">
                <h2 id="warnings-heading">Warnings</h2>
                {document.warnings.length === 0 ? (
                  <p className="muted">Everything in this text had an observed sample.</p>
                ) : (
                  <ul className="warning-list">
                    {document.warnings.map((warning) => (
                      <li key={warning.code}>
                        <StatusBadge status={warning.severity} label={warning.code} />
                        <span>{warning.message}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </section>

              <section className="panel panel--quiet">
                <h2>Settings used</h2>
                <dl className="facts">
                  <div>
                    <dt>Page</dt>
                    <dd>{String(document.settings.page_size ?? "A4")}</dd>
                  </div>
                  <div>
                    <dt>Paper</dt>
                    <dd>{String(document.settings.paper_style ?? "plain")}</dd>
                  </div>
                  <div>
                    <dt>Size</dt>
                    <dd>{String(document.settings.handwriting_scale ?? "—")}</dd>
                  </div>
                  <div>
                    <dt>Ink</dt>
                    <dd className="ink">
                      <span
                        className="ink__swatch"
                        style={{ background: String(document.settings.ink_color ?? "#1f3a6e") }}
                      />
                      {String(document.settings.ink_color ?? "—")}
                    </dd>
                  </div>
                </dl>
              </section>
            </aside>
          </div>
        </>
      )}

      {zoom !== null && (
        <div className="overlay overlay--dark" role="presentation" onClick={() => setZoom(null)}>
          <div className="lightbox" onClick={(event) => event.stopPropagation()}>
            <img src={document.preview_urls[zoom]} alt={`Page ${zoom + 1}`} />
            <div className="lightbox__bar">
              <button
                type="button"
                className="button button--ghost"
                disabled={zoom === 0}
                onClick={() => setZoom((value) => Math.max(0, (value ?? 0) - 1))}
              >
                Previous
              </button>
              <span>
                Page {zoom + 1} of {document.page_count}
              </span>
              <button
                type="button"
                className="button button--ghost"
                disabled={zoom >= document.page_count - 1}
                onClick={() =>
                  setZoom((value) => Math.min(document.page_count - 1, (value ?? 0) + 1))
                }
              >
                Next
              </button>
              <button type="button" className="button button--primary" onClick={() => setZoom(null)}>
                Close
              </button>
            </div>
          </div>
        </div>
      )}

      <ConfirmDialog
        open={confirmDelete}
        title="Delete this document?"
        description="The SVG, PDF and previews are removed from local storage."
        confirmLabel="Delete"
        danger
        busy={busy}
        onCancel={() => setConfirmDelete(false)}
        onConfirm={() => {
          setBusy(true);
          api
            .deleteDocument(document.id)
            .then(() => navigate("/documents"))
            .catch((caught: unknown) => {
              setError(caught instanceof ApiError ? caught.message : "Could not delete the document.");
            })
            .finally(() => setBusy(false));
        }}
      />
    </div>
  );
}
