import { Link } from "react-router-dom";

import { formatDate } from "../services/format";
import type { GeneratedDocument } from "../types/api";
import { StatusBadge } from "./ui";

export function DocumentCard({
  document,
  onDelete,
}: {
  document: GeneratedDocument;
  onDelete?: (document: GeneratedDocument) => void;
}) {
  return (
    <article className="document-card">
      <div className="document-card__thumb">
        {document.status === "ready" && document.preview_urls[0] ? (
          <img src={document.preview_urls[0]} alt={`Preview of ${document.name}`} loading="lazy" />
        ) : (
          <span className="document-card__placeholder" aria-hidden="true">
            ✎
          </span>
        )}
      </div>
      <div className="document-card__body">
        <div className="document-card__head">
          <h3>
            <Link to={`/documents/${document.id}`}>{document.name}</Link>
          </h3>
          <StatusBadge status={document.status} />
        </div>
        <p className="muted">
          {document.profile_name ?? "Deleted profile"} · {document.page_count} page
          {document.page_count === 1 ? "" : "s"} · {formatDate(document.created_at)}
        </p>
        <p className="document-card__text">{document.text_preview}</p>
        <div className="document-card__actions">
          <Link className="button button--ghost" to={`/documents/${document.id}`}>
            Open
          </Link>
          {document.pdf_url && (
            <a className="button button--ghost" href={document.pdf_url}>
              PDF
            </a>
          )}
          {onDelete && (
            <button
              type="button"
              className="button button--danger-ghost"
              onClick={() => onDelete(document)}
            >
              Delete
            </button>
          )}
        </div>
      </div>
    </article>
  );
}
