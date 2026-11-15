import { useMemo, useState } from "react";
import { Link } from "react-router-dom";

import { DocumentCard } from "../components/DocumentCard";
import { ConfirmDialog, EmptyState, Loading, Notice, PageHeader } from "../components/ui";
import { useAsync } from "../hooks/useJob";
import { api, ApiError } from "../services/api";
import type { GeneratedDocument } from "../types/api";

export function DocumentsPage() {
  const [query, setQuery] = useState("");
  const [toDelete, setToDelete] = useState<GeneratedDocument | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loaded = useAsync(() => api.listDocuments(), []);
  const documents = loaded.data?.documents ?? [];

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return documents;
    return documents.filter(
      (document) =>
        document.name.toLowerCase().includes(needle) ||
        (document.profile_name ?? "").toLowerCase().includes(needle) ||
        document.text_preview.toLowerCase().includes(needle),
    );
  }, [documents, query]);

  if (loaded.loading && !loaded.data) return <Loading label="Loading documents" />;

  return (
    <div className="page">
      <PageHeader
        eyebrow="History"
        title="Generated documents"
        description="Every export is kept locally with its SVG, PDF and preview pages. Delete anything you no longer need."
        actions={
          <Link className="button button--primary" to="/generate">
            New document
          </Link>
        }
      />

      {error && (
        <Notice tone="danger" title="Delete failed" onClose={() => setError(null)}>
          {error}
        </Notice>
      )}
      {loaded.error && (
        <Notice tone="danger" title="Documents unavailable">
          {loaded.error}
        </Notice>
      )}

      {documents.length > 0 && (
        <div className="toolbar">
          <label className="field field--grow">
            <span className="sr-only">Search documents</span>
            <input
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search by name, profile or text…"
            />
          </label>
          <span className="muted">
            {filtered.length} of {documents.length} document{documents.length === 1 ? "" : "s"}
          </span>
        </div>
      )}

      {documents.length === 0 ? (
        <EmptyState
          title="No documents yet"
          description="Generated documents appear here with their pages, validation results and download links."
          action={
            <Link className="button button--primary" to="/generate">
              Generate your first document
            </Link>
          }
        />
      ) : filtered.length === 0 ? (
        <EmptyState
          title="No matches"
          description={`Nothing matches “${query}”. Try a different name or clear the search.`}
          action={
            <button type="button" className="button button--ghost" onClick={() => setQuery("")}>
              Clear search
            </button>
          }
        />
      ) : (
        <div className="grid grid--cards">
          {filtered.map((document) => (
            <DocumentCard key={document.id} document={document} onDelete={setToDelete} />
          ))}
        </div>
      )}

      <ConfirmDialog
        open={toDelete !== null}
        title="Delete this document?"
        description="The SVG, PDF and preview files are removed from local storage. This cannot be undone."
        confirmLabel="Delete document"
        danger
        busy={busy}
        onCancel={() => setToDelete(null)}
        onConfirm={() => {
          if (!toDelete) return;
          setBusy(true);
          setError(null);
          api
            .deleteDocument(toDelete.id)
            .then(() => {
              setToDelete(null);
              loaded.reload();
            })
            .catch((caught: unknown) => {
              setError(caught instanceof ApiError ? caught.message : "Could not delete the document.");
            })
            .finally(() => setBusy(false));
        }}
      />
    </div>
  );
}
