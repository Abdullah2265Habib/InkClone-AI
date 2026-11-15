import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";

import { FileDropzone } from "../components/FileDropzone";
import { JobProgress } from "../components/JobProgress";
import {
  ConfirmDialog,
  Loading,
  Notice,
  PageHeader,
  ProgressBar,
  StatCard,
  StatusBadge,
} from "../components/ui";
import { useAsync } from "../hooks/useJob";
import { api, ApiError } from "../services/api";
import { formatBytes, formatDate, formatPercent, titleCase } from "../services/format";
import type { Job } from "../types/api";

function metric(value: number | string | undefined, digits: number): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
}

export function ProfilePage() {
  const { profileId = "" } = useParams();
  const navigate = useNavigate();
  const [jobId, setJobId] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [renaming, setRenaming] = useState(false);
  const [renameValue, setRenameValue] = useState("");
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [documentToDelete, setDocumentToDelete] = useState<string | null>(null);

  const detail = useAsync(() => api.getProfile(profileId), [profileId]);
  const profile = detail.data;

  useEffect(() => {
    if (profile?.active_job?.id) {
      setJobId(profile.active_job.id);
    }
  }, [profile?.active_job?.id]);

  const totals = useMemo(() => {
    const pages = (profile?.documents ?? []).flatMap((document) => document.pages);
    return {
      pages: pages.length,
      processed: pages.filter((page) => page.status === "processed").length,
      included: pages.filter((page) => page.status === "processed" && page.include).length,
      labelled: pages.reduce((total, page) => total + page.labelled_line_count, 0),
      lines: pages.reduce((total, page) => total + page.line_count, 0),
    };
  }, [profile?.documents]);

  const run = async (label: string, action: () => Promise<void>) => {
    setBusy(label);
    setError(null);
    setNotice(null);
    try {
      await action();
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "That action could not be completed.");
    } finally {
      setBusy(null);
    }
  };

  const onJobFinished = (job: Job) => {
    detail.reload();
    if (job.status === "succeeded") {
      setJobId(null);
      setNotice(
        job.kind === "preprocess"
          ? "Pages analysed. Check the draft transcriptions, then build the profile."
          : "Profile rebuilt from your reviewed samples.",
      );
    }
  };

  if (detail.loading && !profile) return <Loading />;
  if (detail.error && !profile) {
    return (
      <Notice tone="danger" title="Profile unavailable">
        {detail.error}
      </Notice>
    );
  }
  if (!profile) return null;

  const ready = profile.status === "ready";
  const canProcess = totals.pages > 0 && !jobId;
  const canBuild = totals.labelled > 0 && !jobId;

  const stepState = (step: number): string => {
    if (ready) return "done";
    if (profile.status === "review") return step <= 2 ? "done" : step === 3 ? "active" : "todo";
    if (totals.processed > 0) return step <= 2 ? "done" : step === 3 ? "active" : "todo";
    if (totals.pages > 0) return step === 1 ? "done" : step === 2 ? "active" : "todo";
    return step === 1 ? "active" : "todo";
  };

  return (
    <div className="page">
      <Link className="back-link" to="/">
        ← All profiles
      </Link>

      <PageHeader
        eyebrow="Handwriting profile"
        title={profile.name}
        description={
          <>
            <StatusBadge status={profile.status} /> <StatusBadge status={profile.model_status} />{" "}
            <span className="muted">
              {totals.processed} analysed page{totals.processed === 1 ? "" : "s"} ·{" "}
              {profile.sample_count} learned samples · updated {formatDate(profile.updated_at)}
            </span>
          </>
        }
        actions={
          <>
            <button
              type="button"
              className="button button--ghost"
              onClick={() => {
                setRenameValue(profile.name);
                setRenaming(true);
              }}
            >
              Rename
            </button>
            {ready && (
              <Link className="button button--primary" to={`/generate?profile=${profile.id}`}>
                Write in this style
              </Link>
            )}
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

      {profile.error && (
        <Notice tone="warning" title="Profile needs attention">
          {profile.error}
        </Notice>
      )}
      {error && (
        <Notice tone="danger" title="Action failed" onClose={() => setError(null)}>
          {error}
        </Notice>
      )}
      {notice && (
        <Notice tone="success" onClose={() => setNotice(null)}>
          {notice}
        </Notice>
      )}

      <JobProgress jobId={jobId} title="Working on this profile" onFinished={onJobFinished} />

      <ol className="steps" aria-label="Profile workflow">
        {["Upload scans", "Review lines", "Build profile", "Write"].map((label, index) => (
          <li key={label} className={`steps__item steps__item--${stepState(index + 1)}`}>
            <span className="steps__number">{index + 1}</span>
            <span>{label}</span>
          </li>
        ))}
      </ol>

      <div className="columns">
        <div className="columns__main">
          <section className="panel" aria-labelledby="sources-heading">
            <div className="panel__head">
              <div>
                <h2 id="sources-heading">Reference scans</h2>
                <p className="muted">
                  Add clear, evenly lit pages. More pages produce more letter variants.
                </p>
              </div>
              <button
                type="button"
                className="button button--primary"
                onClick={() =>
                  run("process", async () => {
                    const response = await api.processProfile(profile.id);
                    setJobId(response.job.id);
                    detail.reload();
                  })
                }
                disabled={!canProcess || busy !== null}
              >
                {totals.pages === 0 ? "Upload first" : jobId ? "Processing…" : "Analyse pages"}
              </button>
            </div>

            {profile.documents.length === 0 ? (
              <FileDropzone
                onUpload={async (files) => {
                  await api.uploadDocuments(profile.id, files);
                  detail.reload();
                  setNotice(`${files.length} PDF${files.length === 1 ? "" : "s"} uploaded.`);
                }}
                hint={`Up to ${profile.limits.max_upload_mb} MB per file · ${profile.limits.max_pages_per_document} pages per PDF`}
              />
            ) : (
              <>
                <div className="document-list">
                  {profile.documents.map((document) => (
                    <div key={document.id} className="document-row">
                      <div className="document-row__info">
                        <strong>{document.original_filename}</strong>
                        <span className="muted">
                          {document.page_count} page{document.page_count === 1 ? "" : "s"} ·{" "}
                          {formatBytes(document.size_bytes)} ·{" "}
                          <StatusBadge status={document.status} />
                        </span>
                      </div>
                      <div className="document-row__actions">
                        <button
                          type="button"
                          className="button button--danger-ghost button--small"
                          onClick={() => setDocumentToDelete(document.id)}
                        >
                          Remove
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
                <details className="add-more">
                  <summary>Add more scanned PDFs</summary>
                  <FileDropzone
                    onUpload={async (files) => {
                      await api.uploadDocuments(profile.id, files);
                      detail.reload();
                      setNotice(`${files.length} more PDF${files.length === 1 ? "" : "s"} uploaded.`);
                    }}
                    hint={`Up to ${profile.limits.max_upload_mb} MB per file`}
                  />
                </details>
              </>
            )}
          </section>

          {profile.documents.length > 0 && (
            <section className="panel" aria-labelledby="pages-heading">
              <div className="panel__head">
                <div>
                  <h2 id="pages-heading">Pages</h2>
                  <p className="muted">
                    Include only pages whose handwriting you want in the profile. Review each
                    page&apos;s draft text before building.
                  </p>
                </div>
                <span className="muted">
                  {totals.labelled} of {totals.lines} lines labelled
                </span>
              </div>

              <div className="pages">
                {profile.documents.flatMap((document) =>
                  document.pages.map((page) => (
                    <article key={page.id} className="page-card">
                      <div className="page-card__preview">
                        {page.preview_url ? (
                          <img
                            src={page.preview_url}
                            alt={`Page ${page.page_index + 1} of ${document.original_filename}`}
                            loading="lazy"
                          />
                        ) : (
                          <span className="page-card__broken">No preview</span>
                        )}
                      </div>
                      <div className="page-card__body">
                        <div className="page-card__head">
                          <strong>Page {page.page_index + 1}</strong>
                          <StatusBadge status={page.status ?? "draft"} />
                        </div>
                        <p className="muted">
                          {page.line_count} line{page.line_count === 1 ? "" : "s"} ·{" "}
                          {page.labelled_line_count} labelled
                        </p>
                        {page.error && <p className="form-error">{page.error}</p>}
                        <div className="page-card__actions">
                          <label className="checkbox">
                            <input
                              type="checkbox"
                              checked={page.include}
                              disabled={page.status !== "processed"}
                              onChange={(event) => {
                                void run("include", async () => {
                                  await api.updatePage(profile.id, page.id, {
                                    include: event.target.checked,
                                  });
                                  detail.reload();
                                });
                              }}
                            />
                            <span>Use this page</span>
                          </label>
                          <Link
                            className="button button--ghost button--small"
                            to={`/profiles/${profile.id}/review/${page.id}`}
                          >
                            Review lines
                          </Link>
                        </div>
                      </div>
                    </article>
                  )),
                )}
              </div>
            </section>
          )}

          <section className="panel" aria-labelledby="build-heading">
            <div className="panel__head">
              <div>
                <h2 id="build-heading">Learn from the reviewed pages</h2>
                <p className="muted">
                  Building extracts observed character and word shapes into a local bank. It does
                  not train a neural network.
                </p>
              </div>
              <button
                type="button"
                className="button button--primary"
                disabled={!canBuild || busy !== null}
                onClick={() =>
                  run("build", async () => {
                    const response = await api.buildProfile(profile.id);
                    setJobId(response.job.id);
                    detail.reload();
                  })
                }
              >
                {profile.status === "ready" ? "Rebuild profile" : "Build profile"}
              </button>
            </div>
            <p className="muted">
              {totals.labelled === 0
                ? "No lines are labelled yet. Open a page and type its text first."
                : `${totals.labelled} labelled line${totals.labelled === 1 ? "" : "s"} will be used from ${totals.included} included page${totals.included === 1 ? "" : "s"}.`}
            </p>
          </section>
        </div>

        <aside className="columns__side">
          <section className="panel" aria-labelledby="quality-heading">
            <h2 id="quality-heading">Profile quality</h2>
            <ProgressBar
              value={profile.coverage_percent / 100}
              label="Character coverage"
              stage={formatPercent(profile.coverage_percent)}
            />
            <div className="mini-stats">
              <StatCard label="Characters" value={profile.char_sample_count} />
              <StatCard label="Whole words" value={profile.word_sample_count} />
            </div>
            {profile.coverage?.missing && profile.coverage.missing.length > 0 && (
              <div className="coverage">
                <span className="muted">Not observed yet</span>
                <div className="chips">
                  {profile.coverage.missing.slice(0, 40).map((character) => (
                    <span key={character} className="chip chip--missing">
                      {character === " " ? "space" : character}
                    </span>
                  ))}
                </div>
              </div>
            )}
            {profile.warnings.length > 0 && (
              <ul className="warning-list">
                {profile.warnings.map((warning) => (
                  <li key={warning.code}>
                    <StatusBadge status={warning.severity} label={titleCase(warning.code)} />
                    <span>{warning.message}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section className="panel" aria-labelledby="style-heading">
            <h2 id="style-heading">Observed style</h2>
            {profile.style ? (
              <dl className="facts">
                <div>
                  <dt>Slant</dt>
                  <dd>{metric(profile.style.slant_deg, 1)}°</dd>
                </div>
                <div>
                  <dt>Stroke width</dt>
                  <dd>{metric(profile.style.stroke_width_xh, 2)} x-height</dd>
                </div>
                <div>
                  <dt>Line spacing</dt>
                  <dd>{metric(profile.style.line_spacing_xh, 2)} x-height</dd>
                </div>
                <div>
                  <dt>Analysed words</dt>
                  <dd>{profile.style.analyzed_words ?? "—"}</dd>
                </div>
                <div>
                  <dt>Ink</dt>
                  <dd className="ink">
                    <span
                      className="ink__swatch"
                      style={{ background: profile.style.ink_color ?? "#1f3a6e" }}
                    />
                    {profile.style.ink_color ?? "—"}
                  </dd>
                </div>
              </dl>
            ) : (
              <p className="muted">Style metrics appear after the first build.</p>
            )}
          </section>

          <section className="panel panel--quiet">
            <h2>Honest by design</h2>
            <p className="muted">
              Generation reuses your observed strokes first, composes unseen words from observed
              characters second, and falls back to a simple vector face for anything it has never
              seen. Fallback use is counted in every document.
            </p>
          </section>
        </aside>
      </div>

      <ConfirmDialog
        open={renaming}
        title="Rename profile"
        confirmLabel="Save name"
        busy={busy === "rename"}
        onCancel={() => setRenaming(false)}
        onConfirm={() => {
          void run("rename", async () => {
            await api.renameProfile(profile.id, renameValue.trim());
            setRenaming(false);
            detail.reload();
          });
        }}
      >
        <label className="field">
          <span>Profile name</span>
          <input
            value={renameValue}
            maxLength={120}
            onChange={(event) => setRenameValue(event.target.value)}
            autoFocus
          />
        </label>
      </ConfirmDialog>

      <ConfirmDialog
        open={confirmDelete}
        title="Delete this profile?"
        description="The profile, its uploaded scans, learned samples and pages are removed from local storage. Generated documents keep their files but will show a deleted profile."
        confirmLabel="Delete profile"
        danger
        busy={busy === "delete-profile"}
        onCancel={() => setConfirmDelete(false)}
        onConfirm={() => {
          void run("delete-profile", async () => {
            await api.deleteProfile(profile.id);
            navigate("/");
          });
        }}
      />

      <ConfirmDialog
        open={documentToDelete !== null}
        title="Remove this scanned PDF?"
        description="Its pages, transcriptions and stored images are deleted from this profile."
        confirmLabel="Remove PDF"
        danger
        busy={busy === "delete-document"}
        onCancel={() => setDocumentToDelete(null)}
        onConfirm={() => {
          if (!documentToDelete) return;
          void run("delete-document", async () => {
            await api.deleteReferenceDocument(profile.id, documentToDelete);
            setDocumentToDelete(null);
            detail.reload();
          });
        }}
      />
    </div>
  );
}
