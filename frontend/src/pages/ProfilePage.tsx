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
        job.kind === "train"
          ? "New model trained from scratch; the previous version was deleted. Open Model check to see how well it reads your handwriting."
          : job.kind === "preprocess"
            ? "Pages analysed."
            : "Profile rebuilt.",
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
  const hasModel = Boolean(profile.model?.version);
  const modelMetrics = profile.model?.metrics;
  const alphabet = profile.alphabet;
  const alphabetConfirmed = alphabet?.confirmed ?? 0;
  const canTrain = profile.documents.length > 0 || alphabetConfirmed > 0;

  const startTraining = () =>
    run("train", async () => {
      const response = await api.trainProfile(profile.id);
      setJobId(response.job.id);
      detail.reload();
    });

  const uploadMore = async (files: File[]) => {
    const response = await api.uploadDocuments(profile.id, files);
    if (response.job) setJobId(response.job.id);
    detail.reload();
    setNotice(
      `${files.length} PDF${files.length === 1 ? "" : "s"} saved to dataset/${response.dataset_folder ?? ""}.` +
        (response.job ? " Retraining the model from scratch…" : " Press Retrain to include them."),
    );
  };

  const stepState = (step: number): string => {
    if (ready && !profile.needs_retrain) return step <= 3 ? "done" : "active";
    if (hasModel) return step <= 2 ? "done" : step === 3 ? "active" : "todo";
    if (canTrain) return step === 1 ? "done" : step === 2 ? "active" : "todo";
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
        {["Add samples", "Train model", "Check model", "Write"].map((label, index) => (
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
                <h2 id="sources-heading">Handwritten documents</h2>
                <p className="muted">
                  Stored on this computer in{" "}
                  <code>dataset/{profile.dataset_folder ?? "…"}/</code> (never uploaded to
                  GitHub). Adding documents retrains the model from scratch.
                </p>
              </div>
              <button
                type="button"
                className="button button--ghost"
                title="Register PDFs you copied into the dataset folder yourself"
                onClick={() =>
                  run("sync", async () => {
                    const response = await api.syncDataset(profile.id);
                    if (response.job) setJobId(response.job.id);
                    detail.reload();
                    setNotice(
                      response.added.length
                        ? `Found ${response.added.length} new PDF(s) in the dataset folder.`
                        : `No new PDFs in ${response.dataset_path}.`,
                    );
                  })
                }
                disabled={busy !== null || jobId !== null}
              >
                Sync folder
              </button>
            </div>

            {profile.documents.length === 0 ? (
              <FileDropzone
                onUpload={uploadMore}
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
                <details className="add-more" open={!hasModel}>
                  <summary>Add more documents</summary>
                  <FileDropzone
                    onUpload={uploadMore}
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

          <section className="panel" aria-labelledby="alphabet-heading">
            <div className="panel__head">
              <div>
                <h2 id="alphabet-heading">Alphabet sheet</h2>
                <p className="muted">
                  The most reliable way to teach every character. Write one row per character
                  (a–z, A–Z, 0–9, then special characters) with about 10 samples each, and
                  upload it as one PDF. The model learns these letters first, then reads your
                  words with them; verified glyphs are also reused when drawing new text.
                </p>
              </div>
              <div className="toolbar">
                <Link
                  className="button button--ghost"
                  to={`/profiles/${profile.id}/alphabet`}
                >
                  {alphabet?.has_source ? "Review alphabet" : "Teach alphabet"}
                </Link>
              </div>
            </div>
            {alphabet && alphabet.has_source ? (
              <>
                <ProgressBar
                  value={alphabet.total ? alphabet.confirmed / alphabet.total : 0}
                  label="Characters verified"
                  stage={`${alphabet.confirmed}/${alphabet.total}`}
                />
                <p className="muted">
                  {alphabet.status === "ready"
                    ? "Every character is verified. Retrain to apply any changes."
                    : `${alphabet.missing} character${alphabet.missing === 1 ? "" : "s"} still need attention on the alphabet page.`}
                </p>
              </>
            ) : (
              <p className="muted">
                No alphabet sheet yet. Without one, the model learns letters only from words it
                can read or that you check.
              </p>
            )}
          </section>

          <section className="panel" aria-labelledby="build-heading">
            <div className="panel__head">
              <div>
                <h2 id="build-heading">Personal handwriting model</h2>
                <p className="muted">
                  A recognizer trained from your samples (plus Palace-Script-style practice
                  words). Each training starts from scratch and replaces the previous version.
                </p>
              </div>
              <div className="toolbar">
                {hasModel && (
                  <Link className="button button--ghost" to={`/profiles/${profile.id}/model`}>
                    Model check
                  </Link>
                )}
                <button
                  type="button"
                  className="button button--primary"
                  disabled={!canTrain || busy !== null || jobId !== null}
                  title={
                    canTrain
                      ? undefined
                      : "Add a PDF or verify glyphs on an alphabet sheet first"
                  }
                  onClick={() => void startTraining()}
                >
                  {jobId ? "Training…" : hasModel ? "Retrain from scratch" : "Train model"}
                </button>
              </div>
            </div>
            {hasModel && modelMetrics ? (
              <dl className="facts">
                <div>
                  <dt>Version</dt>
                  <dd>
                    {profile.model?.version} · {formatDate(profile.model?.trained_at ?? null)}
                  </dd>
                </div>
                <div>
                  <dt>Words read confidently</dt>
                  <dd>
                    {modelMetrics.confident_words ?? 0} of {modelMetrics.words_total ?? 0}
                  </dd>
                </div>
                <div>
                  <dt>Accuracy on your checked words</dt>
                  <dd>
                    {modelMetrics.test && modelMetrics.test.count
                      ? `${((modelMetrics.test.word_accuracy ?? 0) * 100).toFixed(1)}% (${modelMetrics.test.count} held-out words)`
                      : "Check some words to measure it"}
                  </dd>
                </div>
                {typeof modelMetrics.alphabet_letters === "number" &&
                  modelMetrics.alphabet_letters > 0 && (
                    <div>
                      <dt>Alphabet supervision</dt>
                      <dd>
                        {modelMetrics.alphabet_letters} verified glyph
                        {modelMetrics.alphabet_letters === 1 ? "" : "s"}
                        {modelMetrics.alphabet_characters
                          ? ` · ${modelMetrics.alphabet_characters} distinct characters`
                          : ""}
                        {modelMetrics.composed_words
                          ? ` · ${modelMetrics.composed_words} practice words built from them`
                          : ""}
                      </dd>
                    </div>
                  )}
              </dl>
            ) : (
              <p className="muted">
                {canTrain
                  ? "Not trained yet. Training takes roughly 10–30 minutes on a laptop CPU."
                  : "Add handwritten PDFs or verify an alphabet sheet first."}
              </p>
            )}
            {profile.needs_retrain && hasModel && (
              <p className="muted">
                Documents, alphabet glyphs or word corrections changed since the last training —
                retrain to use them.
              </p>
            )}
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
              Generation reuses whole words the model read in your pages first, then composes
              words from your own letters (cut where the model located them). Letters never found
              in your pages are drawn from Palace Script adjusted to your slant and pen; every
              fallback is counted in the document.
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
        description="The profile, its trained model, learned samples and pages are removed from local storage. Your PDFs stay in the dataset folder. Generated documents keep their files."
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
        title="Remove this document?"
        description="The PDF is deleted from the dataset folder and its pages are removed from this profile. Retrain afterwards to update the model."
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
