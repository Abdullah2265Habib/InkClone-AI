import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";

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
import { formatDate } from "../services/format";
import type { AlphabetSample, Job } from "../types/api";

const EXPECTED = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
const ROWS: Array<{ label: string; chars: string }> = [
  { label: "Row 1 — lowercase", chars: EXPECTED.slice(0, 26) },
  { label: "Row 2 — uppercase", chars: EXPECTED.slice(26, 52) },
  { label: "Row 3 — digits", chars: EXPECTED.slice(52) },
];

export function AlphabetPage() {
  const { profileId = "" } = useParams();
  const [jobId, setJobId] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [confirmDelete, setConfirmDelete] = useState(false);

  const profile = useAsync(() => api.getProfile(profileId), [profileId]);
  const alphabet = useAsync(() => api.getAlphabet(profileId), [profileId]);

  useEffect(() => {
    if (profile.data?.active_job?.id) setJobId(profile.data.active_job.id);
  }, [profile.data?.active_job?.id]);

  const reload = () => {
    alphabet.reload();
    profile.reload();
  };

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

  const upload = async (files: File[]) => {
    const file = files[0];
    if (!file) return;
    const result = await api.uploadAlphabet(profileId, file);
    reload();
    setNotice(
      result.counts.detected === result.counts.total
        ? `Found all ${result.counts.total} characters. Check the glyphs below, then retrain.`
        : `Found ${result.counts.detected} of ${result.counts.total} characters. Review the ones marked for checking, fix any swapped glyph, then retrain.`,
    );
  };

  const onJobFinished = (job: Job) => {
    reload();
    if (job.status === "succeeded") {
      setJobId(null);
      setNotice(
        "Model trained. Your verified letters are now used both to read words and to draw new handwriting.",
      );
    }
  };

  if ((alphabet.loading && !alphabet.data) || (profile.loading && !profile.data)) {
    return <Loading label="Loading the alphabet sheet" />;
  }
  if (alphabet.error && !alphabet.data) {
    return (
      <div className="page">
        <Link className="back-link" to={`/profiles/${profileId}`}>
          ← Back to profile
        </Link>
        <Notice tone="danger" title="Alphabet sheet unavailable">
          {alphabet.error}
        </Notice>
      </div>
    );
  }
  const data = alphabet.data;
  if (!data) return null;

  const confirmedChars = data.counts.confirmed_chars;
  const canTrain = confirmedChars > 0 && jobId === null;
  const allConfirmed = confirmedChars === data.counts.total;

  const saveChar = async (sample: AlphabetSample, value: string) => {
    await run(`sample:${sample.id}`, async () => {
      await api.updateAlphabetSample(profileId, sample.id, { char: value });
      setEditingId(null);
      reload();
      setNotice(`Saved ${value} for this glyph. Retrain when the sheet is correct.`);
    });
  };

  const confirmSample = async (sample: AlphabetSample, value: boolean) => {
    await run(`sample:${sample.id}`, async () => {
      await api.updateAlphabetSample(profileId, sample.id, { confirmed: value });
      reload();
    });
  };

  const deleteSample = async (sample: AlphabetSample) => {
    await run(`sample:${sample.id}`, async () => {
      await api.deleteAlphabetSample(profileId, sample.id);
      reload();
    });
  };

  const train = async () => {
    await run("train", async () => {
      const response = await api.trainProfile(profileId);
      setJobId(response.job.id);
      profile.reload();
    });
  };

  return (
    <div className="page">
      <Link className="back-link" to={`/profiles/${profileId}`}>
        ← Back to profile
      </Link>

      <PageHeader
        eyebrow="Alphabet sheet"
        title="Teach the profile every letter and digit"
        description={
          <>
            <StatusBadge status={data.status === "empty" ? "draft" : data.status} />
            <span className="muted">
              {" "}
              {confirmedChars} of {data.counts.total} characters verified
              {data.source ? ` · ${data.source.filename}` : ""}
            </span>
          </>
        }
        actions={
          <button
            type="button"
            className="button button--primary"
            disabled={!canTrain || busy !== null}
            title={
              confirmedChars === 0
                ? "Confirm at least one glyph first"
                : "Train the recognizer with these verified letters"
            }
            onClick={() => void train()}
          >
            {jobId ? "Training…" : "Retrain with letters"}
          </button>
        }
      />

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

      <JobProgress jobId={jobId} title="Training your model" onFinished={onJobFinished} />

      <section className="panel" aria-labelledby="guide-heading">
        <div className="panel__head">
          <div>
            <h2 id="guide-heading">How to write the sheet</h2>
            <p className="muted">
              Write each character as a <strong>separate word</strong>, in exactly this order, on
              plain paper. Keep clear spaces between characters — the profile labels glyphs by
              their position, so order matters.
            </p>
          </div>
        </div>
        <ol className="alphabet-guide">
          {ROWS.map((row) => (
            <li key={row.label}>
              <span className="alphabet-guide__label">{row.label}</span>
              <span className="alphabet-guide__chars" aria-label={row.chars.split("").join(" ")}>
                {row.chars.split("").map((char) => (
                  <span key={char} className="alphabet-guide__char">
                    {char}
                  </span>
                ))}
              </span>
            </li>
          ))}
        </ol>
        <ul className="alphabet-tips muted">
          <li>Use dark ink on unlined or lightly lined paper; scan or export a PDF.</li>
          <li>Do not join the characters and do not add headings or decorations.</li>
          <li>
            You can use three rows (one per line above) or one row of 62 characters. Three rows is
            more reliable because a missed letter cannot shift the other rows.
          </li>
          <li>
            Glyphs whose count matches a row are confirmed automatically; anything ambiguous is
            marked <em>check</em> and is not used until you confirm it.
          </li>
        </ul>
      </section>

      <section className="panel" aria-labelledby="upload-heading">
        <div className="panel__head">
          <div>
            <h2 id="upload-heading">
              {data.source ? "Replace the sheet" : "Upload the completed sheet"}
            </h2>
            <p className="muted">
              One PDF. Uploading replaces the previous alphabet sheet and its glyphs.
            </p>
          </div>
          {data.source && (
            <button
              type="button"
              className="button button--danger-ghost button--small"
              disabled={busy !== null || jobId !== null}
              onClick={() => setConfirmDelete(true)}
            >
              Remove sheet
            </button>
          )}
        </div>
        <FileDropzone
          onUpload={upload}
          disabled={busy !== null || jobId !== null}
          multiple={false}
          title="Drop the alphabet-sheet PDF here"
          subtitle="or click to browse · a single PDF with a–z, A–Z, 0–9"
          hint={`Up to ${profile.data?.limits.max_upload_mb ?? 25} MB`}
        />
        {data.source && (
          <p className="muted alphabet-source">
            {data.source.page_count} page{data.source.page_count === 1 ? "" : "s"} · uploaded{" "}
            {formatDate(data.source.uploaded_at)} · {data.counts.extras} unassigned glyph
            {data.counts.extras === 1 ? "" : "s"}
          </p>
        )}
      </section>

      {data.status !== "empty" && (
        <>
          <div className="stats-grid">
            <StatCard
              label="Detected"
              value={`${data.counts.detected} / ${data.counts.total}`}
              hint="Characters matched to the known sequence"
            />
            <StatCard
              label="Verified"
              value={confirmedChars}
              hint="Used for training and handwriting generation"
            />
            <StatCard
              label="Missing"
              value={data.counts.missing}
              hint="No glyph was found for these characters"
            />
            <StatCard
              label="Unassigned"
              value={data.counts.extras}
              hint="Extra marks or duplicates you can relabel or delete"
            />
          </div>

          <section className="panel" aria-labelledby="review-heading">
            <div className="panel__head">
              <div>
                <h2 id="review-heading">Check the glyphs</h2>
                <p className="muted">
                  Each image is cut from your sheet. If a character landed in the wrong place, type
                  the character it really is. Only confirmed glyphs are used.
                </p>
              </div>
              <div className="toolbar">
                <button
                  type="button"
                  className="button button--ghost button--small"
                  disabled={busy !== null || allConfirmed}
                  onClick={() =>
                    void run("confirm-all", async () => {
                      await api.confirmAlphabet(profileId);
                      reload();
                      setNotice("All labelled glyphs confirmed. Retrain to use them.");
                    })
                  }
                >
                  Confirm all labelled
                </button>
              </div>
            </div>

            <ProgressBar
              value={data.counts.total ? confirmedChars / data.counts.total : 0}
              label="Characters verified"
              stage={`${confirmedChars}/${data.counts.total}`}
            />

            {data.groups.map((group) => (
              <div key={group.key} className="alphabet-group">
                <h3>{group.label}</h3>
                <div className="letter-grid">
                  {group.letters.map((letter) => (
                    <AlphabetCard
                      key={letter.char}
                      letter={letter.char}
                      sample={letter.sample}
                      duplicates={letter.duplicates}
                      busy={busy === `sample:${letter.sample?.id ?? letter.char}`}
                      editing={editingId === letter.sample?.id}
                      draft={draft}
                      onDraft={setDraft}
                      onEdit={(sample) => {
                        setEditingId(sample.id);
                        setDraft(sample.char);
                      }}
                      onCancelEdit={() => setEditingId(null)}
                      onSave={(sample, value) => void saveChar(sample, value)}
                      onConfirm={(sample, value) => void confirmSample(sample, value)}
                      onDelete={(sample) => void deleteSample(sample)}
                    />
                  ))}
                </div>
              </div>
            ))}

            {data.extras.length > 0 && (
              <div className="alphabet-group">
                <h3>Unassigned glyphs</h3>
                <p className="muted">
                  These detections did not fit the sequence. Relabel one with a missing character,
                  or delete it and rescan the sheet.
                </p>
                <div className="letter-grid">
                  {data.extras.map((sample) => (
                    <AlphabetCard
                      key={sample.id}
                      letter={sample.char || "?"}
                      sample={sample}
                      duplicates={0}
                      extra
                      busy={busy === `sample:${sample.id}`}
                      editing={editingId === sample.id}
                      draft={draft}
                      onDraft={setDraft}
                      onEdit={(item) => {
                        setEditingId(item.id);
                        setDraft(item.char);
                      }}
                      onCancelEdit={() => setEditingId(null)}
                      onSave={(item, value) => void saveChar(item, value)}
                      onConfirm={(item, value) => void confirmSample(item, value)}
                      onDelete={(item) => void deleteSample(item)}
                    />
                  ))}
                </div>
              </div>
            )}
          </section>

          <section className="panel panel--quiet" aria-labelledby="why-heading">
            <h2 id="why-heading">Why this improves word recognition</h2>
            <p className="muted">
              Normal training only learns from whole words the model could already read or that you
              checked. Rare letters, capitals and digits can stay unsupervised. A verified alphabet
              sheet gives every character an exact label and your real strokes, so the recognizer
              learns them at high weight instead of guessing. Confidence is never invented: the
              model still self-trains on your pages, and anything ambiguous on the sheet waits for
              your confirmation.
            </p>
          </section>
        </>
      )}

      <ConfirmDialog
        open={confirmDelete}
        title="Remove the alphabet sheet?"
        description="Its glyphs stop being used for training and handwriting generation. Your PDF is deleted from local storage. Retrain afterwards to rebuild the model without it."
        confirmLabel="Remove sheet"
        danger
        busy={busy === "delete-sheet"}
        onCancel={() => setConfirmDelete(false)}
        onConfirm={() => {
          void run("delete-sheet", async () => {
            await api.deleteAlphabet(profileId);
            setConfirmDelete(false);
            reload();
            setNotice("Alphabet sheet removed. Retrain to update the model.");
          });
        }}
      />
    </div>
  );
}

function AlphabetCard({
  letter,
  sample,
  duplicates,
  extra = false,
  busy,
  editing,
  draft,
  onDraft,
  onEdit,
  onCancelEdit,
  onSave,
  onConfirm,
  onDelete,
}: {
  letter: string;
  sample: AlphabetSample | null;
  duplicates: number;
  extra?: boolean;
  busy: boolean;
  editing: boolean;
  draft: string;
  onDraft: (value: string) => void;
  onEdit: (sample: AlphabetSample) => void;
  onCancelEdit: () => void;
  onSave: (sample: AlphabetSample, value: string) => void;
  onConfirm: (sample: AlphabetSample, value: boolean) => void;
  onDelete: (sample: AlphabetSample) => void;
}) {
  const status = !sample
    ? "missing"
    : sample.confirmed
      ? "ready"
      : sample.char
        ? "review"
        : "draft";

  return (
    <article className={`alphabet-card alphabet-card--${status}`}>
      <header>
        <span className="alphabet-card__char">{letter === " " ? "␣" : letter}</span>
        <StatusBadge
          status={status}
          tone={status === "ready" ? "ok" : status === "review" ? "warn" : "neutral"}
          label={
            status === "ready"
              ? "Verified"
              : status === "review"
                ? "Check"
                : status === "missing"
                  ? "Missing"
                  : "Unassigned"
          }
        />
      </header>
      <div className="alphabet-card__image">
        {sample ? (
          <img
            src={sample.image_url}
            alt={
              extra
                ? "Unassigned glyph"
                : `Your handwritten ${letter === " " ? "space" : letter}`
            }
            loading="lazy"
          />
        ) : (
          <span className="alphabet-card__empty">no glyph</span>
        )}
      </div>
      {sample && (
        <>
          <p className="alphabet-card__meta">
            {sample.auto_char || sample.expected_char || "—"} ·{" "}
            {Math.round(sample.confidence * 100)}%
            {sample.suspicious ? " · odd shape" : ""}
            {duplicates > 0 ? ` · +${duplicates} duplicate` : ""}
          </p>
          {editing ? (
            <form
              className="alphabet-card__form"
              onSubmit={(event) => {
                event.preventDefault();
                if (draft.trim()) onSave(sample, draft.trim());
              }}
            >
              <input
                value={draft}
                maxLength={1}
                autoFocus
                aria-label="Correct character"
                onChange={(event) => onDraft(event.target.value)}
              />
              <button
                type="submit"
                className="button button--primary button--small"
                disabled={busy || !draft.trim()}
              >
                Save
              </button>
              <button
                type="button"
                className="button button--ghost button--small"
                onClick={onCancelEdit}
              >
                Cancel
              </button>
            </form>
          ) : (
            <div className="alphabet-card__actions">
              {sample.char && (
                <button
                  type="button"
                  className="button button--ghost button--small"
                  disabled={busy}
                  onClick={() => onConfirm(sample, !sample.confirmed)}
                >
                  {sample.confirmed ? "Unverify" : "✓ Verify"}
                </button>
              )}
              <button
                type="button"
                className="button button--ghost button--small"
                disabled={busy}
                onClick={() => onEdit(sample)}
              >
                Fix
              </button>
              <button
                type="button"
                className="button button--danger-ghost button--small"
                disabled={busy}
                aria-label={`Delete glyph ${letter}`}
                onClick={() => onDelete(sample)}
              >
                ×
              </button>
            </div>
          )}
        </>
      )}
    </article>
  );
}
