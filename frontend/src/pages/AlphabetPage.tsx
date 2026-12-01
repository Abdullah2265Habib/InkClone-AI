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
import type { AlphabetLetter, AlphabetSample, Job } from "../types/api";

const GUIDE: Array<{ label: string; chars: string }> = [
  { label: "Lowercase", chars: "abcdefghijklmnopqrstuvwxyz" },
  { label: "Uppercase", chars: "ABCDEFGHIJKLMNOPQRSTUVWXYZ" },
  { label: "Digits", chars: "0123456789" },
  { label: "Special characters", chars: ".,;:!?'\"-()&/@+%=*<>[]#$_" },
];
const GUIDE_TOTAL = GUIDE.reduce((sum, group) => sum + group.chars.length, 0);

type RowAction =
  | { kind: "relabel"; row: number; char: string; shift: boolean }
  | { kind: "confirm"; row: number; confirmed: boolean }
  | { kind: "delete"; row: number; shift: boolean };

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
    const { counts } = result;
    if (result.layout === "rows" && counts.rows !== counts.expected_rows && counts.rows !== 62) {
      setNotice(
        `Found ${counts.rows} rows, but the sheet has ${counts.expected_rows} characters, so the rows are labelled in order and need checking. Find the first row whose pictures do not match its character and use “This row is…”.`,
      );
    } else {
      setNotice(
        `Found ${counts.samples} samples of ${counts.detected} characters. Check the pictures below, then retrain.`,
      );
    }
  };

  const onJobFinished = (job: Job) => {
    reload();
    if (job.status === "succeeded") {
      setJobId(null);
      setNotice(
        "Model trained. It learned your letters first, then words built from them, then your pages.",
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
  const unconfirmed = data.counts.samples - data.counts.confirmed;
  const rowsLayout = data.layout === "rows";
  const rowMismatch =
    rowsLayout &&
    data.counts.rows > 0 &&
    data.counts.rows !== data.counts.expected_rows &&
    data.counts.rows !== 62;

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

  const rowAction = async (action: RowAction) => {
    await run(`row:${action.row}`, async () => {
      if (action.kind === "relabel") {
        await api.updateAlphabetRow(profileId, action.row, {
          char: action.char,
          shift_following: action.shift,
        });
        setNotice(
          action.shift
            ? `Row ${action.row + 1} is now “${action.char}” and the rows below follow the sheet order. Check them, then confirm.`
            : `Row ${action.row + 1} is now “${action.char}”.`,
        );
      } else if (action.kind === "confirm") {
        await api.updateAlphabetRow(profileId, action.row, { confirmed: action.confirmed });
      } else {
        await api.deleteAlphabetRow(profileId, action.row, action.shift);
        setNotice(
          action.shift
            ? `Row ${action.row + 1} deleted; the rows below moved up one character.`
            : `Row ${action.row + 1} deleted.`,
        );
      }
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

  const cardProps = (letterChar: string, sample: AlphabetSample | null) => ({
    busy: busy === `sample:${sample?.id ?? letterChar}`,
    editing: editingId === sample?.id,
    draft,
    onDraft: setDraft,
    onEdit: (item: AlphabetSample) => {
      setEditingId(item.id);
      setDraft(item.char);
    },
    onCancelEdit: () => setEditingId(null),
    onSave: (item: AlphabetSample, value: string) => void saveChar(item, value),
    onConfirm: (item: AlphabetSample, value: boolean) => void confirmSample(item, value),
    onDelete: (item: AlphabetSample) => void deleteSample(item),
  });

  return (
    <div className="page">
      <Link className="back-link" to={`/profiles/${profileId}`}>
        ← Back to profile
      </Link>

      <PageHeader
        eyebrow="Alphabet sheet"
        title="Teach the profile every character first"
        description={
          <>
            <StatusBadge status={data.status === "empty" ? "draft" : data.status} />
            <span className="muted">
              {" "}
              {confirmedChars} of {data.counts.total} characters verified
              {data.counts.confirmed ? ` · ${data.counts.confirmed} samples` : ""}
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
              Write <strong>one row per character</strong>, in exactly this order, with about{" "}
              <strong>{data.samples_per_char} samples</strong> of that character in its row. That
              is {GUIDE_TOTAL} rows, usually 5–7 pages. The model learns each character from
              your own strokes before it reads your words.
            </p>
          </div>
        </div>
        <ol className="alphabet-guide">
          {GUIDE.map((group) => (
            <li key={group.label}>
              <span className="alphabet-guide__label">
                {group.label} · {group.chars.length} rows
              </span>
              <span className="alphabet-guide__chars" aria-label={group.chars.split("").join(" ")}>
                {group.chars.split("").map((char) => (
                  <span key={char} className="alphabet-guide__char">
                    {char}
                  </span>
                ))}
              </span>
            </li>
          ))}
        </ol>
        <div className="alphabet-example" aria-hidden="true">
          <span>a a a a a a a a a a</span>
          <span>b b b b b b b b b b</span>
          <span>c c c c c c c c c c</span>
          <span className="muted">…</span>
        </div>
        <ul className="alphabet-tips muted">
          <li>
            Leave a <strong>blank line between rows</strong> and a letter-sized space between
            samples. Do not join them.
          </li>
          <li>
            Write naturally — vary the samples a little, the way the letter really looks in your
            words. Small marks like <code>.</code> <code>,</code> <code>-</code> get their own row
            too.
          </li>
          <li>
            Use dark ink on plain or lightly ruled paper. Continue on the next page when one is
            full and keep the pages in order in one PDF. No headings or row labels.
          </li>
          <li>
            Short of time? Stop after the digits ({GUIDE_TOTAL - GUIDE[3].chars.length} rows);
            special characters are then learned from fonts only.
          </li>
          <li>
            When the row count matches, every row is confirmed automatically. If a row was missed
            or split, all rows are marked <em>check</em> and one “This row is…” fix realigns the
            rest.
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
              One PDF (all pages). It is saved in your profile's dataset folder under{" "}
            <code>alphabet/</code>, apart from your writing PDFs. Uploading replaces the previous
            alphabet sheet and its glyphs.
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
          subtitle="or click to browse · one row per character, about 10 samples each"
          hint={`Up to ${profile.data?.limits.max_upload_mb ?? 25} MB`}
        />
        {data.source && (
          <p className="muted alphabet-source">
            {data.source.page_count} page{data.source.page_count === 1 ? "" : "s"} · uploaded{" "}
            {formatDate(data.source.uploaded_at)}
            {data.source.dataset_relpath ? ` · dataset/${data.source.dataset_relpath}` : ""}
            {rowsLayout ? ` · ${data.counts.rows} rows` : " · one-sample sheet"} ·{" "}
            {data.counts.extras} unassigned glyph{data.counts.extras === 1 ? "" : "s"}
          </p>
        )}
      </section>

      {data.status !== "empty" && (
        <>
          <div className="stats-grid">
            <StatCard
              label="Characters"
              value={`${data.counts.detected} / ${data.counts.total}`}
              hint="Characters with at least one sample"
            />
            <StatCard
              label="Verified"
              value={confirmedChars}
              hint="Characters used for training and handwriting generation"
            />
            <StatCard
              label="Samples"
              value={`${data.counts.confirmed} / ${data.counts.samples}`}
              hint="Verified samples out of all labelled samples"
            />
            {rowsLayout ? (
              <StatCard
                label="Rows"
                value={`${data.counts.rows} / ${data.counts.expected_rows}`}
                hint="Rows detected on the sheet / characters expected"
              />
            ) : (
              <StatCard
                label="Unassigned"
                value={data.counts.extras}
                hint="Extra marks or duplicates you can relabel or delete"
              />
            )}
          </div>

          {rowMismatch && (
            <Notice tone="warning" title="Row count does not match">
              {data.counts.rows} rows were found for {data.counts.expected_rows} characters, so a
              row was probably missed, split in two, or a stray mark became a row. Scroll down to
              the first character whose pictures show a different character, and use “This row
              is…” with “shift the rows below” (or delete a stray row). Then confirm.
            </Notice>
          )}

          <section className="panel" aria-labelledby="review-heading">
            <div className="panel__head">
              <div>
                <h2 id="review-heading">Check the glyphs</h2>
                <p className="muted">
                  Each picture is cut from your sheet. Only verified samples are used. Fix a whole
                  row when it landed on the wrong character, or a single picture when one sample
                  is wrong.
                </p>
              </div>
              <div className="toolbar">
                <button
                  type="button"
                  className="button button--ghost button--small"
                  disabled={busy !== null || unconfirmed <= 0}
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
                {rowsLayout ? (
                  <div className="alphabet-rows">
                    {group.letters.map((letter) => (
                      <AlphabetRowCard
                        key={letter.char}
                        letter={letter}
                        target={data.samples_per_char}
                        busyRow={busy?.startsWith("row:") ? Number(busy.slice(4)) : null}
                        disabled={busy !== null || jobId !== null}
                        onRowAction={(action) => void rowAction(action)}
                        shiftByDefault={rowMismatch}
                        editingId={editingId}
                        busySample={busy?.startsWith("sample:") ? busy.slice(7) : null}
                        draft={draft}
                        onDraft={setDraft}
                        onEdit={(item) => {
                          setEditingId(item.id);
                          setDraft(item.char);
                        }}
                        onCancelEdit={() => setEditingId(null)}
                        onSave={(item, value) => void saveChar(item, value)}
                        onDelete={(item) => void deleteSample(item)}
                      />
                    ))}
                  </div>
                ) : (
                  <div className="letter-grid">
                    {group.letters.map((letter) => (
                      <AlphabetCard
                        key={letter.char}
                        letter={letter.char}
                        sample={letter.sample}
                        duplicates={letter.duplicates}
                        {...cardProps(letter.char, letter.sample)}
                      />
                    ))}
                  </div>
                )}
              </div>
            ))}

            {data.extras.length > 0 && (
              <div className="alphabet-group">
                <h3>Unassigned glyphs</h3>
                <p className="muted">
                  These detections did not fit the sequence. Relabel one with its character, or
                  delete it.
                </p>
                <div className="letter-grid">
                  {data.extras.map((sample) => (
                    <AlphabetCard
                      key={sample.id}
                      letter={sample.char || "?"}
                      sample={sample}
                      duplicates={0}
                      extra
                      {...cardProps(sample.id, sample)}
                    />
                  ))}
                </div>
              </div>
            )}
          </section>

          <section className="panel panel--quiet" aria-labelledby="why-heading">
            <h2 id="why-heading">How the model uses these samples</h2>
            <p className="muted">
              Training starts with your letters: each verified sample is learned on its own, and
              thousands of practice words are built from your samples at their real size and
              height on the line, so the model learns that a small round mark is “o” while a tall
              one is “O”, or that “,” hangs below the line while “'” sits at the top. Only then
              does it read your pages, so whole words are recognized from letters it already
              knows. Ten samples per character show it how your letters vary.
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

function AlphabetRowCard({
  letter,
  target,
  busyRow,
  busySample,
  disabled,
  editingId,
  draft,
  onDraft,
  onEdit,
  onCancelEdit,
  onSave,
  onDelete,
  onRowAction,
  shiftByDefault,
}: {
  letter: AlphabetLetter;
  target: number;
  busyRow: number | null;
  busySample: string | null;
  disabled: boolean;
  editingId: string | null;
  draft: string;
  onDraft: (value: string) => void;
  onEdit: (sample: AlphabetSample) => void;
  onCancelEdit: () => void;
  onSave: (sample: AlphabetSample, value: string) => void;
  onDelete: (sample: AlphabetSample) => void;
  onRowAction: (action: RowAction) => void;
  shiftByDefault: boolean;
}) {
  const [relabelRow, setRelabelRow] = useState<number | null>(null);
  const [deleteRow, setDeleteRow] = useState<number | null>(null);
  const [rowDraft, setRowDraft] = useState("");
  const [shift, setShift] = useState(true);

  const status =
    letter.count === 0
      ? "missing"
      : letter.confirmed === letter.count
        ? "ready"
        : letter.confirmed > 0
          ? "partial"
          : "review";
  const editing = letter.samples.find((sample) => sample.id === editingId) ?? null;
  const display = letter.char === " " ? "␣" : letter.char;

  return (
    <article className={`alphabet-row alphabet-row--${status}`}>
      <div className="alphabet-row__head">
        <span className="alphabet-row__char" title={`Character ${display}`}>
          {display}
        </span>
        <StatusBadge
          status={status}
          tone={status === "ready" ? "ok" : status === "missing" ? "neutral" : "warn"}
          label={
            status === "missing"
              ? "Missing"
              : `${letter.confirmed}/${letter.count} verified`
          }
        />
        {letter.count > 0 && letter.count < Math.ceil(target / 2) && (
          <span className="alphabet-row__hint">few samples</span>
        )}
      </div>

      {letter.count === 0 ? (
        <p className="alphabet-row__empty muted">
          No row is labelled “{display}”. If its row was shifted, fix the row above with “This row
          is…”.
        </p>
      ) : (
        <ul className="alphabet-row__samples" aria-label={`Samples of ${display}`}>
          {letter.samples.map((sample) => (
            <li
              key={sample.id}
              className={[
                "alphabet-thumb",
                sample.confirmed ? "alphabet-thumb--ok" : "alphabet-thumb--check",
                sample.suspicious ? "alphabet-thumb--odd" : "",
              ].join(" ")}
            >
              <button
                type="button"
                className="alphabet-thumb__image"
                disabled={disabled}
                title={
                  sample.suspicious
                    ? "Odd shape (maybe two samples joined) · click to relabel"
                    : "Click to relabel this sample"
                }
                onClick={() => onEdit(sample)}
              >
                <img src={sample.image_url} alt={`Sample of ${display}`} loading="lazy" />
              </button>
              <button
                type="button"
                className="alphabet-thumb__remove"
                disabled={disabled || busySample === sample.id}
                aria-label={`Delete this sample of ${display}`}
                onClick={() => onDelete(sample)}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      )}

      {editing && (
        <form
          className="alphabet-row__form"
          onSubmit={(event) => {
            event.preventDefault();
            if (draft.trim()) onSave(editing, draft.trim());
          }}
        >
          <span className="muted">This one sample is</span>
          <input
            value={draft}
            maxLength={1}
            autoFocus
            aria-label="Correct character for this sample"
            onChange={(event) => onDraft(event.target.value)}
          />
          <button
            type="submit"
            className="button button--primary button--small"
            disabled={disabled || !draft.trim()}
          >
            Save
          </button>
          <button type="button" className="button button--ghost button--small" onClick={onCancelEdit}>
            Cancel
          </button>
        </form>
      )}

      {letter.rows.map((row) => {
        const rowBusy = busyRow === row;
        const rowSamples = letter.samples.filter((sample) => sample.row_index === row);
        const rowConfirmed = rowSamples.length > 0 && rowSamples.every((s) => s.confirmed);
        return (
          <div key={row} className="alphabet-row__actions">
            <span className="alphabet-row__label">
              Row {row + 1}
              {rowSamples.length ? ` · page ${rowSamples[0].page_index + 1}` : ""}
            </span>
            {relabelRow === row ? (
              <form
                className="alphabet-row__form"
                onSubmit={(event) => {
                  event.preventDefault();
                  const value = rowDraft.trim();
                  if (!value) return;
                  onRowAction({ kind: "relabel", row, char: value, shift });
                  setRelabelRow(null);
                }}
              >
                <span className="muted">This row is</span>
                <input
                  value={rowDraft}
                  maxLength={1}
                  autoFocus
                  aria-label={`Character written in row ${row + 1}`}
                  onChange={(event) => setRowDraft(event.target.value)}
                />
                <label className="alphabet-row__check">
                  <input
                    type="checkbox"
                    checked={shift}
                    onChange={(event) => setShift(event.target.checked)}
                  />
                  shift the rows below to follow
                </label>
                <button
                  type="submit"
                  className="button button--primary button--small"
                  disabled={disabled || !rowDraft.trim()}
                >
                  Apply
                </button>
                <button
                  type="button"
                  className="button button--ghost button--small"
                  onClick={() => setRelabelRow(null)}
                >
                  Cancel
                </button>
              </form>
            ) : deleteRow === row ? (
              <form
                className="alphabet-row__form"
                onSubmit={(event) => {
                  event.preventDefault();
                  onRowAction({ kind: "delete", row, shift });
                  setDeleteRow(null);
                }}
              >
                <span className="muted">Delete all {rowSamples.length} samples of this row?</span>
                <label className="alphabet-row__check">
                  <input
                    type="checkbox"
                    checked={shift}
                    onChange={(event) => setShift(event.target.checked)}
                  />
                  move the rows below up one character
                </label>
                <button
                  type="submit"
                  className="button button--danger button--small"
                  disabled={disabled}
                >
                  Delete row
                </button>
                <button
                  type="button"
                  className="button button--ghost button--small"
                  onClick={() => setDeleteRow(null)}
                >
                  Cancel
                </button>
              </form>
            ) : (
              <div className="toolbar">
                <button
                  type="button"
                  className="button button--ghost button--small"
                  disabled={disabled || rowBusy}
                  onClick={() => onRowAction({ kind: "confirm", row, confirmed: !rowConfirmed })}
                >
                  {rowConfirmed ? "Unverify row" : "✓ Verify row"}
                </button>
                <button
                  type="button"
                  className="button button--ghost button--small"
                  disabled={disabled || rowBusy}
                  onClick={() => {
                    setRelabelRow(row);
                    setDeleteRow(null);
                    setRowDraft("");
                    setShift(true);
                  }}
                >
                  This row is…
                </button>
                <button
                  type="button"
                  className="button button--danger-ghost button--small"
                  disabled={disabled || rowBusy}
                  title="Delete this row (a stray mark, or one row split in two)"
                  onClick={() => {
                    setDeleteRow(row);
                    setRelabelRow(null);
                    setShift(shiftByDefault);
                  }}
                >
                  Delete row
                </button>
              </div>
            )}
          </div>
        );
      })}
    </article>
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
