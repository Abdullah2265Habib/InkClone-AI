import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { JobProgress } from "../components/JobProgress";
import { Loading, Notice, PageHeader, StatCard, StatusBadge } from "../components/ui";
import { useAsync } from "../hooks/useJob";
import { api, ApiError } from "../services/api";
import { formatDate } from "../services/format";
import type { PredictionPage, PredictionView, WordPrediction } from "../types/api";

const VIEWS: Array<{ id: PredictionView; label: string; hint: string }> = [
  { id: "all", label: "All words", hint: "Every word found on your pages" },
  { id: "confident", label: "Confident", hint: "Words the model reads with high certainty" },
  { id: "uncertain", label: "Uncertain", hint: "Readings the model is unsure about — best to check" },
  { id: "verified", label: "Checked by you", hint: "Words you confirmed or corrected" },
  { id: "wrong", label: "Model was wrong", hint: "Your correction differs from the model's reading" },
  { id: "test", label: "Held-out test", hint: "Checked words kept out of training to measure accuracy" },
];

const PAGE_SIZE = 48;

function pct(value: number | undefined | null): string {
  return typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "—";
}

export function ModelCheckPage() {
  const { profileId = "" } = useParams();
  const [tab, setTab] = useState<"words" | "letters">("words");
  const [view, setView] = useState<PredictionView>("all");
  const [query, setQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<PredictionPage | null>(null);
  const [loadingWords, setLoadingWords] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);

  const profile = useAsync(() => api.getProfile(profileId), [profileId]);
  const overview = useAsync(() => api.getModel(profileId), [profileId]);
  const letters = useAsync(
    () => (tab === "letters" ? api.getLetters(profileId) : Promise.resolve(null)),
    [profileId, tab],
  );

  const loadWords = useCallback(async () => {
    setLoadingWords(true);
    try {
      setPage(await api.getPredictions(profileId, { view, q: query, offset, limit: PAGE_SIZE }));
      setError(null);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Could not load predictions.");
    } finally {
      setLoadingWords(false);
    }
  }, [profileId, view, query, offset]);

  useEffect(() => {
    if (tab === "words" && overview.data) void loadWords();
  }, [tab, loadWords, overview.data]);

  useEffect(() => {
    if (profile.data?.active_job?.id) setJobId(profile.data.active_job.id);
  }, [profile.data?.active_job?.id]);

  const retrain = async () => {
    try {
      const response = await api.trainProfile(profileId);
      setJobId(response.job.id);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Training could not start.");
    }
  };

  if (overview.loading && !overview.data) return <Loading label="Loading model results" />;
  if (overview.error && !overview.data) {
    return (
      <div className="page">
        <Link className="back-link" to={`/profiles/${profileId}`}>
          ← Back to profile
        </Link>
        <Notice tone="warning" title="No trained model yet">
          {overview.error}
        </Notice>
        <JobProgress jobId={jobId} title="Training your model" onFinished={() => overview.reload()} />
        <button type="button" className="button button--primary" onClick={() => void retrain()}>
          Train now
        </button>
      </div>
    );
  }
  const data = overview.data;
  if (!data) return null;
  const m = data.metrics;
  const test = m.test;

  return (
    <div className="page">
      <Link className="back-link" to={`/profiles/${profileId}`}>
        ← Back to profile
      </Link>
      <PageHeader
        eyebrow="Model check"
        title={`Is the model reading ${profile.data?.name ?? "your handwriting"} correctly?`}
        description={
          <span className="muted">
            Model {data.version} · trained {formatDate(data.trained_at)} · {m.preset} preset ·{" "}
            {Math.round((m.trained_seconds ?? 0) / 60)} min on CPU
          </span>
        }
        actions={
          <button
            type="button"
            className="button button--primary"
            onClick={() => void retrain()}
            disabled={jobId !== null}
          >
            {data.needs_retrain ? "Retrain with corrections" : "Retrain from scratch"}
          </button>
        }
      />

      {data.needs_retrain && (
        <Notice tone="info" title="Corrections waiting">
          You changed labels or documents since this model was trained. Retraining starts from
          scratch, uses your corrections, and deletes the previous model version.
        </Notice>
      )}
      {error && (
        <Notice tone="danger" onClose={() => setError(null)}>
          {error}
        </Notice>
      )}
      <JobProgress
        jobId={jobId}
        title="Training your model"
        onFinished={(job) => {
          if (job.status === "succeeded") setJobId(null);
          overview.reload();
          profile.reload();
          void loadWords();
        }}
      />

      <div className="stats-grid">
        <StatCard
          label="Accuracy on held-out words"
          value={test && test.count ? pct(test.word_accuracy) : "—"}
          hint={
            test && test.count
              ? `${test.count} words you checked, never seen in training · letters ${pct(test.character_accuracy)}`
              : "Check at least 12 words below, then retrain to measure real accuracy"
          }
        />
        <StatCard
          label="Words read confidently"
          value={pct(m.confident_ratio)}
          hint={`${data.counts.confident} of ${data.counts.words} words found on your pages`}
        />
        <StatCard
          label="Checked by you"
          value={data.counts.verified}
          hint={`${data.counts.verified_correct} right · ${data.counts.verified_wrong} wrong (current model)`}
        />
        <StatCard
          label="Synthetic test accuracy"
          value={pct(m.synthetic_accuracy)}
          hint={m.palace_script ? "Palace Script style renders" : "Palace Script font not found"}
        />
      </div>

      <div className="segmented" role="tablist" aria-label="Check by">
        <button
          type="button"
          role="tab"
          aria-selected={tab === "words"}
          className={tab === "words" ? "segmented__item segmented__item--active" : "segmented__item"}
          onClick={() => setTab("words")}
        >
          Words
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "letters"}
          className={tab === "letters" ? "segmented__item segmented__item--active" : "segmented__item"}
          onClick={() => setTab("letters")}
        >
          Letters (alphabet)
        </button>
      </div>

      {tab === "words" ? (
        <section className="panel" aria-label="Word predictions">
          <div className="check-toolbar">
            <div className="chips" role="radiogroup" aria-label="Filter words">
              {VIEWS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  role="radio"
                  aria-checked={view === item.id}
                  title={item.hint}
                  className={view === item.id ? "chip chip--active" : "chip chip--button"}
                  onClick={() => {
                    setView(item.id);
                    setOffset(0);
                  }}
                >
                  {item.label}
                </button>
              ))}
            </div>
            <label className="field check-toolbar__search">
              <span className="visually-hidden">Search words</span>
              <input
                type="search"
                placeholder="Search a word…"
                value={query}
                onChange={(event) => {
                  setQuery(event.target.value);
                  setOffset(0);
                }}
              />
            </label>
          </div>
          {page?.stale ? (
            <Notice tone="info">
              {page.stale} word(s) are hidden because you edited line boxes on their pages. Retrain
              to read them again.
            </Notice>
          ) : null}
          <p className="muted check-help">
            Left: the word as it appears in your scan. Right: what the model read, letter by
            letter. If it is wrong, type the correct word and press Enter — corrections are used
            the next time the model is trained.
          </p>

          {loadingWords && !page ? (
            <Loading label="Loading words" />
          ) : page && page.items.length === 0 ? (
            <p className="muted">No words in this view.</p>
          ) : (
            <div className="word-grid">
              {page?.items.map((item) => (
                <WordCard
                  key={item.key}
                  item={item}
                  profileId={profileId}
                  onSaved={() => {
                    overview.reload();
                  }}
                />
              ))}
            </div>
          )}

          {page && page.total > PAGE_SIZE && (
            <div className="pager">
              <button
                type="button"
                className="button button--ghost button--small"
                disabled={offset === 0}
                onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
              >
                ← Previous
              </button>
              <span className="muted">
                {offset + 1}–{Math.min(page.total, offset + PAGE_SIZE)} of {page.total}
              </span>
              <button
                type="button"
                className="button button--ghost button--small"
                disabled={offset + PAGE_SIZE >= page.total}
                onClick={() => setOffset(offset + PAGE_SIZE)}
              >
                Next →
              </button>
            </div>
          )}
        </section>
      ) : (
        <section className="panel" aria-label="Letters">
          <p className="muted check-help">
            These are the letters cut from your own words that the generator draws with. Letters
            with no samples are drawn from Palace Script adjusted to your slant and pen width.
          </p>
          {letters.loading && !letters.data ? (
            <Loading label="Loading letters" />
          ) : (
            <div className="letter-grid">
              {letters.data?.letters.map((letter) => (
                <article
                  key={letter.char}
                  className={letter.count ? "letter-card" : "letter-card letter-card--missing"}
                >
                  <header>
                    <span className="letter-card__char">{letter.char}</span>
                    <span className="muted">{letter.count ? `${letter.count} samples` : "not found"}</span>
                  </header>
                  <div className="letter-card__samples">
                    {letter.samples.map((sample) => (
                      <img key={sample.id} src={sample.svg_url} alt={`Your "${letter.char}"`} loading="lazy" />
                    ))}
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}

function WordCard({
  item,
  profileId,
  onSaved,
}: {
  item: WordPrediction;
  profileId: string;
  onSaved: () => void;
}) {
  const [label, setLabel] = useState(item.label);
  const [draft, setDraft] = useState(item.label || item.prediction);
  const [editing, setEditing] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const save = async (text: string) => {
    setSaving(true);
    setError(null);
    try {
      const result = await api.setWordLabel(profileId, item.page_id, item.wid, text);
      setLabel(result.label);
      setEditing(false);
      onSaved();
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Could not save.");
    } finally {
      setSaving(false);
    }
  };

  const correct = label ? label === item.prediction : null;
  const status = correct === null ? (item.confident ? "confident" : "uncertain") : correct ? "right" : "wrong";

  return (
    <article className={`word-card word-card--${status}`}>
      <div className="word-card__scan">
        <img src={item.image_url} alt={`Scanned word, read as "${item.prediction}"`} loading="lazy" />
      </div>
      <div className="word-card__body">
        <div className="word-card__reading">
          <span className="word-card__prediction">{item.prediction || "∅"}</span>
          <StatusBadge
            status={status}
            tone={status === "right" || status === "confident" ? "ok" : status === "wrong" ? "bad" : "warn"}
            label={
              status === "right"
                ? "Correct"
                : status === "wrong"
                  ? "Wrong"
                  : `${Math.round(item.confidence * 100)}% sure`
            }
          />
        </div>
        {item.chars.length > 0 && (
          <div className="word-card__letters" aria-label="Letters as segmented by the model">
            {item.chars.map((ch, index) => (
              <figure key={`${ch.char}-${index}`} className="letter-chip">
                <img src={ch.image_url} alt="" loading="lazy" />
                <figcaption>{ch.char === " " ? "␣" : ch.char}</figcaption>
              </figure>
            ))}
          </div>
        )}
        {label && label !== item.prediction && (
          <p className="word-card__truth">
            You wrote: <strong>{label}</strong>
          </p>
        )}
        {editing ? (
          <form
            className="word-card__form"
            onSubmit={(event) => {
              event.preventDefault();
              void save(draft);
            }}
          >
            <input
              value={draft}
              maxLength={64}
              autoFocus
              aria-label="Correct word"
              onChange={(event) => setDraft(event.target.value)}
            />
            <button type="submit" className="button button--primary button--small" disabled={saving}>
              Save
            </button>
            <button type="button" className="button button--ghost button--small" onClick={() => setEditing(false)}>
              Cancel
            </button>
          </form>
        ) : (
          <div className="word-card__actions">
            {!label && (
              <button
                type="button"
                className="button button--ghost button--small"
                disabled={saving || !item.prediction}
                onClick={() => void save(item.prediction)}
              >
                ✓ Right
              </button>
            )}
            <button type="button" className="button button--ghost button--small" onClick={() => setEditing(true)}>
              {label ? "Edit" : "✗ Fix"}
            </button>
            {label && (
              <button
                type="button"
                className="button button--ghost button--small"
                disabled={saving}
                onClick={() => void save("")}
              >
                Clear
              </button>
            )}
          </div>
        )}
        {error && <p className="form-error">{error}</p>}
      </div>
    </article>
  );
}
