import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";

import { JobProgress } from "../components/JobProgress";
import {
  Loading,
  Notice,
  PageHeader,
  StatCard,
  StatusBadge,
} from "../components/ui";
import { useAsync } from "../hooks/useJob";
import { api, ApiError } from "../services/api";
import type { GeneratedDocument, Job, PaperStyle } from "../types/api";

const SAMPLE = `The quick brown fox jumps over the lazy dog.
Handwriting is personal: every loop, slant and spacing is a small signature.
InkClone reuses the shapes it has actually seen, and tells you when it cannot.`;

interface FormState {
  profileId: string;
  name: string;
  text: string;
  pageSize: string;
  marginMm: number;
  lineSpacing: number;
  scale: number;
  inkColor: string;
  paperStyle: PaperStyle;
  seed: number;
}

const FALLBACK_FORM: FormState = {
  profileId: "",
  name: "Untitled handwriting",
  text: SAMPLE,
  pageSize: "A4",
  marginMm: 20,
  lineSpacing: 1,
  scale: 8.5,
  inkColor: "#1f3a6e",
  paperStyle: "ruled",
  seed: 1337,
};

export function GeneratePage() {
  const [params] = useSearchParams();
  const requestedProfile = params.get("profile") ?? "";
  const [form, setForm] = useState<FormState>(FALLBACK_FORM);
  const [jobId, setJobId] = useState<string | null>(null);
  const [documentId, setDocumentId] = useState<string | null>(null);
  const [result, setResult] = useState<GeneratedDocument | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [zoom, setZoom] = useState<number | null>(null);

  const loaded = useAsync(async () => {
    const [profiles, settings] = await Promise.all([api.listProfiles(), api.getSettings()]);
    return { profiles: profiles.profiles, settings };
  }, []);

  useEffect(() => {
    if (!loaded.data) return;
    const { settings } = loaded.data;
    const readyProfiles = loaded.data.profiles.filter((profile) => profile.status === "ready");
    const initialProfile =
      readyProfiles.find((profile) => profile.id === requestedProfile)?.id ??
      readyProfiles[0]?.id ??
      "";
    setForm((current) => ({
      ...current,
      profileId: current.profileId || initialProfile,
      pageSize: String(settings.settings.default_page_size ?? "A4"),
      marginMm: Number(settings.settings.default_margin_mm ?? 20),
      lineSpacing: Number(settings.settings.default_line_spacing ?? 1),
      scale: Number(settings.settings.default_handwriting_scale ?? 8.5),
      inkColor: String(settings.settings.default_ink_color ?? "#1f3a6e"),
      paperStyle: (settings.settings.default_paper_style ?? "ruled") as PaperStyle,
      seed: Number(settings.settings.default_seed ?? 1337),
    }));
  }, [loaded.data, requestedProfile]);

  const readyProfiles = useMemo(
    () => (loaded.data?.profiles ?? []).filter((profile) => profile.status === "ready"),
    [loaded.data],
  );
  const selected = readyProfiles.find((profile) => profile.id === form.profileId);
  const maxChars = loaded.data?.settings.limits.max_document_chars ?? 12000;

  const update = <K extends keyof FormState>(key: K, value: FormState[K]) =>
    setForm((current) => ({ ...current, [key]: value }));

  const submit = async () => {
    setSubmitting(true);
    setError(null);
    setResult(null);
    setDocumentId(null);
    try {
      const response = await api.createDocument({
        profile_id: form.profileId,
        name: form.name.trim() || "Untitled handwriting",
        text: form.text,
        settings: {
          page_size: form.pageSize,
          margin_mm: form.marginMm,
          line_spacing: form.lineSpacing,
          handwriting_scale: form.scale,
          ink_color: form.inkColor,
          paper_style: form.paperStyle,
          seed: form.seed,
        },
      });
      setDocumentId(response.document.id);
      setJobId(response.job.id);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "The document could not be started.");
    } finally {
      setSubmitting(false);
    }
  };

  const onFinished = async (job: Job) => {
    if (job.status !== "succeeded" || !documentId) return;
    try {
      const document = await api.getDocument(documentId);
      setResult(document);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "The document could not be loaded.");
    }
  };

  if (loaded.loading && !loaded.data) return <Loading />;
  if (loaded.error && !loaded.data) {
    return (
      <Notice tone="danger" title="Generate is unavailable">
        {loaded.error}
      </Notice>
    );
  }

  return (
    <div className="page">
      <PageHeader
        eyebrow="Generate"
        title="Set your text in your own hand"
        description="Paste typed text and InkClone lays it out with the strokes it observed in your scans. Observed words are reused first; unseen words are composed from observed letters."
        actions={
          <Link className="button button--ghost" to="/">
            Back to studio
          </Link>
        }
      />

      {readyProfiles.length === 0 && (
        <Notice tone="warning" title="No ready profile yet">
          Build a handwriting profile first. Upload scanned pages, review their text, then press
          Build profile.{" "}
          <Link className="text-link" to="/">
            Go to the studio
          </Link>
        </Notice>
      )}

      <div className="columns columns--generate">
        <form
          className="panel"
          onSubmit={(event) => {
            event.preventDefault();
            void submit();
          }}
        >
          <h2>Document</h2>
          <div className="form-grid">
            <label className="field">
              <span>Handwriting profile</span>
              <select
                value={form.profileId}
                onChange={(event) => update("profileId", event.target.value)}
                required
              >
                <option value="" disabled>
                  Choose a ready profile
                </option>
                {readyProfiles.map((profile) => (
                  <option key={profile.id} value={profile.id}>
                    {profile.name} · {Math.round(profile.coverage_percent)}% coverage
                  </option>
                ))}
              </select>
            </label>

            <label className="field">
              <span>Document name</span>
              <input
                value={form.name}
                maxLength={160}
                onChange={(event) => update("name", event.target.value)}
              />
            </label>
          </div>

          <label className="field">
            <span>
              Text to write <span className="muted small">({form.text.length} / {maxChars})</span>
            </span>
            <textarea
              rows={9}
              value={form.text}
              maxLength={maxChars}
              onChange={(event) => update("text", event.target.value)}
              required
            />
          </label>

          <h2 className="form-section">Appearance</h2>
          <div className="form-grid form-grid--three">
            <label className="field">
              <span>Page size</span>
              <select value={form.pageSize} onChange={(event) => update("pageSize", event.target.value)}>
                <option value="A4">A4</option>
                <option value="LETTER">US Letter</option>
              </select>
            </label>
            <label className="field">
              <span>Paper</span>
              <select
                value={form.paperStyle}
                onChange={(event) => update("paperStyle", event.target.value as PaperStyle)}
              >
                <option value="plain">Plain</option>
                <option value="ruled">Ruled</option>
                <option value="grid">Grid</option>
                <option value="dotted">Dotted</option>
              </select>
            </label>
            <label className="field">
              <span>Ink colour</span>
              <span className="color-field">
                <input
                  type="color"
                  value={form.inkColor}
                  onChange={(event) => update("inkColor", event.target.value)}
                />
                <code>{form.inkColor}</code>
              </span>
            </label>
            <label className="field">
              <span>Handwriting size ({form.scale.toFixed(1)})</span>
              <input
                type="range"
                min={4}
                max={18}
                step={0.5}
                value={form.scale}
                onChange={(event) => update("scale", Number(event.target.value))}
              />
            </label>
            <label className="field">
              <span>Margin ({form.marginMm} mm)</span>
              <input
                type="range"
                min={5}
                max={50}
                step={1}
                value={form.marginMm}
                onChange={(event) => update("marginMm", Number(event.target.value))}
              />
            </label>
            <label className="field">
              <span>Line spacing ({form.lineSpacing.toFixed(1)}×)</span>
              <input
                type="range"
                min={0.7}
                max={2}
                step={0.1}
                value={form.lineSpacing}
                onChange={(event) => update("lineSpacing", Number(event.target.value))}
              />
            </label>
          </div>

          <div className="seed-row">
            <label className="field field--grow">
              <span>Variation seed</span>
              <input
                type="number"
                min={0}
                max={2_147_483_647}
                value={form.seed}
                onChange={(event) => update("seed", Number(event.target.value))}
              />
            </label>
            <button
              type="button"
              className="button button--ghost"
              onClick={() => update("seed", Math.floor(Math.random() * 1_000_000))}
            >
              Randomise
            </button>
          </div>

          {error && <p className="form-error">{error}</p>}

          <div className="form-actions">
            <button
              type="submit"
              className="button button--primary button--large"
              disabled={!form.profileId || !form.text.trim() || submitting || Boolean(jobId && !result)}
            >
              {submitting ? "Starting…" : "Generate handwriting"}
            </button>
            <span className="muted small">
              {selected
                ? `Using ${selected.char_sample_count} observed letters and ${selected.word_sample_count} whole words.`
                : "Choose a profile to see its sample counts."}
            </span>
          </div>
        </form>

        <aside className="columns__side">
          <section className="panel panel--quiet">
            <h2>How generation works</h2>
            <ol className="explain">
              <li>
                <strong>Observed whole words</strong> are reused exactly as you wrote them.
              </li>
              <li>
                <strong>Unseen words</strong> are composed from observed letter variants, choosing
                shapes that fit their neighbours.
              </li>
              <li>
                <strong>Never-seen characters</strong> use a simple vector fallback shaped by your
                slant and stroke width, and are counted in the document warnings.
              </li>
            </ol>
            <p className="muted small">
              InkClone does not train a neural network and does not copy your scans into the
              output. Both SVG and PDF are vector files built from the same page model.
            </p>
          </section>

          <section className="panel">
            <h2>Safety & honesty</h2>
            <p className="muted small">
              Generated pages can look like original handwriting. Disclose synthetic documents where
              required and follow your institution&apos;s academic-integrity rules.
            </p>
          </section>
        </aside>
      </div>

      <JobProgress
        jobId={jobId}
        title="Composing your document"
        onFinished={(job) => {
          void onFinished(job);
          if (job.status === "failed") {
            setJobId(null);
          }
        }}
      />

      {result && (
        <section className="result" aria-labelledby="result-heading">
          <div className="section__head">
            <h2 id="result-heading">{result.name}</h2>
            <StatusBadge status={result.status} />
          </div>

          {result.warnings.length > 0 && (
            <Notice tone="warning" title="What this document could not reproduce">
              <ul className="warning-list">
                {result.warnings.map((warning) => (
                  <li key={warning.code}>{warning.message}</li>
                ))}
              </ul>
            </Notice>
          )}

          <div className="result__stats">
            <StatCard label="Glyphs placed" value={result.stats?.glyphs ?? 0} />
            <StatCard label="Observed words" value={result.stats?.observed_words ?? 0} />
            <StatCard label="Composed words" value={result.stats?.composed_words ?? 0} />
            <StatCard
              label="Fallback glyphs"
              value={result.stats?.fallback_glyphs ?? 0}
              hint="never observed in your samples"
            />
          </div>

          <div className="previews">
            {result.preview_urls.map((url, index) => (
              <button
                key={url}
                type="button"
                className="preview"
                onClick={() => setZoom(index)}
                aria-label={`Zoom page ${index + 1}`}
              >
                <img src={url} alt={`Generated page ${index + 1}`} />
                <span>Page {index + 1}</span>
              </button>
            ))}
          </div>

          <div className="downloads">
            <a className="button button--primary" href={result.pdf_url ?? "#"}>
              Download PDF
            </a>
            <a className="button button--ghost" href={result.svg_url ?? "#"}>
              {result.page_count > 1 ? "Download SVG bundle (ZIP)" : "Download SVG"}
            </a>
            <Link className="button button--ghost" to={`/documents/${result.id}`}>
              Open document
            </Link>
            <button
              type="button"
              className="button button--ghost"
              onClick={() => {
                setResult(null);
                setJobId(null);
                setDocumentId(null);
              }}
            >
              Write another
            </button>
          </div>
        </section>
      )}

      {zoom !== null && result && (
        <div className="overlay overlay--dark" role="presentation" onClick={() => setZoom(null)}>
          <div className="lightbox" onClick={(event) => event.stopPropagation()}>
            <img src={result.preview_urls[zoom]} alt={`Generated page ${zoom + 1}`} />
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
                Page {zoom + 1} of {result.page_count}
              </span>
              <button
                type="button"
                className="button button--ghost"
                disabled={zoom >= result.page_count - 1}
                onClick={() => setZoom((value) => Math.min(result.page_count - 1, (value ?? 0) + 1))}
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
    </div>
  );
}
