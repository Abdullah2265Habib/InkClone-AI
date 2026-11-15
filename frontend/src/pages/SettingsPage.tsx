import { useEffect, useState } from "react";

import { ConfirmDialog, Loading, Notice, PageHeader, StatusBadge } from "../components/ui";
import { useAsync } from "../hooks/useJob";
import { api, ApiError } from "../services/api";
import { formatBytes, titleCase } from "../services/format";
import type { PaperStyle } from "../types/api";

interface SettingsForm {
  default_page_size: string;
  default_margin_mm: number;
  default_line_spacing: number;
  default_handwriting_scale: number;
  default_ink_color: string;
  default_paper_style: PaperStyle;
  default_seed: number;
  [key: string]: unknown;
}

export function SettingsPage() {
  const [form, setForm] = useState<SettingsForm | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [confirmPurge, setConfirmPurge] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [purgeText, setPurgeText] = useState("");

  const loaded = useAsync(() => api.getSettings(), []);

  useEffect(() => {
    if (!loaded.data) return;
    const values = loaded.data.settings;
    setForm({
      default_page_size: String(values.default_page_size ?? "A4"),
      default_margin_mm: Number(values.default_margin_mm ?? 20),
      default_line_spacing: Number(values.default_line_spacing ?? 1),
      default_handwriting_scale: Number(values.default_handwriting_scale ?? 8.5),
      default_ink_color: String(values.default_ink_color ?? "#1f3a6e"),
      default_paper_style: (values.default_paper_style ?? "plain") as PaperStyle,
      default_seed: Number(values.default_seed ?? 1337),
    });
  }, [loaded.data]);

  if (loaded.loading && !loaded.data) return <Loading label="Loading settings" />;
  if (!loaded.data) {
    return (
      <Notice tone="danger" title="Settings unavailable">
        {loaded.error ?? "The local server did not return settings."}
      </Notice>
    );
  }

  const data = loaded.data;

  const save = async () => {
    if (!form) return;
    setBusy("save");
    setError(null);
    setNotice(null);
    try {
      await api.updateSettings(form);
      setNotice("Defaults saved. New documents will start with these values.");
      loaded.reload();
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Could not save settings.");
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="page">
      <PageHeader
        eyebrow="Settings"
        title="Local storage & defaults"
        description="InkClone has no database and no cloud service. Profiles, scans, learned samples and exports are plain files in the local storage folder."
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

      <div className="columns">
        <div className="columns__main">
          <section className="panel" aria-labelledby="defaults-heading">
            <div className="panel__head">
              <div>
                <h2 id="defaults-heading">Document defaults</h2>
                <p className="muted">
                  These values pre-fill the Generate screen. Each document can still override them.
                </p>
              </div>
            </div>
            {form && (
              <form
                className="form-grid form-grid--three"
                onSubmit={(event) => {
                  event.preventDefault();
                  void save();
                }}
              >
                <label className="field">
                  <span>Page size</span>
                  <select
                    value={form.default_page_size}
                    onChange={(event) =>
                      setForm({ ...form, default_page_size: event.target.value })
                    }
                  >
                    <option value="A4">A4</option>
                    <option value="LETTER">US Letter</option>
                  </select>
                </label>
                <label className="field">
                  <span>Paper style</span>
                  <select
                    value={form.default_paper_style}
                    onChange={(event) =>
                      setForm({ ...form, default_paper_style: event.target.value as PaperStyle })
                    }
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
                      value={form.default_ink_color}
                      onChange={(event) =>
                        setForm({ ...form, default_ink_color: event.target.value })
                      }
                    />
                    <code>{form.default_ink_color}</code>
                  </span>
                </label>
                <label className="field">
                  <span>Margin (mm)</span>
                  <input
                    type="number"
                    min={5}
                    max={60}
                    value={form.default_margin_mm}
                    onChange={(event) =>
                      setForm({ ...form, default_margin_mm: Number(event.target.value) })
                    }
                  />
                </label>
                <label className="field">
                  <span>Line spacing</span>
                  <input
                    type="number"
                    min={0.7}
                    max={2.5}
                    step={0.1}
                    value={form.default_line_spacing}
                    onChange={(event) =>
                      setForm({ ...form, default_line_spacing: Number(event.target.value) })
                    }
                  />
                </label>
                <label className="field">
                  <span>Handwriting size</span>
                  <input
                    type="number"
                    min={4}
                    max={24}
                    step={0.5}
                    value={form.default_handwriting_scale}
                    onChange={(event) =>
                      setForm({ ...form, default_handwriting_scale: Number(event.target.value) })
                    }
                  />
                </label>
                <label className="field">
                  <span>Variation seed</span>
                  <input
                    type="number"
                    min={0}
                    max={2_147_483_647}
                    value={form.default_seed}
                    onChange={(event) =>
                      setForm({ ...form, default_seed: Number(event.target.value) })
                    }
                  />
                </label>
                <div className="field field--actions">
                  <button type="submit" className="button button--primary" disabled={busy === "save"}>
                    {busy === "save" ? "Saving…" : "Save defaults"}
                  </button>
                </div>
              </form>
            )}
          </section>

          <section className="panel" aria-labelledby="limits-heading">
            <h2 id="limits-heading">Local limits</h2>
            <dl className="facts facts--grid">
              <div>
                <dt>Upload size</dt>
                <dd>{data.limits.max_upload_mb} MB</dd>
              </div>
              <div>
                <dt>Pages per PDF</dt>
                <dd>{data.limits.max_pages_per_document}</dd>
              </div>
              <div>
                <dt>Pages per profile</dt>
                <dd>{data.limits.max_profile_pages}</dd>
              </div>
              <div>
                <dt>PDFs per profile</dt>
                <dd>{data.limits.max_documents_per_profile}</dd>
              </div>
              <div>
                <dt>Document characters</dt>
                <dd>{data.limits.max_document_chars.toLocaleString()}</dd>
              </div>
              <div>
                <dt>Document pages</dt>
                <dd>{data.limits.max_document_pages}</dd>
              </div>
              <div>
                <dt>Render resolution</dt>
                <dd>{data.limits.render_dpi} DPI</dd>
              </div>
              <div>
                <dt>Generation timeout</dt>
                <dd>{data.limits.generation_timeout_seconds}s</dd>
              </div>
            </dl>
          </section>
        </div>

        <aside className="columns__side">
          <section className="panel" aria-labelledby="storage-heading">
            <h2 id="storage-heading">Disk usage</h2>
            <dl className="facts">
              <div>
                <dt>Total</dt>
                <dd>{formatBytes(data.storage.total_bytes ?? 0)}</dd>
              </div>
              <div>
                <dt>Profiles</dt>
                <dd>{formatBytes(data.storage.profiles_bytes ?? 0)}</dd>
              </div>
              <div>
                <dt>Documents</dt>
                <dd>{formatBytes(data.storage.documents_bytes ?? 0)}</dd>
              </div>
              <div>
                <dt>OCR model cache</dt>
                <dd>{formatBytes(data.storage.models_bytes ?? 0)}</dd>
              </div>
              <div>
                <dt>Free disk</dt>
                <dd>{formatBytes(data.storage.free_bytes ?? 0)}</dd>
              </div>
            </dl>
          </section>

          <section className="panel" aria-labelledby="ocr-heading">
            <h2 id="ocr-heading">Handwriting OCR</h2>
            <p>
              <StatusBadge
                status={data.ocr.available ? "ready" : "untrained"}
                label={data.ocr.available ? "Available" : "Manual mode"}
              />
            </p>
            <p className="muted small">
              {String(
                data.ocr.detail ??
                  "TrOCR runs locally when installed. Without it, every line is transcribed by you in review.",
              )}
            </p>
            <dl className="facts">
              <div>
                <dt>Engine</dt>
                <dd>{titleCase(String(data.ocr.engine ?? "none"))}</dd>
              </div>
              {data.ocr.model ? (
                <div>
                  <dt>Model</dt>
                  <dd className="mono">{String(data.ocr.model)}</dd>
                </div>
              ) : null}
            </dl>
          </section>

          <section className="panel panel--danger" aria-labelledby="danger-heading">
            <h2 id="danger-heading">Danger zone</h2>
            <p className="muted small">
              Deleting data cannot be undone. The optional OCR model cache is kept so you do not
              have to download it again.
            </p>
            <div className="danger-actions">
              <button
                type="button"
                className="button button--danger-ghost"
                onClick={() => setConfirmClear(true)}
              >
                Delete all generated documents
              </button>
              <button
                type="button"
                className="button button--danger"
                onClick={() => setConfirmPurge(true)}
              >
                Erase all InkClone data
              </button>
            </div>
          </section>
        </aside>
      </div>

      <footer className="disclosure">
        <strong>Use responsibly.</strong> {data.disclosure}
      </footer>

      <ConfirmDialog
        open={confirmClear}
        title="Delete every generated document?"
        description="All generated SVGs, PDFs and previews are removed. Handwriting profiles and scans are kept."
        confirmLabel="Delete documents"
        danger
        busy={busy === "clear"}
        onCancel={() => setConfirmClear(false)}
        onConfirm={() => {
          setBusy("clear");
          setError(null);
          api
            .clearGeneratedDocuments()
            .then((result) => {
              setConfirmClear(false);
              setNotice(`Deleted ${result.deleted} generated document(s).`);
              loaded.reload();
            })
            .catch((caught: unknown) => {
              setError(caught instanceof ApiError ? caught.message : "Could not clear documents.");
            })
            .finally(() => setBusy(null));
        }}
      />

      <ConfirmDialog
        open={confirmPurge}
        title="Erase all local InkClone data?"
        description="Profiles, scanned pages, learned samples, generated documents, jobs and settings are deleted. The OCR model cache stays."
        confirmLabel="Erase everything"
        danger
        busy={busy === "purge"}
        onCancel={() => {
          setConfirmPurge(false);
          setPurgeText("");
        }}
        onConfirm={() => {
          if (purgeText !== "DELETE") {
            setError('Type DELETE exactly to confirm.');
            return;
          }
          setBusy("purge");
          setError(null);
          api
            .purgeAllData()
            .then(() => {
              setConfirmPurge(false);
              setPurgeText("");
              setNotice("All local InkClone data was erased.");
              loaded.reload();
            })
            .catch((caught: unknown) => {
              setError(caught instanceof ApiError ? caught.message : "Could not erase data.");
            })
            .finally(() => setBusy(null));
        }}
      >
        <label className="field">
          <span>
            Type <code>DELETE</code> to confirm
          </span>
          <input
            value={purgeText}
            onChange={(event) => setPurgeText(event.target.value)}
            autoComplete="off"
          />
        </label>
      </ConfirmDialog>
    </div>
  );
}
