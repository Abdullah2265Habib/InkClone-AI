import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { DocumentCard } from "../components/DocumentCard";
import { ProfileCard } from "../components/ProfileCard";
import {
  EmptyState,
  Loading,
  Notice,
  PageHeader,
  StatCard,
  StatusBadge,
} from "../components/ui";
import { useAsync } from "../hooks/useJob";
import { api, ApiError } from "../services/api";
import { formatBytes, formatPercent } from "../services/format";

export function DashboardPage() {
  const navigate = useNavigate();
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const overview = useAsync(
    async () => {
      const [health, profiles, documents, jobs] = await Promise.all([
        api.health(),
        api.listProfiles(),
        api.listDocuments(),
        api.listJobs({ active: true }),
      ]);
      return { health, profiles: profiles.profiles, documents: documents.documents, jobs: jobs.jobs };
    },
    [],
  );

  const createProfile = async () => {
    if (!name.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const profile = await api.createProfile(name.trim());
      navigate(`/profiles/${profile.id}`);
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : "Could not create the profile.");
    } finally {
      setBusy(false);
    }
  };

  if (overview.loading && !overview.data) return <Loading />;

  if (overview.error && !overview.data) {
    return (
      <Notice tone="danger" title="The local server is not responding">
        {overview.error} Start the backend with{" "}
        <code>uvicorn app.main:app --reload</code> from the <code>backend</code> folder.
      </Notice>
    );
  }

  const data = overview.data;
  if (!data) return null;

  const { health, profiles, documents, jobs } = data;
  const ready = profiles.filter((profile) => profile.status === "ready");
  const learnedPages = profiles.reduce((total, profile) => total + profile.page_count, 0);
  const averageCoverage =
    ready.length > 0
      ? ready.reduce((total, profile) => total + profile.coverage_percent, 0) / ready.length
      : 0;

  return (
    <div className="page">
      <PageHeader
        eyebrow="Local-first handwriting"
        title="Your handwriting studio"
        description="Teach InkClone how you write from scanned pages, then set typed text in your own hand. Every profile, page and export stays on this computer."
        actions={
          <button type="button" className="button button--primary" onClick={() => setCreating(true)}>
            New profile
          </button>
        }
      />

      {jobs.length > 0 && (
        <Notice tone="info" title="Background work in progress">
          {jobs.map((job) => (
            <span key={job.id} className="inline-job">
              <StatusBadge status={job.status} /> {job.kind} · {job.stage} ·{" "}
              {Math.round(job.progress * 100)}%
            </span>
          ))}
        </Notice>
      )}

      <section className="stats" aria-label="Overview">
        <StatCard label="Profiles" value={profiles.length} hint={`${ready.length} ready to write`} />
        <StatCard label="Pages learned" value={learnedPages} hint="scanned pages analysed" />
        <StatCard
          label="Average coverage"
          value={formatPercent(averageCoverage)}
          hint="observed characters"
          accent
        />
        <StatCard
          label="Local storage"
          value={formatBytes(health.storage.total_bytes ?? 0)}
          hint={`${formatBytes(health.storage.free_bytes ?? 0)} free on disk`}
        />
      </section>

      <Notice
        tone={health.ocr.available ? "success" : "info"}
        title={
          health.ocr.available
            ? "Handwriting OCR is available locally"
            : "Automatic OCR is not installed"
        }
      >
        {health.ocr.available
          ? "Scanned lines are transcribed by a local TrOCR model. Always check the draft labels in review — OCR is a starting point, not the source of truth."
          : "You can still build a profile: upload scans, then type the text for each detected line in the review step. Nothing is sent to a cloud service."}
      </Notice>

      {creating && (
        <section className="panel panel--form" aria-label="Create a profile">
          <div className="panel__head">
            <div>
              <h2>New handwriting profile</h2>
              <p className="muted">
                A profile groups the scanned PDFs of one person&apos;s handwriting.
              </p>
            </div>
            <button type="button" className="icon-button" onClick={() => setCreating(false)}>
              ×
            </button>
          </div>
          <form
            className="inline-form"
            onSubmit={(event) => {
              event.preventDefault();
              void createProfile();
            }}
          >
            <label className="field field--grow">
              <span>Profile name</span>
              <input
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="e.g. Abdullah — lecture notes"
                maxLength={120}
                autoFocus
              />
            </label>
            <button type="submit" className="button button--primary" disabled={busy || !name.trim()}>
              {busy ? "Creating…" : "Create profile"}
            </button>
          </form>
          {error && <p className="form-error">{error}</p>}
        </section>
      )}

      <section className="section" aria-labelledby="profiles-heading">
        <div className="section__head">
          <h2 id="profiles-heading">Handwriting profiles</h2>
          {profiles.length > 0 && (
            <Link className="text-link" to="/settings">
              Storage settings
            </Link>
          )}
        </div>
        {profiles.length === 0 ? (
          <EmptyState
            title="No handwriting profiles yet"
            description="Create a profile, upload a few scanned pages of your handwriting, and review the detected lines. InkClone learns letter shapes from what you actually wrote."
            action={
              <button type="button" className="button button--primary" onClick={() => setCreating(true)}>
                Create your first profile
              </button>
            }
          />
        ) : (
          <div className="grid grid--cards">
            {profiles.map((profile) => (
              <ProfileCard key={profile.id} profile={profile} />
            ))}
          </div>
        )}
      </section>

      <section className="section" aria-labelledby="documents-heading">
        <div className="section__head">
          <h2 id="documents-heading">Recent documents</h2>
          <Link className="text-link" to="/documents">
            View all documents
          </Link>
        </div>
        {documents.length === 0 ? (
          <EmptyState
            title="Nothing generated yet"
            description="Once a profile is ready, open Generate, paste the text you need, and InkClone will set it in your handwriting as SVG and PDF."
            action={
              ready.length > 0 ? (
                <Link className="button button--primary" to="/generate">
                  Write something
                </Link>
              ) : undefined
            }
          />
        ) : (
          <div className="grid grid--cards">
            {documents.slice(0, 3).map((document) => (
              <DocumentCard key={document.id} document={document} />
            ))}
          </div>
        )}
      </section>

      <footer className="disclosure">
        <strong>Use responsibly.</strong> {health.disclosure}
      </footer>
    </div>
  );
}
