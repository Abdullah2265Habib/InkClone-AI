import { Link } from "react-router-dom";

import { formatPercent, formatRelative } from "../services/format";
import type { ProfileSummary } from "../types/api";
import { ProgressBar, StatusBadge } from "./ui";

export function ProfileCard({ profile }: { profile: ProfileSummary }) {
  const ready = profile.status === "ready";
  return (
    <article className="profile-card">
      <div className="profile-card__head">
        <div>
          <h3>
            <Link to={`/profiles/${profile.id}`}>{profile.name}</Link>
          </h3>
          <p className="muted">
            {profile.page_count} page{profile.page_count === 1 ? "" : "s"} ·{" "}
            {profile.sample_count} sample{profile.sample_count === 1 ? "" : "s"} ·{" "}
            {formatRelative(profile.updated_at)}
          </p>
        </div>
        <StatusBadge status={profile.status} />
      </div>

      <ProgressBar
        value={profile.coverage_percent / 100}
        label="Character coverage"
        stage={formatPercent(profile.coverage_percent)}
        compact
      />

      <dl className="profile-card__facts">
        <div>
          <dt>Model</dt>
          <dd>
            <StatusBadge status={profile.model_status} />
          </dd>
        </div>
        <div>
          <dt>Letters</dt>
          <dd>{profile.char_sample_count}</dd>
        </div>
        <div>
          <dt>Whole words</dt>
          <dd>{profile.word_sample_count}</dd>
        </div>
      </dl>

      <div className="profile-card__actions">
        <Link className="button button--ghost" to={`/profiles/${profile.id}`}>
          {ready ? "Open profile" : "Continue setup"}
        </Link>
        {ready && (
          <Link className="button button--primary" to={`/generate?profile=${profile.id}`}>
            Write
          </Link>
        )}
      </div>
    </article>
  );
}
