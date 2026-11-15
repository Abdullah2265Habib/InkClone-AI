import { useJob } from "../hooks/useJob";
import type { Job } from "../types/api";
import { Notice, ProgressBar, StatusBadge } from "./ui";

export function JobProgress({
  jobId,
  title,
  onFinished,
}: {
  jobId: string | null;
  title: string;
  onFinished?: (job: Job) => void;
}) {
  const { job, error } = useJob(jobId, { onFinished });

  if (!jobId) return null;
  if (error) {
    return (
      <Notice tone="danger" title="Job status unavailable">
        {error}
      </Notice>
    );
  }
  if (!job) {
    return (
      <div className="job">
        <ProgressBar value={0.01} label={title} stage="Contacting local server" />
      </div>
    );
  }

  return (
    <div className="job">
      <div className="job__head">
        <span className="job__title">{title}</span>
        <StatusBadge status={job.status} />
      </div>
      <ProgressBar value={job.progress} stage={job.stage} />
      {job.error && (
        <Notice tone="danger" title="The job stopped">
          {job.error}
        </Notice>
      )}
    </div>
  );
}
