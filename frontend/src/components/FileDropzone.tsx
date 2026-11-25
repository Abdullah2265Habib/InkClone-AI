import { useRef, useState } from "react";

import { formatBytes } from "../services/format";

const PDF = "application/pdf";

export function FileDropzone({
  onUpload,
  disabled = false,
  hint,
  multiple = true,
  title = "Drop scanned PDFs here",
  subtitle = "or click to browse · one file per handwriting sample set",
}: {
  onUpload: (files: File[]) => Promise<void>;
  disabled?: boolean;
  hint?: string;
  multiple?: boolean;
  title?: string;
  subtitle?: string;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const addFiles = (incoming: FileList | null) => {
    if (!incoming) return;
    const next = Array.from(incoming);
    if (!multiple) {
      next.splice(1);
    }
    const rejected = next.filter(
      (file) => file.type !== PDF && !file.name.toLowerCase().endsWith(".pdf"),
    );
    setError(
      rejected.length
        ? `${rejected.map((file) => file.name).join(", ")} is not a PDF. Only scanned PDFs are accepted.`
        : null,
    );
    setFiles((current) => [...current, ...next.filter((file) => !rejected.includes(file))]);
  };

  const upload = async () => {
    if (!files.length || busy) return;
    setBusy(true);
    setError(null);
    try {
      await onUpload(files);
      setFiles([]);
      if (inputRef.current) inputRef.current.value = "";
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The upload failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="dropzone">
      <div
        className={`dropzone__area ${dragging ? "dropzone__area--active" : ""} ${
          disabled ? "is-disabled" : ""
        }`}
        onDragOver={(event) => {
          event.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          if (!disabled) addFiles(event.dataTransfer.files);
        }}
        onClick={() => !disabled && inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            inputRef.current?.click();
          }
        }}
        aria-disabled={disabled}
      >
        <input
          ref={inputRef}
          type="file"
          accept="application/pdf,.pdf"
          multiple={multiple}
          hidden
          onChange={(event) => addFiles(event.target.files)}
          disabled={disabled}
        />
        <strong>{title}</strong>
        <span>{subtitle}</span>
        {hint && <span className="dropzone__hint">{hint}</span>}
      </div>

      {files.length > 0 && (
        <ul className="dropzone__list">
          {files.map((file, index) => (
            <li key={`${file.name}-${index}`}>
              <span className="dropzone__file">{file.name}</span>
              <span className="dropzone__size">{formatBytes(file.size)}</span>
              <button
                type="button"
                className="icon-button"
                aria-label={`Remove ${file.name}`}
                onClick={() => setFiles((current) => current.filter((_, i) => i !== index))}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      )}

      {error && <p className="form-error">{error}</p>}

      <div className="dropzone__actions">
        <button
          type="button"
          className="button button--primary"
          onClick={upload}
          disabled={!files.length || busy || disabled}
        >
          {busy ? "Uploading…" : `Upload ${files.length || ""} PDF${files.length === 1 ? "" : "s"}`}
        </button>
      </div>
    </div>
  );
}
