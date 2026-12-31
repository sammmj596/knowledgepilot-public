import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import type { IngestionJob, UploadJobResult, VectorizeJobResult } from "./api";
import { listIngestionJobs, uploadDocument, vectorizeJob } from "./api";

const PENDING_TIMEOUT_MS = 5 * 60 * 1000;
type PendingJob = { submittedAt: number; updatedAt?: string | null; error?: string | null };

const ACCEPT = ".txt,.md,.markdown,.csv,.json,.html,.htm,.pdf,.docx,.log,.rst";

function formatBytes(size: number): string {
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MB`;
}

export function DocumentUpload() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [source, setSource] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [vectorizingId, setVectorizingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploadResult, setUploadResult] = useState<UploadJobResult | null>(null);
  const [vectorizeResult, setVectorizeResult] = useState<VectorizeJobResult | null>(null);
  const [jobs, setJobs] = useState<IngestionJob[]>([]);
  // The API returns queued while the DB remains uploaded until a worker starts.
  // Retain the previous revision so an old error doesn't end a new attempt.
  const [pending, setPending] = useState<Record<string, PendingJob>>({});
  const [timedOut, setTimedOut] = useState<Record<string, boolean>>({});

  const refreshJobs = useCallback(async () => {
    try {
      const rows = await listIngestionJobs();
      setJobs(rows);
    } catch {
      // keep silent; upload errors surface separately
    }
  }, []);

  useEffect(() => {
    void refreshJobs();
  }, [refreshJobs]);

  useEffect(() => {
    const ids = Object.keys(pending);
    const done = ids.filter((id) => {
      const job = jobs.find((j) => j.id === id);
      const attempt = pending[id];
      const failed = job?.status === "failed" || (
        job?.status === "uploaded" && Boolean(job.error_message) &&
        (job.updated_at !== attempt.updatedAt || job.error_message !== attempt.error)
      );
      return job?.status === "chunked" || failed ||
        Date.now() - attempt.submittedAt > PENDING_TIMEOUT_MS;
    });
    if (done.length > 0) {
      setTimedOut((prev) => {
        const next = { ...prev };
        done.forEach((id) => {
          const job = jobs.find((j) => j.id === id);
          const attempt = pending[id];
          const newFailure = job?.status === "uploaded" && job.error_message &&
            (job.updated_at !== attempt.updatedAt || job.error_message !== attempt.error);
          if (Date.now() - attempt.submittedAt > PENDING_TIMEOUT_MS &&
              job?.status !== "chunked" && job?.status !== "failed" && !newFailure) {
            next[id] = true;
          }
        });
        return next;
      });
      setPending((prev) => {
        const next = { ...prev };
        done.forEach((id) => delete next[id]);
        return next;
      });
      return;
    }
    const hasActiveJob = jobs.some(
      (job) => job.status === "queued" || job.status === "chunking"
    );
    if (ids.length === 0 && !hasActiveJob) return;

    const interval = setInterval(() => {
      void refreshJobs();
    }, 2000);
    return () => clearInterval(interval);
  }, [pending, jobs, refreshJobs]);

  function pickFile(next: File | null) {
    setFile(next);
    setError(null);
    setUploadResult(null);
    setVectorizeResult(null);
    if (next && !source.trim()) {
      setSource(next.name);
    }
  }

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    pickFile(e.target.files?.[0] ?? null);
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    setDragOver(false);
    pickFile(e.dataTransfer.files?.[0] ?? null);
  }

  async function handleUpload(e: FormEvent) {
    e.preventDefault();
    if (!file || uploading) return;
    setError(null);
    setUploadResult(null);
    setVectorizeResult(null);
    setUploading(true);
    try {
      const data = await uploadDocument(file, {
        source: source.trim() || undefined,
      });
      setUploadResult(data);
      setFile(null);
      if (inputRef.current) {
        inputRef.current.value = "";
      }
      await refreshJobs();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setUploading(false);
    }
  }

  async function handleVectorize(jobId: string) {
    setError(null);
    setVectorizeResult(null);
    setVectorizingId(jobId);
    try {
      const data = await vectorizeJob(jobId);
      setVectorizeResult(data);
      const previous = jobs.find((job) => job.id === jobId);
      setPending((prev) => ({ ...prev, [jobId]: {
        submittedAt: Date.now(), updatedAt: previous?.updated_at, error: previous?.error_message,
      } }));
      setTimedOut((prev) => ({ ...prev, [jobId]: false }));
      setUploadResult((prev) =>
        prev?.job_id === jobId ? { ...prev, status: data.status } : prev
      );
      await refreshJobs();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Indexing failed");
    } finally {
      setVectorizingId(null);
    }
  }

  function jobStatus(job: IngestionJob): string {
    if (pending[job.id] && job.status === "uploaded") return "queued";
    if (timedOut[job.id] && job.status === "uploaded") return "unconfirmed";
    if (job.status === "uploaded" && job.error_message) return "failed";
    return job.status;
  }

  const uploadedJob = jobs.find((job) => job.id === uploadResult?.job_id);
  const uploadStatus = uploadedJob ? jobStatus(uploadedJob) : uploadResult?.status;
  const indexedJob = jobs.find((job) => job.id === vectorizeResult?.job_id);
  const indexStatus = indexedJob ? jobStatus(indexedJob) : vectorizeResult?.status;
  const indexTimedOut = vectorizeResult && timedOut[vectorizeResult.job_id] &&
    indexStatus !== "chunked" && indexStatus !== "failed";
  const indexTitle = indexStatus === "chunked" ? "Indexing complete"
    : indexStatus === "failed" ? "Indexing attempt failed"
    : indexTimedOut ? "Indexing status unconfirmed"
    : indexStatus === "chunking" ? "Indexing document…" : "Queued for indexing";

  return (
    <section className="upload-page" aria-label="Documents">
      <div className="panel">
        <div className="panel-head">
          <h2 className="panel-title">Documents</h2>
          <p className="panel-desc">
            Step 1: upload a file. Step 2: click “Index document” to extract text, chunk it, and add it to the search index.
          </p>
        </div>

        <form className="upload-form" onSubmit={(e) => void handleUpload(e)}>
          <div
            className={`dropzone${dragOver ? " dropzone-active" : ""}${file ? " dropzone-has-file" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
          >
            <input
              ref={inputRef}
              type="file"
              accept={ACCEPT}
              className="file-input"
              onChange={handleFileChange}
            />
            {file ? (
              <div className="file-summary">
                <span className="file-icon" aria-hidden>
                  📄
                </span>
                <div>
                  <div className="file-name">{file.name}</div>
                  <div className="file-meta">{formatBytes(file.size)}</div>
                </div>
              </div>
            ) : (
              <div className="dropzone-placeholder">
                <span className="file-icon" aria-hidden>
                  ⬆
                </span>
                <p>Click to choose a file, or drag it here</p>
                <p className="dropzone-hint">PDF · DOCX · TXT · MD · HTML …</p>
              </div>
            )}
          </div>

          <label className="field">
            <span className="field-label">Source label (optional)</span>
            <input
              className="field-input"
              value={source}
              onChange={(e) => setSource(e.target.value)}
              placeholder="Defaults to the file name"
              disabled={uploading}
            />
          </label>

          {error && <div className="banner-error">{error}</div>}

          {uploadResult && (
            <div className="result-card" role="status">
              <div className="result-title">File uploaded</div>
              <dl className="result-list">
                <div>
                  <dt>Job ID</dt>
                  <dd>{uploadResult.job_id}</dd>
                </div>
                <div>
                  <dt>Status</dt>
                  <dd>{uploadStatus}</dd>
                </div>
                <div>
                  <dt>Stored at</dt>
                  <dd>{uploadResult.file_path || "—"}</dd>
                </div>
              </dl>
              <button
                type="button"
                className="send send-inline"
                disabled={
                  vectorizingId === uploadResult.job_id ||
                  (uploadStatus !== "uploaded" && uploadStatus !== "failed")
                }
                onClick={() => void handleVectorize(uploadResult.job_id)}
              >
                {vectorizingId === uploadResult.job_id ? "Indexing…" : "Index document"}
              </button>
            </div>
          )}

          {vectorizeResult && (
            <div className={`result-card result-card-${indexStatus === "chunked" ? "success" : indexStatus === "failed" ? "error" : "pending"}`} role="status">
              <div className="result-title">{indexTitle}</div>
              <dl className="result-list">
                <div>
                  <dt>Job ID</dt>
                  <dd>{vectorizeResult.job_id}</dd>
                </div>
                <div>
                  <dt>Status</dt>
                  <dd>{indexTimedOut ? "unconfirmed" : indexStatus}</dd>
                </div>
                <div>
                  <dt>Chunks</dt>
                  <dd>{indexStatus === "chunked" ? (indexedJob?.chunk_count ?? vectorizeResult.chunks_indexed ?? "—") : "—"}</dd>
                </div>
              </dl>
              {indexStatus === "failed" && indexedJob?.error_message && (
                <p className="job-error">{indexedJob.error_message}</p>
              )}
              {indexTimedOut && <p>Taking longer than expected. Completion has not been confirmed; the job may still run.</p>}
            </div>
          )}

          <div className="upload-actions">
            <button
              type="button"
              className="btn-secondary"
              disabled={uploading || !file}
              onClick={() => {
                pickFile(null);
                if (inputRef.current) inputRef.current.value = "";
              }}
            >
              Clear
            </button>
            <button type="submit" className="send" disabled={uploading || !file}>
              {uploading ? "Uploading…" : "Upload file"}
            </button>
          </div>
        </form>

        {jobs.length > 0 && (
          <div className="job-list">
            <h3 className="job-list-title">Recent jobs</h3>
            <ul className="job-items">
              {jobs.map((job) => (
                <li key={job.id} className="job-item">
                  <div className="job-item-main">
                    <span className="job-source">{job.source || job.file_path || job.id}</span>
                    <span className={`job-status job-status-${jobStatus(job)}`}>
                      {jobStatus(job)}
                    </span>
                  </div>
                  <div className="job-item-meta">
                    {job.file_path && <span>{job.file_path}</span>}
                    {job.status === "chunked" && <span>{job.chunk_count} chunks</span>}
                    {job.error_message && !pending[job.id] && <span className="job-error">{job.error_message}</span>}
                    {job.metadata?.extraction_warnings?.map((warning) => (
                      <span key={warning} className="job-warning">
                        {warning}
                      </span>
                    ))}
                  </div>
                  {job.status === "uploaded" && job.file_path && !pending[job.id] && (
                    <button
                      type="button"
                      className="btn-secondary btn-small"
                      disabled={vectorizingId === job.id}
                      onClick={() => void handleVectorize(job.id)}
                    >
                      {vectorizingId === job.id ? "Indexing…" : "Index document"}
                    </button>
                  )}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </section>
  );
}
