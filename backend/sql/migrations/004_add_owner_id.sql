USE rag;

-- Legacy rows remain NULL and are invisible to authenticated users.
ALTER TABLE ingestion_jobs
  ADD COLUMN owner_id VARCHAR(128) CHARACTER SET ascii COLLATE ascii_bin NULL AFTER id,
  ADD INDEX idx_owner_created (owner_id, created_at);
