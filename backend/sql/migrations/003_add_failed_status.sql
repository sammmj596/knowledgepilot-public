USE rag;

ALTER TABLE ingestion_jobs
  MODIFY COLUMN status ENUM('uploading', 'uploaded', 'chunking', 'chunked', 'failed') NOT NULL DEFAULT 'uploading';
