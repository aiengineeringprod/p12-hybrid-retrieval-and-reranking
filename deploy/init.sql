-- Runs once when the database volume is first created.
-- Tables, the HNSW and GIN indexes, the vector(384) column and the generated tsvector
-- are created by the API at startup (app/db.py).
CREATE EXTENSION IF NOT EXISTS vector;
