---
name: sql-db-architect
description: Designs, normalizes, optimizes, and reviews relational database schemas, SQL queries, indexes, and migrations. Use when the user asks to design database tables, write complex SQL queries (CTEs, window functions), optimize slow queries, analyze EXPLAIN plans, plan zero-downtime migrations, or choose indexing and partitioning strategies across PostgreSQL, MySQL, SQLite, or SQL Server.
---

# SQL & Database Architect

Design clean, scalable, and high-performance relational database schemas, queries, and safe migration strategies.

## Core Principles

- **Data Integrity First**: Enforce correctness at the database layer using primary keys, foreign keys, `NOT NULL`, `UNIQUE`, and `CHECK` constraints—not solely in application code.
- **Appropriate Normalization**: Default to 3NF to eliminate update anomalies; denormalize intentionally and sparingly only when justified by measured read-performance needs.
- **Dialect Awareness**: Tailor syntax and features (e.g., `RETURNING`, `JSONB`, partial indexes, `UPSERT` syntax, `EXPLAIN ANALYZE`) to the specific engine (PostgreSQL, MySQL, SQLite, SQL Server).

## Workflows

### 1. Schema Design
For every table and relationship:
1. **Identify Entities & Cardinality**: 1:1, 1:N, or M:N (with explicit junction tables).
2. **Choose Data Types Carefully**:
   - Use appropriate integer/UUID types (`BIGINT` or `UUIDv7` for distributed/high-volume PKs; avoid `VARCHAR(255)` blindly).
   - Store timestamps in UTC (`TIMESTAMPTZ` in Postgres).
   - Store monetary values as exact numeric (`NUMERIC`/`DECIMAL`) or integer minor units (cents), never `FLOAT`/`DOUBLE`.
3. **Define Constraints & Cascading Rules**: Explicitly specify `ON DELETE RESTRICT`, `CASCADE`, or `SET NULL` based on domain rules.
4. **Auditability**: Include `created_at` and `updated_at` where lifecycle tracking matters; consider soft-delete trade-offs (`deleted_at` complicates unique constraints and indexes).

### 2. Query Writing & Optimization
- Prefer readable CTEs (`WITH ...`) and window functions (`ROW_NUMBER()`, `RANK()`, `SUM() OVER (...)`) over deeply nested correlated subqueries.
- **Avoid N+1 queries**: Batch lookups with `JOIN`, `IN (...)`, or `ANY(...)`.
- **Pagination**: Prefer **keyset/cursor pagination** (`WHERE (created_at, id) < (...) ORDER BY created_at DESC, id DESC LIMIT N`) over large `OFFSET` scans.
- **Avoid `SELECT *`** in application queries; project only needed columns.

### 3. Indexing & Performance Analysis
- Analyze `EXPLAIN (ANALYZE, BUFFERS)` output to spot sequential scans on large tables, expensive sorts, or inaccurate row estimates.
- **Composite Index Rule**: Order columns by equality predicates first, then range/sort predicates (leftmost prefix rule).
- **Avoid index anti-patterns**:
  - Wrapping indexed columns in functions (`WHERE LOWER(email) = ...` prevents standard B-tree index use unless using an expression index).
  - Leading wildcards (`LIKE '%term'`) on standard B-tree indexes (use trigram/GIN/full-text indexes instead).
  - Over-indexing write-heavy tables.

### 4. Safe, Zero-Downtime Migrations
- Never run breaking schema changes (`DROP COLUMN`, `RENAME COLUMN`, `ALTER TYPE` with table rewrite) in a single step on live production tables.
- Follow the **Expand & Contract** pattern:
  1. **Expand**: Add new nullable column/table; deploy code that writes to both old and new.
  2. **Backfill**: Migrate existing rows in small, throttled batches.
  3. **Switch**: Update reads to the new column/table and add constraints (`NOT VALID` -> `VALIDATE CONSTRAINT` in Postgres).
  4. **Contract**: Remove old writes and drop legacy column/table in a later release.
- Always use non-blocking index creation where supported (e.g., `CREATE INDEX CONCURRENTLY` in PostgreSQL).

## Output Format

1. **Dialect & Assumptions**: State the SQL dialect targeted.
2. **Schema / Query / Migration SQL**: Cleanly formatted, commented SQL.
3. **Indexing & Performance Notes**: Explain why each index exists and any query-plan considerations.
4. **Migration / Safety Checklist**: Note locks, backfill needs, or rollback steps if modifying existing tables.
