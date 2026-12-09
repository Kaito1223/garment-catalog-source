BEGIN;
SET LOCAL search_path = catalog_review_private, pg_catalog, pg_temp;

CREATE TABLE schema_state (
    version integer PRIMARY KEY CHECK (version = 1),
    store_id uuid NOT NULL DEFAULT gen_random_uuid()
);
INSERT INTO schema_state(version) VALUES (1);

CREATE TABLE source (
    id bigint GENERATED ALWAYS AS IDENTITY (MAXVALUE 1024) PRIMARY KEY,
    rgb text COLLATE "C" NOT NULL UNIQUE CHECK (rgb ~ '^[0-9a-f]{64}$'),
    width integer NOT NULL CHECK (width BETWEEN 1 AND 8192),
    height integer NOT NULL CHECK (height BETWEEN 1 AND 8192),
    CHECK (width * height <= 8000000)
);
CREATE TABLE source_raw (
    raw text COLLATE "C" PRIMARY KEY CHECK (raw ~ '^[0-9a-f]{64}$'),
    source_id bigint NOT NULL REFERENCES source(id),
    slot integer GENERATED ALWAYS AS IDENTITY (MAXVALUE 4096) UNIQUE
);
CREATE TABLE review_case (
    id bigint GENERATED ALWAYS AS IDENTITY (MAXVALUE 1024) PRIMARY KEY,
    source_id bigint NOT NULL REFERENCES source(id),
    revision bigint NOT NULL DEFAULT 0 CHECK (revision >= 0),
    merged_into bigint REFERENCES review_case(id),
    closed_at text COLLATE "C"
);
CREATE INDEX case_source ON review_case(source_id);
CREATE TABLE suggestion (
    id bigint GENERATED ALWAYS AS IDENTITY (MAXVALUE 1024) PRIMARY KEY,
    case_id bigint NOT NULL REFERENCES review_case(id),
    raw text NOT NULL REFERENCES source_raw(raw),
    x1 integer NOT NULL, y1 integer NOT NULL, x2 integer NOT NULL, y2 integer NOT NULL,
    crop bytea NOT NULL CHECK (octet_length(crop) <= 8388608),
    digest text NOT NULL,
    catalog_id text COLLATE "C" NOT NULL CHECK (char_length(catalog_id) <= 96),
    explanation text NOT NULL CHECK (char_length(explanation) <= 2000),
    consent smallint NOT NULL CHECK (consent = 1),
    status text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
    proposed_name text COLLATE "C" CHECK (char_length(proposed_name) <= 120),
    CHECK (0 <= x1 AND x1 < x2 AND x2 <= 8192 AND 0 <= y1 AND y1 < y2 AND y2 <= 8192),
    CHECK ((proposed_name IS NULL AND left(catalog_id, 10) <> ':proposal:') OR
           (proposed_name IS NOT NULL AND left(catalog_id, 10) = ':proposal:' AND status <> 'approved')),
    CHECK ((left(catalog_id, 8) = ':closed:' AND status = 'rejected' AND digest = '' AND octet_length(crop) = 0) OR
           (left(catalog_id, 8) <> ':closed:' AND digest ~ '^[0-9a-f]{64}$' AND octet_length(crop) > 0)),
    UNIQUE (case_id, x1, y1, x2, y2, catalog_id)
);
CREATE UNIQUE INDEX one_approval ON suggestion(case_id) WHERE status = 'approved';
CREATE TABLE event (
    id bigint GENERATED ALWAYS AS IDENTITY (MAXVALUE 16384) PRIMARY KEY,
    case_id bigint NOT NULL REFERENCES review_case(id),
    revision bigint NOT NULL CHECK (revision >= 0),
    action text NOT NULL CHECK (action IN ('submitted', 'approved', 'rejected', 'approval_reopened',
                                          'merged_into', 'merged_from', 'withdrawn', 'retention_purged')),
    suggestion_id bigint REFERENCES suggestion(id),
    related_case_id bigint REFERENCES review_case(id),
    actor text CHECK (char_length(actor) <= 96),
    explanation text NOT NULL CHECK (char_length(explanation) <= 2000),
    at_utc text COLLATE "C" NOT NULL DEFAULT to_char(statement_timestamp() AT TIME ZONE 'UTC',
                                                      'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"')
);
CREATE INDEX case_events ON event(case_id, id);
CREATE INDEX event_suggestion ON event(suggestion_id);
CREATE TABLE export_version (
    version text COLLATE "C" PRIMARY KEY CHECK (char_length(version) BETWEEN 1 AND 96),
    manifest text NOT NULL CHECK (manifest ~ '^[0-9a-f]{64}$'),
    actor text NOT NULL CHECK (char_length(actor) <= 96),
    at_utc text NOT NULL DEFAULT to_char(statement_timestamp() AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"'),
    slot integer GENERATED ALWAYS AS IDENTITY (MAXVALUE 256) UNIQUE
);
CREATE UNIQUE INDEX export_version_folded ON export_version(lower(version));
CREATE TABLE export_row (
    version text COLLATE "C" NOT NULL REFERENCES export_version(version),
    case_id bigint NOT NULL REFERENCES review_case(id),
    revision bigint NOT NULL CHECK (revision > 0),
    suggestion_id bigint NOT NULL REFERENCES suggestion(id),
    source_group text NOT NULL CHECK (char_length(source_group) <= 96),
    PRIMARY KEY (version, case_id)
);
CREATE INDEX export_suggestion ON export_row(suggestion_id);
CREATE INDEX export_row_folded ON export_row(lower(version));

REVOKE ALL ON ALL TABLES IN SCHEMA catalog_review_private FROM PUBLIC;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA catalog_review_private FROM PUBLIC;
DO $$
DECLARE api_role text;
BEGIN
    FOR api_role IN SELECT rolname FROM pg_roles WHERE rolname IN ('anon', 'authenticated', 'service_role') LOOP
        EXECUTE format('REVOKE ALL ON SCHEMA catalog_review_private FROM %I', api_role);
        EXECUTE format('REVOKE ALL ON ALL TABLES IN SCHEMA catalog_review_private FROM %I', api_role);
        EXECUTE format('REVOKE ALL ON ALL SEQUENCES IN SCHEMA catalog_review_private FROM %I', api_role);
    END LOOP;
END $$;
GRANT USAGE ON SCHEMA catalog_review_private TO catalog_review_app, catalog_review_operator;
GRANT SELECT ON schema_state, source, source_raw, review_case, suggestion, event TO catalog_review_app;
GRANT INSERT ON source, source_raw, review_case, suggestion, event TO catalog_review_app;
GRANT UPDATE (revision, merged_into) ON review_case TO catalog_review_app;
GRANT UPDATE (case_id, status) ON suggestion TO catalog_review_app;
GRANT SELECT ON schema_state, source, source_raw, review_case, suggestion, event, export_version, export_row
    TO catalog_review_operator;
GRANT INSERT ON event, export_version, export_row TO catalog_review_operator;
GRANT UPDATE (revision, closed_at) ON review_case TO catalog_review_operator;
GRANT UPDATE (crop, digest, explanation, proposed_name, catalog_id, status) ON suggestion TO catalog_review_operator;
GRANT UPDATE (explanation) ON event TO catalog_review_operator;
GRANT UPDATE (source_group) ON export_row TO catalog_review_operator;
COMMIT;
