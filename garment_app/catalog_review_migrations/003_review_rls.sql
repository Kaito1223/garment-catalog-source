BEGIN;
SET LOCAL search_path = catalog_review_private, pg_catalog, pg_temp;

ALTER TABLE schema_state ENABLE ROW LEVEL SECURITY;
ALTER TABLE source ENABLE ROW LEVEL SECURITY;
ALTER TABLE source_raw ENABLE ROW LEVEL SECURITY;
ALTER TABLE review_case ENABLE ROW LEVEL SECURITY;
ALTER TABLE suggestion ENABLE ROW LEVEL SECURITY;
ALTER TABLE event ENABLE ROW LEVEL SECURITY;
ALTER TABLE export_version ENABLE ROW LEVEL SECURITY;
ALTER TABLE export_row ENABLE ROW LEVEL SECURITY;

-- Policies scope table operations; migration 002 still controls column grants.
CREATE POLICY review_select ON schema_state FOR SELECT TO catalog_review_app, catalog_review_operator USING (true);
CREATE POLICY review_select ON source FOR SELECT TO catalog_review_app, catalog_review_operator USING (true);
CREATE POLICY review_select ON source_raw FOR SELECT TO catalog_review_app, catalog_review_operator USING (true);
CREATE POLICY review_select ON review_case FOR SELECT TO catalog_review_app, catalog_review_operator USING (true);
CREATE POLICY review_select ON suggestion FOR SELECT TO catalog_review_app, catalog_review_operator USING (true);
CREATE POLICY review_select ON event FOR SELECT TO catalog_review_app, catalog_review_operator USING (true);
CREATE POLICY review_select ON export_version FOR SELECT TO catalog_review_operator USING (true);
CREATE POLICY review_select ON export_row FOR SELECT TO catalog_review_operator USING (true);

CREATE POLICY review_insert ON source FOR INSERT TO catalog_review_app WITH CHECK (true);
CREATE POLICY review_insert ON source_raw FOR INSERT TO catalog_review_app WITH CHECK (true);
CREATE POLICY review_insert ON review_case FOR INSERT TO catalog_review_app WITH CHECK (true);
CREATE POLICY review_insert ON suggestion FOR INSERT TO catalog_review_app WITH CHECK (true);
CREATE POLICY review_insert ON event FOR INSERT TO catalog_review_app, catalog_review_operator WITH CHECK (true);
CREATE POLICY review_insert ON export_version FOR INSERT TO catalog_review_operator WITH CHECK (true);
CREATE POLICY review_insert ON export_row FOR INSERT TO catalog_review_operator WITH CHECK (true);

CREATE POLICY review_update ON review_case FOR UPDATE TO catalog_review_app, catalog_review_operator
    USING (true) WITH CHECK (true);
CREATE POLICY review_update ON suggestion FOR UPDATE TO catalog_review_app, catalog_review_operator
    USING (true) WITH CHECK (true);
CREATE POLICY review_update ON event FOR UPDATE TO catalog_review_operator USING (true) WITH CHECK (true);
CREATE POLICY review_update ON export_row FOR UPDATE TO catalog_review_operator USING (true) WITH CHECK (true);
COMMIT;
