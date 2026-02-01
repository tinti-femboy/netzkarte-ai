-- ============================================================
-- query.sql : Normalize sending_units with grouping table
-- Grouping by tower_fid + mount_height + mount_direction
-- ============================================================

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

BEGIN TRANSACTION;

-- 1) Create grouping table (allow NULLs to avoid integrity errors)
CREATE TABLE IF NOT EXISTS sending_unit_groups (
    group_id INTEGER PRIMARY KEY AUTOINCREMENT,
    tower_fid INTEGER,
    mount_height REAL,
    mount_direction REAL,
    FOREIGN KEY (tower_fid) REFERENCES towers (fid) ON DELETE CASCADE
);

-- 2) Populate grouping table with distinct triples
INSERT INTO sending_unit_groups (tower_fid, mount_height, mount_direction)
SELECT DISTINCT tower_fid, mount_height, mount_direction
FROM sending_units;

-- 3) Index grouping table to speed lookups
CREATE INDEX IF NOT EXISTS idx_groups_tower_height_dir
    ON sending_unit_groups (tower_fid, mount_height, mount_direction);

-- 4) Add group_id column to sending_units (temporary during migration)
ALTER TABLE sending_units ADD COLUMN group_id INTEGER;

-- 5) Create supporting index on sending_units
CREATE INDEX IF NOT EXISTS idx_su_tower_height_dir
    ON sending_units (tower_fid, mount_height, mount_direction);

-- 6) Build a temporary mapping table via JOIN
CREATE TEMP TABLE temp_mapping AS
SELECT su.id AS id, g.group_id AS group_id
FROM sending_units su
JOIN sending_unit_groups g
  ON (
        su.tower_fid = g.tower_fid
    AND (su.mount_height = g.mount_height OR (su.mount_height IS NULL AND g.mount_height IS NULL))
    AND (su.mount_direction = g.mount_direction OR (su.mount_direction IS NULL AND g.mount_direction IS NULL))
  );

-- 7) Index the temp mapping for fast updates
CREATE INDEX temp_idx_mapping_id ON temp_mapping (id);

-- 8) Assign group_id to all sending_units using the temp mapping
UPDATE sending_units
SET group_id = (
    SELECT tm.group_id
    FROM temp_mapping tm
    WHERE tm.id = sending_units.id
);

-- 9) Rebuild sending_units without redundant columns
CREATE TABLE sending_units_new (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tower_fid INTEGER NOT NULL,
    cell_type TEXT,
    safety_distance REAL,
    vertical_safety_distance REAL,
    group_id INTEGER NOT NULL,
    FOREIGN KEY (tower_fid) REFERENCES towers (fid) ON DELETE CASCADE,
    FOREIGN KEY (group_id) REFERENCES sending_unit_groups (group_id) ON DELETE CASCADE
);

INSERT INTO sending_units_new (id, tower_fid, cell_type, safety_distance, vertical_safety_distance, group_id)
SELECT id, tower_fid, cell_type, safety_distance, vertical_safety_distance, group_id
FROM sending_units;

DROP TABLE sending_units;
ALTER TABLE sending_units_new RENAME TO sending_units;

-- 10) Final indexes
CREATE INDEX IF NOT EXISTS idx_sending_units_group_id ON sending_units (group_id);
CREATE INDEX IF NOT EXISTS idx_sending_units_tower_fid ON sending_units (tower_fid);

COMMIT;

-- ============================================================
-- Verification query:
-- SELECT su.id, su.tower_fid, su.cell_type, g.mount_height, g.mount_direction
-- FROM sending_units su
-- JOIN sending_unit_groups g ON su.group_id = g.group_id
-- LIMIT 20;
-- ============================================================
