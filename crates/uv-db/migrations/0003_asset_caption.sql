-- UltraVision Schema v3 (F2.2)
-- Persist the AI caption on the asset so FTS rebuilds do not lose it.

ALTER TABLE assets ADD COLUMN ai_caption TEXT;
