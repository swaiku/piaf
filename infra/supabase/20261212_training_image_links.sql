-- Additive migration for the separate app's Supabase database.
-- Apply with the database owner; this file does not change RLS or grant access.
-- NULL keeps old samples available for historical reconciliation.
BEGIN;
ALTER TABLE public.training_samples
    ADD COLUMN IF NOT EXISTS install_id uuid,
    ADD COLUMN IF NOT EXISTS image_id uuid,
    ADD COLUMN IF NOT EXISTS image_sha256 text;

COMMENT ON COLUMN public.training_samples.image_id IS
    'Same UUID as mobile telemetry/feedback image_id; never generate a new UUID during upload.';
COMMENT ON COLUMN public.training_samples.install_id IS
    'Same anonymous installation UUID as telemetry; private training lineage only.';
COMMENT ON COLUMN public.training_samples.image_sha256 IS
    'Lowercase SHA-256 of the exact upright, EXIF-free JPEG used for inference and stored in dataset. No later crop/rotation.';
COMMIT;
