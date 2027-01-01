data "aws_caller_identity" "current" {}

# Private cache of FastF1 sessions as Parquet. Never public.
resource "aws_s3_bucket" "raw" {
  bucket = "f1-telemetry-raw-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_public_access_block" "raw" {
  bucket                  = aws_s3_bucket.raw.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_lifecycle_configuration" "raw" {
  bucket = aws_s3_bucket.raw.id
  rule {
    id     = "expire-old-versions-and-uploads"
    status = "Enabled"
    filter {}
    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }
}

# Catalog of cached races and sessions, read by the replayer and the demo page.
# On-demand billing; this size stays inside DynamoDB's always-free allowance.
resource "aws_dynamodb_table" "sessions" {
  name         = "f1-telemetry-sessions"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "session_key"

  attribute {
    name = "session_key"
    type = "S"
  }
}
