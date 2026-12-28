output "deploy_role_arn" {
  description = "Put this in the repo's demo environment as the AWS_DEPLOY_ROLE_ARN variable."
  value       = aws_iam_role.deploy.arn
}

output "raw_bucket" {
  value = aws_s3_bucket.raw.bucket
}

output "sessions_table" {
  value = aws_dynamodb_table.sessions.name
}
