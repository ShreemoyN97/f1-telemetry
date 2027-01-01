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

output "ml_bucket" {
  description = "Training tables, models and scores."
  value       = aws_s3_bucket.ml.bucket
}

output "train_repository_url" {
  value = aws_ecr_repository.train.repository_url
}

output "sagemaker_role_arn" {
  value = aws_iam_role.sagemaker.arn
}

output "ml_operator_policy_arn" {
  description = "Attach to the identity that uploads tables and starts training jobs."
  value       = aws_iam_policy.ml_operator.arn
}
