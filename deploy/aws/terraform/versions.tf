terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }

  # State lives in a private S3 bucket with S3-native locking (no DynamoDB lock table).
  # The bucket is created once by bootstrap/ ; see deploy/aws/terraform/README.md.
  backend "s3" {
    key          = "f1-telemetry/terraform.tfstate"
    region       = "us-east-1"
    use_lockfile = true
    encrypt      = true
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      project    = "f1-telemetry"
      managed-by = "terraform"
    }
  }
}
