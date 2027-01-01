variable "region" {
  type    = string
  default = "us-east-1"
}

variable "github_owner" {
  description = "GitHub user that owns the repository."
  type        = string
}

variable "github_repo" {
  type    = string
  default = "f1-telemetry"
}

variable "budget_email" {
  description = "Where the monthly budget alerts are sent."
  type        = string
}

variable "monthly_budget_usd" {
  type    = number
  default = 5
}
