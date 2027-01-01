# Model training on ECS Fargate: the same training image, on CPU. SageMaker's CPU training
# quota on this account is zero (and increases have been refused), while Fargate allows
# 30 vCPU on demand and 30 on spot, and the model trains on CPU anyway.
#
# The laptop registers one task definition revision per image tag and runs one task per
# training run (f1telemetry.apps.fargate). A task reads its table from features/ and
# writes model.tar.gz and output.tar.gz to jobs/<name>/output/, as a SageMaker job does.

resource "aws_ecs_cluster" "train" {
  name = "f1-telemetry-train"
}

resource "aws_ecs_cluster_capacity_providers" "train" {
  cluster_name       = aws_ecs_cluster.train.name
  capacity_providers = ["FARGATE", "FARGATE_SPOT"]
  default_capacity_provider_strategy {
    capacity_provider = "FARGATE_SPOT"
    weight            = 1
  }
}

resource "aws_cloudwatch_log_group" "train" {
  name              = "/ecs/f1-telemetry-train"
  retention_in_days = 14
}

# Tasks run in the default VPC's public subnets with a public IP, to reach ECR and S3
# without a NAT gateway. Nothing can connect in: the group allows outbound traffic only.
data "aws_vpc" "default" {
  default = true
}

resource "aws_security_group" "train" {
  name        = "f1-telemetry-train"
  description = "Fargate training tasks: outbound only"
  vpc_id      = data.aws_vpc.default.id
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

data "aws_iam_policy_document" "ecs_tasks_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [data.aws_caller_identity.current.account_id]
    }
  }
}

# What ECS itself needs to start a task: pull the image and send its logs.
resource "aws_iam_role" "fargate_execution" {
  name               = "f1-telemetry-fargate-execution"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_trust.json
}

data "aws_iam_policy_document" "fargate_execution" {
  statement {
    sid       = "PullTrainingImage"
    actions   = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"]
    resources = [aws_ecr_repository.train.arn]
  }
  statement {
    sid       = "EcrSignIn"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }
  statement {
    sid       = "TrainingLogs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.train.arn}:*"]
  }
}

resource "aws_iam_role_policy" "fargate_execution" {
  name   = "f1-telemetry-fargate-execution"
  role   = aws_iam_role.fargate_execution.id
  policy = data.aws_iam_policy_document.fargate_execution.json
}

# What the training code inside the task may do: read tables, write its job's output.
resource "aws_iam_role" "fargate_task" {
  name               = "f1-telemetry-fargate-task"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_trust.json
}

data "aws_iam_policy_document" "fargate_task" {
  statement {
    sid       = "ReadTrainingTables"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.ml.arn}/features/*"]
  }
  statement {
    sid       = "WriteJobOutput"
    actions   = ["s3:PutObject"]
    resources = ["${aws_s3_bucket.ml.arn}/jobs/*"]
  }
}

resource "aws_iam_role_policy" "fargate_task" {
  name   = "f1-telemetry-fargate-task"
  role   = aws_iam_role.fargate_task.id
  policy = data.aws_iam_policy_document.fargate_task.json
}

# What the laptop needs on top of ml_operator: register task definitions, run and watch
# tasks on this cluster, hand them the two roles above, and read their logs.
data "aws_iam_policy_document" "fargate_operator" {
  statement {
    sid       = "TaskDefinitions"
    actions   = ["ecs:RegisterTaskDefinition", "ecs:DescribeTaskDefinition"]
    resources = ["*"]
  }
  statement {
    sid       = "RunTasks"
    actions   = ["ecs:RunTask"]
    resources = ["arn:aws:ecs:${var.region}:${data.aws_caller_identity.current.account_id}:task-definition/f1-telemetry-train:*"]
    condition {
      test     = "ArnEquals"
      variable = "ecs:cluster"
      values   = [aws_ecs_cluster.train.arn]
    }
  }
  statement {
    sid       = "WatchTasks"
    actions   = ["ecs:DescribeTasks", "ecs:StopTask", "ecs:ListTasks", "ecs:TagResource"]
    resources = ["*"]
    condition {
      test     = "ArnEquals"
      variable = "ecs:cluster"
      values   = [aws_ecs_cluster.train.arn]
    }
  }
  statement {
    sid       = "FindNetwork"
    actions   = ["ec2:DescribeSubnets", "ec2:DescribeSecurityGroups", "ec2:DescribeVpcs"]
    resources = ["*"]
  }
  statement {
    sid       = "PassTaskRoles"
    actions   = ["iam:PassRole"]
    resources = [aws_iam_role.fargate_execution.arn, aws_iam_role.fargate_task.arn]
    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["ecs-tasks.amazonaws.com"]
    }
  }
  statement {
    sid       = "ReadTaskLogs"
    actions   = ["logs:GetLogEvents", "logs:FilterLogEvents"]
    resources = ["${aws_cloudwatch_log_group.train.arn}:*"]
  }
}

resource "aws_iam_policy" "fargate_operator" {
  name        = "f1-telemetry-fargate-operator"
  description = "Run f1-telemetry training tasks on ECS Fargate."
  policy      = data.aws_iam_policy_document.fargate_operator.json
}
