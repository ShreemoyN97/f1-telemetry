# 0002. Kubernetes on a laptop first; AWS only for pieces that cost cents

**Status:** accepted, December 2026

## Context
The AWS account is personal, with no free-plan credits beyond a few earned activities.
Managed options are priced for teams: Amazon EKS charges $0.10 per cluster-hour for the
control plane (about $73 a month before nodes), and MSK Serverless charges $0.75 per
cluster-hour (about $550 a month).

## Decision
Run Kafka (Strimzi, KRaft mode), TimescaleDB and Grafana on a local kind cluster, and the
same chart in GitHub Actions for tests. AWS holds only a private S3 bucket, a DynamoDB
session catalog, the GitHub OIDC role and a $5 monthly budget alert. EKS remains an option
for a few hours before a demo.

| Option | Rough monthly cost |
| --- | --- |
| Local kind + AWS for cents (chosen) | $0 to $1 |
| Same, plus EKS for short demos | $3 to $6 |
| k3s on one EC2 instance, always on | $15 to $30 |
| EKS always on | about $220 |

## References
- AWS: [Amazon EKS pricing](https://aws.amazon.com/eks/pricing/)
- AWS: [Amazon MSK pricing](https://aws.amazon.com/msk/pricing/)
- Strimzi: [Deploying Kafka](https://strimzi.io/docs/operators/latest/deploying)
