# 0001. One self-contained repo per project

**Status:** accepted, December 2026

## Context
The project is personal, on a free GitHub account, with no organization-level governance.
A shared workflow repository would add cross-repo versioning and, for any writes across
repos, a personal access token.

## Decision
Each project is one repository holding its own code, Helm chart, Terraform and GitHub
Actions workflows (`ci`, `release`, `deploy`). Quality gates are code checks: lint, unit
tests, Helm and Terraform validation, Trivy, CodeQL once public, and Dependabot.
AWS access uses GitHub OIDC with a role trusted only by this repo's `demo` environment.
There are no stored AWS keys and no personal access tokens.

## Consequences
- A new project copies the layout and adapts it; shared code can be extracted into a
  package later if real duplication appears.
- Some free features need a public repo on GitHub Free: environment required reviewers
  and CodeQL code scanning.

## References
- GitHub: [Deployments and environments](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments)
- GitHub: [OIDC in AWS](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-aws)
