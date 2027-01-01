# 0013. A public repository, laid out by architecture layer, with a protected main

**Status:** accepted, January 2027

## Context
The repository was private and grew module by module in one flat package, with the
AWS and laptop deployment files side by side at the top level. Making it public, as a
portfolio project, needed three things: a layout a reader can match to the architecture
diagram, nothing in it that identifies the account or the people behind it, and rules
that keep `main` from being changed by accident. GitHub Free offers branch rules and
CodeQL only on public repositories (0001).

## Decision
- **Layout by layer.** `src/f1telemetry/` is split into `ingestion/`, `streaming/`,
  `processing/`, `models/` and `app/`, with the commands in `cli/` and the shared data
  types in `schema.py`. One package serves both deployments.
- **AWS and local in folders, not branches.** `deploy/local/` holds the app image, the
  Helm chart and the kind config; `deploy/aws/` holds the Terraform and the AWS images.
  Two deployment branches sharing one package would drift, and every fix would land
  twice.
- **Public after a scan.** Every tracked file and the whole history were checked for
  keys, tokens, the AWS account number, resource IDs, site URLs, profile names and
  local paths; none were found. Wording that described the account or viewers
  personally was made neutral. The commit email stays.
- **A ruleset on `main`.** Changes only through a pull request, with the `python`,
  `helm`, `terraform` and `trivy` checks passing; no force pushes or deletion; no
  required approvals, since a sole maintainer cannot approve their own pull request;
  repository admins may bypass in an emergency.
- **No folder-level guard.** A CI check that failed pull requests touching decision
  records, workflows or Terraform without a label was tried and dropped as more process
  than one maintainer needs. Protected `main` and reading each diff are enough for now;
  decision records stay append-only by convention.
- **Planning stays private.** `docs/roadmap.md` is kept locally and ignored; the decision
  records say what was built and why.
- **A guide for coding agents.** `AGENTS.md` at the root covers setup, where code
  goes, the data flow and the rules; `CLAUDE.md` imports it.

## Consequences
- Images built before the move name old module paths; they were rebuilt
  (`make train-push`, `make agent-push`) from the merged commit. The hosted Lambda
  keeps its old image until the next Terraform apply, which works because nothing in
  it changed.
- CodeQL now runs on every pull request.
- Earlier commits keep their old wording; nothing in them is an identifier, so the
  history was not rewritten.
- Two processing modules still borrow lap rules from `models/pace.py`, against the
  layer order; `AGENTS.md` names them as the only exceptions.

## References
- GitHub: [About rulesets](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/about-rulesets)
- GitHub: [Setting repository visibility](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility)
- [AGENTS.md](https://agents.md)
