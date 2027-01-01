# Decision log

Short records of why each choice was made, each citing the public documentation behind it.

| # | Decision |
| --- | --- |
| [0001](0001-one-self-contained-repo.md) | One self-contained repo per project, with its own GitHub Actions |
| [0002](0002-local-kubernetes-first.md) | Kubernetes on a laptop first; AWS only for pieces that cost cents |
| [0003](0003-data-terms-and-public-api.md) | What may be shared publicly: code and derived analytics, not raw F1 data |
| [0004](0004-car-data-sources.md) | Car upgrades and design specs from the FIA's documents, F1DB and Wikipedia |
| [0005](0005-tuned-pace-models.md) | Tuned pace models, no practice stand-in for wet qualifying, training on Fargate |
| [0006](0006-team-and-teammate-features.md) | A team-level model, and the teammate's laps in the in-race model |
| [0007](0007-scoring-2026.md) | Scoring 2026: track figures as known, a rules era, battery use as clipping |
| [0008](0008-field-now-and-sectors.md) | The field right now, and predicting each sector: in-race step 13 |
| [0009](0009-race-weekend-models.md) | The race weekend models M1-M9, the 2026 feedback loop, synthetic laps and pretrained models |
| [0010](0010-scoring-2026-rounds-4-23.md) | The end of the 2026 feedback loop: real laps only, rounds 7-23 scored once |
| [0011](0011-dashboard-and-chat-agent.md) | The race dashboard and the chat agent: Amplify, Amazon Ergo, one Cognito sign-in |
| [0012](0012-team-roles.md) | The dashboard seen by one team: five roles, rivals kept at arm's length |
| [0013](0013-public-repo-and-layout.md) | A public repository, laid out by architecture layer, with a protected main |
