# Roadmap

| Phase | When | What |
| --- | --- | --- |
| 1. Platform | January 2027 | Replay one race through Kafka into TimescaleDB and Grafana on kind; CI, release and deploy workflows; AWS budget, S3 and OIDC |
| 2. Demo | February 2027 | Public demo page on Amplify, race catalog in DynamoDB, repository made public |
| 3. Package | Later | Publish `f1telemetry` to PyPI: the core (models, replay, aggregate) plus adapters as extras |
| 4. AI analysis | Later | Race recaps and driver comparisons from the windowed stats, using Amazon Bedrock; the agentic chat bot also reads the FIA's upgrade declarations and each car's design page, already saved in the raw zone (decision 0004) |
| 5. Public endpoint | Later | A read-only API of derived analysis (not raw data), within decision 0003 |
