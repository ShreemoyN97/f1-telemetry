# Roadmap

| Phase | When | What |
| --- | --- | --- |
| 1. Platform | January 2027 | Replay one race through Kafka into TimescaleDB and Grafana on kind; CI, release and deploy workflows; AWS budget, S3 and OIDC |
| 2. Demo | February 2027 | Race dashboard on Amplify behind Cognito sign-in: done, every race from 2020 to 2026 (decision 0011), seen as one team in one of five roles (decision 0012). The repository is public, laid out by architecture layer, with a protected `main` (decision 0013) |
| 3. Package | Later | Publish `f1telemetry` to PyPI: the core (`schema` and `streaming`) plus the other layers as extras |
| 4. AI analysis | Started | Chat agent on Amazon Ergo (Bedrock), with each model as a tool, in the dashboard: done (decision 0011). Still to do: race recaps and driver comparisons, and reading the FIA's upgrade declarations and each car's design page from the raw zone (decision 0004) |
| 5. Public endpoint | Later | A read-only API of derived analysis (not raw data), within decision 0003 |
