# 0003. Share code and derived analytics, not raw F1 data

**Status:** accepted, December 2026

## Context
Telemetry comes through FastF1 (MIT-licensed code), which reads Formula 1's timing
service. FastF1 and OpenF1 both state they are unofficial and that the F1 marks belong to
Formula One Licensing B.V. Formula 1's legal notices allow personal, non-commercial use and
prohibit republishing, redistributing or commercially exploiting their material without
written permission. OpenF1 already serves raw historical and live timing data as a free
JSON/CSV API.

In December 2026 FastF1 downloads of historical sessions returned HTTP 401 without an
F1 TV sign-in, so the default source became OpenF1, whose free tier serves every session
since 2023 with no sign-in (3 requests a second, 30 a minute) for personal,
non-commercial use. FastF1 stays as an optional source.

## Decision
- The repository and any future package ship **code only**. Like FastF1, the library
  fetches data on the user's own machine; no raw sessions are committed or published.
- Raw data is cached locally or in a private S3 bucket.
- A future public endpoint serves **derived analysis** (windowed stats, comparisons, AI
  commentary) with attribution, not raw telemetry, and stays non-commercial. Anything
  beyond that waits for written permission.
- The angle versus OpenF1: stream replay and analysis, not another raw data API.
- No F1 logos; "F1" is used only to describe what the project works with.

## References
- [FastF1 notice](https://docs.fastf1.dev/index.html)
- [OpenF1](https://openf1.org) and [its repository](https://github.com/br-g/openf1)
- [Formula 1 legal notices](https://formula1.com/en/information/legal-notices.7egvZU48hzrypubGBNcQKt)
