# The race dashboard and the chat agent

Replays any race from 2020 to 2026 as if it were live, with each model's output beside
it, seen from one team's side, and a chat agent that answers from the models.

Code: `src/f1telemetry/app/dashboard.py` (replay files), `app/dashboard_static/` (the
page), `app/agent.py` (the agent and its tools), `app/lambda_chat.py` (the hosted back
end). Command: `f1t-dashboard` (`prepare`, `serve`, `build`, `deploy`) and `f1t-chat`.

## Replay files

`f1t-dashboard prepare <season>-<round>` turns a race into one file: each car's position
twice a second, each lap as it ends with the lap model's prediction, and race control's
flags (about 2.5 MB). The predictions are the walk-forward ones, so the replay shows what
the model would have said at each lap. Five wet or rain-hit races have no lap
predictions, since the in-race model covers dry running.

## Teams and roles

The header picks a team from the race's entry list and a role; the choice is kept in the
browser. Every team role shows every car on the map (ours larger and on top) and the full
running order from public timing only: interval, last lap, tyre and age, stops. The lap
model's targets show for our cars only.

| Role | Panel | Chart |
| --- | --- | --- |
| Race engineer | A card per car: gaps ahead and behind, last lap against target, tyre, stops; the laps furthest from target | Lap times against target |
| Driver | One car: pace against the teammate over the last five clean laps, recent laps against target | Lap times, teammate faint |
| Strategy engineer | M7's plan with the pit window counting down, undercut warnings from gaps and stop counts, the latest stops, M5's wear | Positions with pit stops |
| Performance engineer | Live pace against the field beside M4's forecast after each session, M6, M2, the season trend | Pace gap lap by lap |
| Team principal | Expected finish (M4, M6) against grid and now, points if the race ended now, the weekend's calls | Positions |
| Whole field | The neutral view | |

Figures known only after the race (measured pace and wear, the front runners' stops)
read "at the flag" until the replay gets there. A Weekend view shows M1, M3, M6, M7 and
M9 for the race.

## The chat agent

A pop-up over the replay. The agent runs on **Amazon Ergo on Bedrock** through the
Converse interface, with one tool per model's saved outputs:

`list_races`, `race_overview`, `weekend_pace`, `qualifying`, `tyre_wear`, `strategy`,
`upgrades`, `lap_model`, `debrief`, `model_accuracy`.

- The system prompt carries a catalogue of the models: the point in the weekend each
  serves, what it gives and how far to trust it.
- Each question carries the team, the role, the driver, the replay's lap and a one-line
  state of our cars. The agent speaks for the team ("we") and answers what that role
  decides; for the driver it talks like the engineer on the radio.
- **Rivals get only what public timing shows.** This is enforced, not just asked: with a
  team set, the upgrades tool returns that team's rows only. The lap model tool counts
  only laps so far, so the agent cannot give away the rest of the race.
- Answers read as conversation: the direct answer first, races by name, models by what
  they do.
- `scripts/chat_compare.py` runs a fixed set of questions with checkable answers against
  the agent. Tools read model outputs, never raw data.

## Running it

Locally (the chat needs AWS credentials with Bedrock access):

```bash
f1t-dashboard prepare 2025-24
f1t-dashboard serve --port 8050     # http://localhost:8050, streams as Server-Sent Events
f1t-chat "Was one stop right at the 2026 Qatar Grand Prix?"
```

Hosted, from `deploy/aws/terraform/` (see its README):

- **Amplify** serves the page's code only, deployed as a zip (`f1t-dashboard deploy`).
- A **Lambda** function from the agent image (`deploy/aws/docker/Dockerfile.agent`,
  `make agent-push`) runs the agent and serves the race files. It may call Ergo and
  nothing else.
- An **HTTP API** in front, with a Cognito JWT authorizer on both routes (`POST /chat`,
  `GET /data/...`), throttled.
- A **Cognito** user pool with no self-sign-up: an admin adds each user. The page signs
  in with the code flow and PKCE, so it holds no secret. One sign-in covers the page,
  the race data and the chat.
