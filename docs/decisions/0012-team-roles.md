# 0012. The dashboard seen by one team: five roles, rivals kept at arm's length

**Status:** accepted, January 2027

## Context
The dashboard (0011) showed every race neutrally and the chat answered for all teams
alike. On a real pit wall each person works for one team in one role, and sees their
own cars in depth and rivals only as they appear on track. The owner wanted that,
while still being able to switch roles freely, since this is a personal project.

## Decision
The header picks a team (from the race's entry list) and a role. The choice is kept in
the browser. Every team role shares a base, and each adds its own panel and chart:

- **Shared by all team roles:** every car on the map in its team colour, ours larger and
  on top, and a full running order with public timing only (interval, last lap, tyre
  and age, stops). The lap model's targets show for our cars only.
- **Race engineer:** a card per car (gaps ahead and behind, last lap against target,
  tyre, stops), the laps furthest from target. Chart: lap times against target.
- **Driver:** one car, pace against the teammate over the last five clean laps, recent
  laps against target. Chart: lap times, teammate faint.
- **Strategy engineer:** M7's plan with the pit window counting down, undercut warnings
  from gaps and stop counts (labelled rules of thumb, not a model), the latest stops,
  M5 wear. Chart: positions with pit stops.
- **Performance engineer:** live pace against the field beside M4's forecast after each
  session, M6 qualifying, M2 upgrades, the season trend. Chart: pace gap lap by lap.
- **Team principal:** expected finish (M4, M6) against grid and now, points if the race
  ended now, the weekend's calls. Chart: positions.
- **Whole field:** the earlier neutral view.

Figures known only after the race (measured race pace and wear, the front runners'
stops) read "at the flag" until the replay gets there. `dashboard.weekend()` adds each
team's pace by session, season trend, upgrades and tyre figures for these panels.

**Chat.** The page sends the team, the role, the driver and a one-line live state of
our cars (position, tyres, stops, gaps). The agent speaks for the team ("we"), answers
what that role decides, and for the driver talks like the engineer on the radio. Rivals
get only what public timing shows. This is enforced, not just asked: while a team is
set, the upgrades tool returns that team's rows only. When Ergo ends a turn with no
text, which it sometimes does after reasoning, the agent asks once more for the answer.

## Consequences
- Checked on 2026 Qatar: as McLaren's strategist on lap 19 the chat said to stay out,
  knowing both cars had stopped on lap 12; asked about Ferrari's upgrades, it declined.
- The switcher is free for any signed-in user. Locking a viewer's account to one team
  would take a Cognito group read by the page and the Lambda; not done yet.
- Rival pace estimates in the Weekend tab stay visible: they come from public timing,
  as a real team's would.
