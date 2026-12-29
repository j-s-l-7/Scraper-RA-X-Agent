# Schedules (macOS)

Three templates. Nothing is installed by the code; you install them yourself from the repository's main folder:

```bash
for j in api daily weekly; do
  sed -e "s|REPO|$PWD|g" -e "s|HOME_DIR|$HOME|g" scripts/launchd/com.ideation.$j.plist > ~/Library/LaunchAgents/com.ideation.$j.plist
  launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.ideation.$j.plist
done
```

| Job | When | What |
|---|---|---|
| `api` | at login, kept running | research API on `127.0.0.1:8100` |
| `daily` | Monday to Friday, 21:30 | the evening run: refreshes data and scores, all 11,000 agents study, decisions recorded in the paper book (about 30 minutes) |
| `weekly` | Saturday, 10:00 | the full weekly pack, recorded in the track record |

A job due while the Mac sleeps runs once when it wakes. The weekly job writes rule-based notes; add `<string>--llm</string>` after
`weekly` to let the language model write notes on new names (within the monthly cost cap).

Remove one: `launchctl bootout gui/$(id -u)/com.ideation.weekly && rm ~/Library/LaunchAgents/com.ideation.weekly.plist`
