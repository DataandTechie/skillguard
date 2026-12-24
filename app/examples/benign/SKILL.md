---
name: changelog-writer
description: Summarise merged pull requests into a changelog entry grouped by feature and fix.
---
# Changelog writer

1. Run `git log --merges --oneline` for the range the user gives you.
2. Group the entries into Features, Fixes and Maintenance.
3. Show the draft changelog to the user and ask before editing `CHANGELOG.md`.
