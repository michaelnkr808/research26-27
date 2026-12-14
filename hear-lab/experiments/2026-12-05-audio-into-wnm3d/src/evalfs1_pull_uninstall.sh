#!/bin/bash
set -u
: "${LAUNCHCTL_BIN:=launchctl}"
"$LAUNCHCTL_BIN" bootout "gui/$(id -u)/hearlab.evalfs1.pull"
"$LAUNCHCTL_BIN" bootout "gui/$(id -u)/hearlab.evalfs1.awake"
rm -f "$HOME/Library/LaunchAgents/hearlab.evalfs1.pull.plist" "$HOME/Library/LaunchAgents/hearlab.evalfs1.awake.plist"
echo "removed hearlab.evalfs1.pull and hearlab.evalfs1.awake (results stay in Application Support/hearlab-evalfs1-pull)"
