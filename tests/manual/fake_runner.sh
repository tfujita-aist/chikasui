#!/bin/sh

echo "Chikasui manual runner: stdout line 1"
echo "Working directory: $(pwd)"
echo "Chikasui manual runner: stderr line 1" >&2

sleep 2

echo "Chikasui manual runner: stdout line 2"
echo "Chikasui manual runner completed"

exit 0
