# Everything the mini PC runs for this project, for good: the dashboard, the race if any of it is left, then training.
# Started at boot. Each part is started again if it ever stops; all of them pick up where they were.
cd "$(dirname "$0")"
[ -f start.pid ] && kill -0 "$(cat start.pid)" 2>/dev/null && { echo "already running"; exit 1; }
echo $$ > start.pid
export MACHINE='mini PC' PYTHONDONTWRITEBYTECODE=1 NEIGHBOUR=http://127.0.0.1:8087 LLAMA_ARGS="-t 2"  # another model lives here and goes first
PY="$PWD/.venv/bin/python -W ignore -u"
while :; do $PY monitor.py >> monitor.log 2>&1; sleep 10; done &
bash race.sh >> race.log 2>&1
while :; do $PY mini.py >> mini.log 2>&1; sleep 60; done
