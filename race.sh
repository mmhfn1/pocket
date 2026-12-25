# The trained model against the model it came from, each alone and with Lean's step checker, which every rival gets too.
# First the 60 puzzles every model sat, then 200, 60 of them kinds it never practised. Safe to start again: it resumes.
cd "$(dirname "$0")"
pgrep -f "bench.py (think|lean)" > /dev/null && { echo "a race is already running"; exit 1; }  # two at once would spoil the timings
echo $$ > race.pid  # to stop: kill -- -$(cat race.pid), which ends the whole group
export PYTHONDONTWRITEBYTECODE=1
R=$PWD/models/race
NEW=$R/granite-4.0-1b-round-20-Q4_0.gguf
OLD=$R/granite-4.0-1b-Q4_0.gguf
python -u bench.py think $NEW
python -u bench.py lean $NEW $OLD $R/MiniCPM5-2B-Q4_0.gguf $R/Qwen3.5-0.8B-Q4_0.gguf $R/Qwen3.5-2B-Q4_0.gguf $R/LFM3-1.7B-QAD-Q4_0.gguf $R/gemma-4-E2B-it-Q4_0.gguf
cd long
for M in $NEW $OLD; do
  python -u bench.py think --only think $M
  python -u bench.py lean $M
done
echo FINISHED
