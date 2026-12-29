#!/bin/sh
# Data (if missing) then training, with a memory cap. CAP_GB=10 ./run.sh   to lower it.
cd "$(dirname "$0")" || exit 1
CAP=${CAP_GB:-14}
BATCH=4
while pgrep -f 'target/release/cw data' >/dev/null; do sleep 5; done
[ -f data/train.bin ] || nice ./target/release/cw data || exit 1
if [ ! -d runs/check ]; then   # 30 tiny steps that exercise growth before the long run
  nice ./target/release/cw train --small 1 --out runs/check --steps 30 --grow-every 10 --trial-steps 3 --eval-every 10 --batch 4 --ctx 64
  echo "check exit $?"
fi
while :; do
  echo "$BATCH" > runs/batch
  nice ./target/release/cw train --batch "$BATCH" --steps 55000 & PID=$!
  over=0
  while kill -0 $PID 2>/dev/null; do
    gb=$(top -l 1 -pid $PID -stats mem | tail -1 | awk '{v=$1+0; if($1~/G/)print v; else if($1~/M/)print v/1024; else print 0}')
    echo "$gb" > runs/mem
    if awk -v a="$gb" -v b="$CAP" 'BEGIN{exit !(a>b)}'; then echo "memory ${gb} GB over cap ${CAP} GB"; over=1; kill $PID; fi
    sleep 5
  done
  wait $PID; code=$?
  [ $over = 1 ] && [ $BATCH -gt 2 ] && { BATCH=$((BATCH / 2)); echo "resuming with batch $BATCH"; continue; }
  echo "training ended (exit $code)"; exit $code
done
