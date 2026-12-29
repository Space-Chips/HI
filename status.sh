#!/bin/sh
# ./status.sh        one snapshot      ./status.sh -w     refresh every 30 s
cd "$(dirname "$0")" || exit 1
show() {
  pgrep -f 'target/release/cw (data|train)' >/dev/null && echo "RUNNING" || echo "STOPPED"
  [ -f runs/mem ] && echo "memory    : $(cat runs/mem) GB"
  echo "downloads : $(du -sh data/raw 2>/dev/null | cut -f1) on disk (all sources ~0.5G)"
  if [ ! -f runs/cw/log.jsonl ]; then
    grep -E 'download|docs|tokenizer|encode|check exit|rror|panic' runs/train.log 2>/dev/null | tail -8
    return 0
    return
  fi
  awk -v steps="${STEPS:-55000}" -v bt="$(( $(cat runs/batch 2>/dev/null || echo 8) * 256 ))" '
    function f(k) { if (match($0, "\"" k "\":[-0-9.e]+")) return substr($0, RSTART + length(k) + 3, RLENGTH - length(k) - 3) + 0; return "" }
    /"tok_s"/ { s = f("step"); t = f("tok_s"); l = f("loss"); n = f("spaces") }
    /"val"/ { v = f("val"); vs = f("step") }
    /"accepted"/ { g = g "\n  growth @" f("step") ": " (/"accepted":true/ ? "new space KEPT" : "rejected") }
    END { if (!t) exit
      h = (steps - s) * bt / t / 3600
      printf "training  : step %d/%d (%.1f%%)  loss %.3f  spaces %d  %d tok/s\n", s, steps, 100 * s / steps, l, n, t
      if (vs) printf "validation: %.3f at step %d\n", v, vs
      printf "ETA       : %dh%02d (+ growth trials)%s\n", int(h), int((h % 1) * 60), g }' runs/cw/log.jsonl
  grep -E 'rror|panic' runs/train.log | tail -3
}
if [ "$1" = "-w" ]; then while :; do clear; date '+%H:%M:%S'; show; sleep 30; done; else show; fi
