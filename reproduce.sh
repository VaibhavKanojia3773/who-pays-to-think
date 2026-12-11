#!/usr/bin/env bash
# Rebuild every number, table and figure of the paper from the saved model outputs. CPU only, a few minutes.
#   ./reproduce.sh          numbers, tables, figures
#   ./reproduce.sh --pdf    also the PDF (needs a LaTeX installation with latexmk)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"

echo "[1/4] strict scoring, costs, bootstrap intervals  -> results/"
"$PY" analysis/paper_core.py > results/core_run.log
echo "[2/4] numbers and tables                          -> paper/numbers.tex, paper/tables/"
(cd paper/scripts && "$PY" make_numbers.py && "$PY" make_tables.py && "$PY" check_macros.py)
echo "[3/4] figures                                     -> paper/figures/"
for f in fig1_gap fig_lang fig2_accounting fig3_comprehension fig4_translate fig_roi_split; do
  (cd paper/scripts && "$PY" "$f.py" > /dev/null)
done
echo "[4/4] README graphics                             -> assets/"
"$PY" assets/make_assets.py

if [[ "${1:-}" == "--pdf" ]]; then
  (cd paper && latexmk -pdf -interaction=nonstopmode main.tex > /dev/null && cp build/main.pdf who-pays-to-think.pdf)
  echo "built paper/who-pays-to-think.pdf"
fi
"$PY" - <<'EOF'
import json
g = json.load(open("results/core.json", encoding="utf-8"))["gap"]["Qwen3-14B-AWQ"]["african"]
w = g["widening"]
print(f"\nHeadline (Qwen3-14B, nine African languages): ratio {g['nothink']['S']:.1f} -> {g['think']['S']:.1f}, "
      f"gap {g['nothink']['D']:,.0f} -> {g['think']['D']:,.0f} tokens, "
      f"x{w['mult']:.2f} [{w['mult_ci'][0]:.2f}, {w['mult_ci'][1]:.2f}]")
EOF
