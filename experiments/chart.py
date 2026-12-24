"""Draws results/by_mistake.svg from the sealed exam. Run: python experiments/chart.py"""
import json
from pathlib import Path

NAMES = {"direction": "Rise and fall swapped", "metric": "Wrong line of the accounts", "period": "Wrong year or quarter",
         "role": "Change read as a total", "cause": "Wrong reason", "scale": "Million and billion", "forecast": "Forecast read as fact"}
exam = json.loads(Path("results/final.json").read_text(encoding="utf-8"))["exams"]["sealed"]
rule, model = exam["numbers rule"]["right_by_kind"], exam["model"]["right_by_kind"]
kinds = [k for k in NAMES if k in rule and rule[k][1] >= 5]
top, row, left, wide = 74, 50, 230, 400
height = top + row * len(kinds) + 10
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 {height}" font-family="Inter, Helvetica, Arial, sans-serif" font-size="14" role="img" '
       'aria-label="False claims caught, by type of mistake">', f'<rect width="720" height="{height}" fill="#fff"/>',
       '<text x="0" y="18" font-size="16" font-weight="600" fill="#111">False claims caught, by type of mistake</text>',
       f'<rect x="{left}" y="36" width="12" height="12" fill="#111"/><text x="{left + 18}" y="47" fill="#111">This model</text>',
       f'<rect x="{left + 120}" y="36" width="12" height="12" fill="#bbb"/><text x="{left + 138}" y="47" fill="#111">Matching numbers</text>']
for i, k in enumerate(kinds):
    y, n = top + row * i, model[k][1]
    out.append(f'<text x="0" y="{y + 21}" fill="#111">{NAMES[k]}</text>')
    for j, (got, colour) in enumerate(((model[k][0], "#111"), (rule[k][0], "#bbb"))):
        width = max(wide * got / n, 1.5)
        out.append(f'<rect x="{left}" y="{y + 16 * j}" width="{width:.1f}" height="14" fill="{colour}"/>'
                   f'<text x="{left + width + 8:.1f}" y="{y + 12 + 16 * j}" font-size="12" fill="#444">{got} of {n}</text>')
Path("results/by_mistake.svg").write_text("\n".join(out + ["</svg>"]), encoding="utf-8")
