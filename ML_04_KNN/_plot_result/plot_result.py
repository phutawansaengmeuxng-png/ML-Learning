"""Create three compact, code-generated SVG charts for GitHub README."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "_evaluation"
FIGURES = ROOT / "_plot_result"
COLORS = ["#3478a8", "#e7a23b", "#3b9b70"]


def _text(x, y, value, size=12, anchor="middle"):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{value}</text>'


def _save(name, title, body):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="380" viewBox="0 0 800 380">'
           '<rect width="100%" height="100%" fill="white"/>'
           '<g font-family="Arial,sans-serif" fill="#20252b" stroke-linecap="round">'
           f'{_text(400,30,title,19)}{body}</g></svg>')
    (FIGURES / name).write_text(svg, encoding="utf-8")


def create_plots(daily, splits):
    FIGURES.mkdir(exist_ok=True)
    left, top, width, height = 60, 55, 700, 250
    values = daily.to_numpy(dtype=float)
    low, high = float(values.min()), float(values.max())
    sampled = values[::4]
    if sampled[-1] != values[-1]:
        sampled = list(sampled) + [values[-1]]
    points = []
    for i, value in enumerate(sampled):
        x = left + width * i / max(1, len(sampled) - 1)
        y = top + height * (1 - (value - low) / max(1e-9, high - low))
        points.append(f"{x:.1f},{y:.1f}")
    body = ''.join(f'<line x1="{left}" y1="{top+i*height/4:.1f}" x2="{left+width}" y2="{top+i*height/4:.1f}" stroke="#ddd"/>' for i in range(5))
    body += f'<polyline points="{" ".join(points)}" fill="none" stroke="#2679a7" stroke-width="1.8"/>'
    body += f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="none" stroke="#444"/>'
    body += _text(400,345,"Date") + _text(18,180,"kWh",12) + _text(left,325,str(daily.index.min().date()),11,"start") + _text(left+width,325,str(daily.index.max().date()),11,"end")
    _save("1_daily_consumption.svg", "Daily household electricity consumption", body)

    counts = [data["label"].value_counts().reindex([0, 1, 2], fill_value=0).to_numpy() for data in splits.values()]
    max_count = max(int(x) for row in counts for x in row)
    body = ''
    for y in range(5):
        gy = 300 - y * 55
        body += f'<line x1="80" y1="{gy}" x2="760" y2="{gy}" stroke="#e2e2e2"/>'
    for group, row in enumerate(counts):
        gx = 150 + group * 210
        for j, count in enumerate(row):
            bh = 220 * int(count) / max_count
            x = gx + j * 48
            body += f'<rect x="{x}" y="{300-bh:.1f}" width="34" height="{bh:.1f}" fill="{COLORS[j]}"/>'
            body += _text(x+17,292-bh,str(int(count)),10)
        body += _text(gx+50,328,list(splits.keys())[group].title(),12)
    for j, label in enumerate(["Low", "Medium", "High"]):
        body += f'<rect x="{230+j*105}" y="350" width="12" height="12" fill="{COLORS[j]}"/>' + _text(248+j*105,361,label,11,"start")
    _save("2_class_distribution.svg", "Days in each consumption class", body)

    metrics = pd.read_csv(EVALUATION / "metrics.csv").set_index("model")
    columns = ["accuracy", "balanced_accuracy", "macro_f1"]
    body = ''
    for y in range(6):
        gy = 300 - y * 44
        body += f'<line x1="90" y1="{gy}" x2="760" y2="{gy}" stroke="#e2e2e2"/>'
    models = list(metrics.index)
    for group, model in enumerate(models):
        gx = 115 + group * 210
        for j, col in enumerate(columns):
            bh = 220 * float(metrics.loc[model, col])
            x = gx + j * 48
            body += f'<rect x="{x}" y="{300-bh:.1f}" width="34" height="{bh:.1f}" fill="{COLORS[j]}"/>'
            body += _text(x+17,292-bh,f'{metrics.loc[model,col]:.2f}',10)
        body += _text(gx+50,328,model,10)
    for j, label in enumerate(["Accuracy", "Balanced accuracy", "Macro F1"]):
        body += f'<rect x="{165+j*170}" y="350" width="12" height="12" fill="{COLORS[j]}"/>' + _text(183+j*170,361,label,11,"start")
    _save("3_model_comparison.svg", "KNN performance on test data", body)
