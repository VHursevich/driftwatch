"""Rebuild the public figure from the synthetic example only."""

from pathlib import Path
from statistics import mean

from churn import evaluate, sample

metrics, ranking = evaluate(list(sample()))
parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 400" font-family="monospace" fill="#ecf6ff">',
    '<rect width="960" height="400" fill="#101c29" rx="18"/>',
    '<text x="42" y="52" font-size="24">Cancellations by risk decile</text>',
    '<text x="920" y="51" text-anchor="end" font-size="16" fill="#8aa7bb">SYNTHETIC / n = 480</text>',
]
n = len(ranking) // 10
for i in range(10):
    rate = mean(y for _, y in ranking[i * n : (i + 1) * n])
    x = 48 + i * 88
    y = 328 - 260 * rate
    color = "#63e6be" if i == 0 else "#75aaff"
    parts.extend(
        [
            f'<rect x="{x}" y="{y}" width="68" height="{328 - y}" rx="5" fill="{color}"/>',
            f'<text x="{x + 34}" y="{y - 11}" text-anchor="middle" font-size="18">{rate:.0%}</text>',
        ]
    )
base = 328 - 260 * metrics["prevalence"]
parts.extend(
    [
        f'<path d="M40 {base}H920" stroke="#ffe0ad" stroke-width="2" stroke-dasharray="6 5"/>',
        '<text x="915" y="222" text-anchor="end" fill="#ffe0ad" font-size="16">overall 33.5%</text>',
        '<text x="48" y="368" font-size="16">Highest predicted risk</text>',
        '<text x="908" y="368" text-anchor="end" font-size="16">Lowest</text></svg>',
    ]
)
Path("deciles.svg").write_text("\n".join(parts) + "\n")
