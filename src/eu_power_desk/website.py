"""One self-contained results page (HTML, no external files) built from the score tables: data/site/index.html, and the
README's three charts (assets/*.svg) from the same numbers.

Publishable numbers only: CRPS, coverage and P&L averaged over days, and the live record (stamp times, mean CRPS per day
over the zones). No ENTSO-E price, no FCR result, no forecast value is read: the inputs are score tables and decision logs.
Every number on the page comes from those tables, so a rerun after a new result updates the page.

Validation results until results/test_v1.parquet exists, the final test's from then on. The page's banner says which. The
page stays under data/ (never committed); the charts are committed.

Run: uv run python -m eu_power_desk.website
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from html import escape
from pathlib import Path

import pandas as pd

from . import scoring
from .common import BERLIN, DATA, ROOT, setup_logging, write_bytes_atomic

OUT = DATA / "site" / "index.html"
CHARTS = ROOT / "assets"
TEST_RESULTS = ROOT / "results" / "test_v1.parquet"
NAIVE = "A0_EPF"
# model -> (name on the page, uses weather); only the models found in the score tables are shown
MODELS = {
    "A0_EPF": ("Naive: repeat the last similar day", False),
    "A2": ("Boosted trees, prices only", False),
    "A1": ("Regression, prices only", False),
    "A3_NOCOV": ("Chronos-2, prices only", False),
    "A4_NOCOV": ("Chronos-3, prices only", False),
    "A3_WX": ("Chronos-2 with weather", True),
    "A4_WX": ("Chronos-3 with weather", True),
    "A1_WX": ("Regression with weather", True),
    "A2_WX_CAL": ("Boosted trees with weather, corrected bands", True),
}
LIVE_NAMES = {  # short names for the live table
    "A0": "same day last week", "A0_EPF": "naive", "A3_NOCOV": "Chronos-2, prices only",
    "A2_WX": "boosted trees", "A2_WX_CAL": "boosted trees, corrected bands", "A4_WX": "Chronos-3 with weather",
}
STRATEGIES = {
    "SP-COP-A4_WX": ("50 price scenarios, Chronos-3 with weather", True),
    "PTO-A4_WX": ("Single forecast, Chronos-3 with weather", True),
    "PTO-A2_WX": ("Single forecast, boosted trees with weather", True),
    "SP-COP-A1_WX": ("50 price scenarios, regression with weather", True),
    "PTO-A1_WX": ("Single forecast, regression with weather", True),
    "PTO-A3_NOCOV": ("Single forecast, Chronos-2 without weather", False),
    "PTO-A1": ("Single forecast, regression without weather", False),
    "FCR-MAX": ("Reserve market only, no price forecast", False),
}
BETTER_FORECAST, SCENARIOS = ("SP-COP-A4_WX", "SP-COP-A1_WX"), ("SP-COP-A4_WX", "PTO-A4_WX")  # what the text compares
CLAIMS = {  # hypothesis of the test plan -> in plain words
    "H1": "Chronos-3 with weather beats the regression with the same weather",
    "H2": "It beats the previous Chronos on the same inputs",
    "H3": "Weather lowers its error",
    "H4": "Its 80% and 90% bands are right to within 3 points in at least 8 of 10 zones",
    "H5": "The battery earns more with it than with the regression",
    "H6": "Offering reserve earns more than day-ahead trading alone",
}
SCORES = ("recal_validation_daily", "a3_weather_validation_daily", "a4_validation_daily")
DAY = [  # (Berlin time on the day before delivery, what happens)
    ("07:30", "Reserve (FCR) decision", "How much power the battery keeps free for grid balancing, per 4-hour block."),
    ("08:35", "Weather run arrives", "The midnight ECMWF forecast is complete (about 09:35 in summer). The price forecast "
                                     "follows within minutes."),
    ("11:30", "Own deadline", "Forecasts must carry an independent timestamp by now. Later ones count as missed."),
    ("12:00", "Auction closes", "The European day-ahead auction takes bids for tomorrow's 96 quarter-hours."),
    ("13:00", "Prices published", "Each forecast is then scored against the real prices."),
]


def losses(folder) -> pd.DataFrame:
    """Daily losses of the validation models, one row per (model, zone, day)."""
    parts = [pd.read_parquet(folder / f"{n}.parquet") for n in SCORES if (folder / f"{n}.parquet").exists()]
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["model", "zone", "delivery_date"])
    days = pd.Series(sorted(df["delivery_date"].unique()))
    if not days.between(*scoring.VALIDATION).all():
        raise RuntimeError("score tables hold days outside the validation window")
    return df


@dataclass
class Numbers:
    """What the page shows, from either source."""
    first: date
    last: date
    days: int
    pooled: pd.DataFrame  # model -> crps, PI80, PI90 (shares)
    zone: pd.DataFrame  # zone x model: CRPS
    band: pd.DataFrame  # zone x model: share inside the 90% band
    battery: pd.DataFrame  # arm -> eur_per_mw_day, pct_of_pf
    diff: pd.DataFrame  # (a, b) -> diff_eur_mw_day, ci_lo, ci_hi
    verdicts: list[list[str]] = field(default_factory=list)  # final test only: claim, result, verdict


def validation_numbers(folder: Path) -> Numbers:
    d = losses(folder)
    k = d.groupby("model").agg(crps=("loss", "mean"), n=("n", "sum"), PI80=("hits_PI80", "sum"), PI90=("hits_PI90", "sum"))
    hits = d.groupby(["zone", "model"])[["hits_PI90", "n"]].sum()
    return Numbers(*scoring.VALIDATION, d["delivery_date"].nunique(), k.assign(PI80=k["PI80"] / k["n"], PI90=k["PI90"] / k["n"]),
                   d.pivot_table(index="zone", columns="model", values="loss", aggfunc="mean"),
                   (hits["hits_PI90"] / hits["n"]).unstack(),
                   pd.read_parquet(folder / "stochastic_summary.parquet").set_index("arm"),
                   pd.read_parquet(folder / "stochastic_differences.parquet").set_index(["a", "b"]))


def final_numbers(path: Path) -> Numbers:
    """From the one table the final test wrote (final_test.py: table, zone, model, vs, item, metric, value)."""
    t = pd.read_parquet(path)
    wide = {name: g.pivot(index=["zone", "model", "vs", "item"], columns="metric", values="value").reset_index()
            for name, g in t.groupby("table")}
    scores = wide["scores"].rename(columns={"cov_PI80": "PI80", "cov_PI90": "PI90"})
    pooled, zones = scores[scores["zone"] == "POOLED"].set_index("model"), scores[scores["zone"] != "POOLED"]
    diff = pd.concat([wide[k] for k in ("H5", "H6", "battery_differences")]).rename(columns={"model": "a", "vs": "b"})
    verdicts = []
    for h, claim in CLAIMS.items():
        x = wide[h]
        if h in ("H1", "H2", "H3"):
            p, z = x[x["zone"] == "POOLED"].iloc[0], x[x["zone"] != "POOLED"]
            result = f"{100 * p['skill']:.1f}% lower error, clear in {z['reject'].sum():.0f} of {len(z)} zones"
            yes = p["reject"] == 1 if h == "H1" else z["reject"].all()
            verdict = "Yes" if yes else f"In {z['reject'].sum():.0f} of {len(z)} zones" if h != "H1" and z["reject"].any() else "Not shown"
        elif h == "H4":
            a = x[x["zone"] == "ALL"].iloc[0]
            result, verdict = f"{a['within']:.0f} of {len(x) - 1} zones", "Yes" if a["reject"] == 1 else "No"
        else:
            r = x.iloc[0]
            result = (f"{r['diff_eur_mw_day']:+.1f} EUR per MW and day (95% interval {r['ci_lo']:+.1f} to {r['ci_hi']:+.1f})")
            verdict = "Yes" if r["reject"] == 1 else "Not shown"
        verdicts.append([claim, result, verdict])
    return Numbers(*scoring.TEST, int(pooled["days"].max()), pooled, zones.pivot(index="zone", columns="model", values="crps"),
                   zones.pivot(index="zone", columns="model", values="PI90"), wide["battery"].set_index("model"),
                   diff.set_index(["a", "b"]), verdicts)


def live_record(folder) -> pd.DataFrame:
    """One row per stamped live forecast: day, log, first token, margin, on time, mean CRPS per model."""
    logs = []
    for name, label in (("decision_log.csv", "Afternoon before"), ("decision_log_wx.csv", "Boosted trees"),
                        ("decision_log_c3.csv", "Chronos-3")):
        if (folder / name).exists():
            logs.append(pd.read_csv(folder / name).assign(kind=label))
    if not logs:
        return pd.DataFrame()
    log = pd.concat(logs, ignore_index=True)
    log = (log[log["on_time"].astype(str) == "True"].sort_values(["delivery_date", "kind", "zones_complete", "created_ts"])
           .drop_duplicates(["delivery_date", "kind"], keep="last"))
    crps = {}
    if (folder / "scores.csv").exists():
        sc = pd.read_csv(folder / "scores.csv")
        crps = {f: g.groupby("model")["loss"].mean().to_dict() for f, g in sc.groupby("file")}
    return log.assign(crps=[crps.get(f, {}) for f in log["file"]])


# ---------------------------------------------------------------- HTML pieces

def tip(text: str) -> str:
    return f'tabindex="0" data-tip="{escape(text)}" aria-label="{escape(text)}"'


def bars(rows: list[tuple[str, float, bool, str]], top: float, fmt: str, ref: tuple[str, float] | None = None) -> str:
    """Horizontal bars: (label, value, highlighted, tooltip). ref = (name, value) as a dashed line."""
    out = []
    for label, v, on, text in rows:
        out.append(f'<div class="row"><span class="lab">{escape(label)}</span><span class="track" {tip(text)}>'
                   f'<i class="bar{" on" if on else ""}" style="width:{100 * v / top:.2f}%"></i>'
                   f'<b style="left:{100 * v / top:.2f}%">{format(v, fmt)}</b></span></div>')
    line = ""
    if ref:
        line = (f'<div class="row refrow"><span class="lab"></span><span class="track">'
                f'<em style="left:{100 * ref[1] / top:.2f}%">{escape(ref[0])} {format(ref[1], fmt)}</em></span></div>')
    style = f' style="--ref:{100 * ref[1] / top:.2f}%"' if ref else ""
    return f'<div class="chart{" hasref" if ref else ""}"{style}>{line}{"".join(out)}</div>'


def dumbbells(rows: list[tuple[str, float, float, str]], lo: float, hi: float, ticks: list[float], fmt: str,
              ref: float | None = None) -> str:
    """One line per row from a grey dot (before) to a blue dot (after)."""
    def x(v):
        return 100 * (v - lo) / (hi - lo)
    grid = "".join(f'<u style="left:{x(t):.2f}%"></u>' for t in ticks)
    mark = f'<s style="left:{x(ref):.2f}%"></s>' if ref is not None else ""
    out = [f'<div class="row dumb"><span class="lab">{escape(z)}</span><span class="track" {tip(text)}>{grid}{mark}'
           f'<i class="link" style="left:{min(x(a), x(b)):.2f}%;width:{abs(x(a) - x(b)):.2f}%"></i>'
           f'<i class="dot" style="left:{x(a):.2f}%"></i><i class="dot on" style="left:{x(b):.2f}%"></i></span></div>'
           for z, a, b, text in rows]
    axis = "".join(f'<em style="left:{x(t):.2f}%">{format(t, fmt)}</em>' for t in ticks)
    return f'<div class="chart">{"".join(out)}<div class="row axis"><span class="lab"></span><span class="track">{axis}</span></div></div>'


def legend(before: str, after: str, dot: bool = False) -> str:
    c = " dotkey" if dot else ""
    return f'<p class="legend"><span class="key{c}"></span>{escape(before)}<span class="key on{c}"></span>{escape(after)}</p>'


def table(head: list[str], rows: list[list[str]]) -> str:
    h = "".join(f"<th>{escape(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def details(head: list[str], rows: list[list[str]]) -> str:
    return f"<details><summary>Show the numbers</summary>{table(head, rows)}</details>"


# ---------------------------------------------------------------- README charts (SVG: GitHub shows no HTML charts)

SVG_STYLE = """text{font:14px system-ui,"Segoe UI",Helvetica,Arial,sans-serif;fill:#191919}.soft{fill:#5f5f5f;font-size:13px}
.num{font-weight:600}.num.in{fill:#fff}.bg{fill:#fff}.off{fill:#8c8c8c}.on{fill:#257de0}.grid{stroke:#e4e4e4}.ref{stroke:#5f5f5f;stroke-dasharray:4 3}
.link{stroke:#8c8c8c;stroke-width:2}.dot{stroke:#fff;stroke-width:2}
@media (prefers-color-scheme:dark){text{fill:#efefef}.soft{fill:#a6a6a6}.bg{fill:#191919}.off{fill:#7b7b7b}.on{fill:#338ced}
.grid{stroke:#343434}.ref{stroke:#a6a6a6}.link{stroke:#7b7b7b}.dot{stroke:#191919}}"""
WIDTH, LEFT, RIGHT = 820, 310, 760  # px: image, start and end of the plot


def svg(body: list[str], height: float, title: str, keys: tuple[str, str]) -> str:
    """The frame of every chart: background, title for screen readers, and the grey and blue keys on top."""
    second = 46 + 7.2 * len(keys[0]) + 20
    top = (f'<rect class="off" x="16" y="14" width="14" height="10" rx="2"/><text class="soft" x="36" y="24">{escape(keys[0])}</text>'
           f'<rect class="on" x="{second:.0f}" y="14" width="14" height="10" rx="2"/>'
           f'<text class="soft" x="{second + 20:.0f}" y="24">{escape(keys[1])}</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height:.0f}" width="{WIDTH}" height="{height:.0f}" '
            f'role="img"><title>{escape(title)}</title><style>{SVG_STYLE}</style>'
            f'<rect class="bg" width="{WIDTH}" height="{height:.0f}" rx="6"/>{top}{"".join(body)}</svg>\n')


def svg_bars(rows: list[tuple[str, float, bool]], top: float, fmt: str, title: str, keys: tuple[str, str],
             ref: tuple[str, float] | None = None) -> str:
    """Horizontal bars from zero: (label, value, blue)."""
    y0, out = 42 + (22 if ref else 0), []
    num = ('class="num in" text-anchor="end"', -8) if ref else ('class="num"', 8)  # inside the bar, clear of the dashed line
    for i, (label, v, on) in enumerate(rows):
        y, w = y0 + 32 * i, (RIGHT - LEFT) * v / top
        out.append(f'<text x="16" y="{y + 19}">{escape(label)}</text><path class="{"on" if on else "off"}" d="M{LEFT} {y + 5}h{w - 4:.1f}'
                   f'a4 4 0 0 1 4 4v10a4 4 0 0 1 -4 4h-{w - 4:.1f}z"/><text {num[0]} x="{LEFT + w + num[1]:.1f}" y="{y + 19}">{format(v, fmt)}</text>')
    height = y0 + 32 * len(rows) + 14
    if ref:
        x = LEFT + (RIGHT - LEFT) * ref[1] / top
        out.append(f'<line class="ref" x1="{x:.1f}" x2="{x:.1f}" y1="{y0 - 4}" y2="{height - 12}"/>'
                   f'<text class="soft" x="{x:.1f}" y="{y0 - 10}" text-anchor="end">{escape(ref[0])}</text>')
    return svg(out, height, title, keys)


def svg_dumbbells(rows: list[tuple[str, float, float]], lo: float, hi: float, ticks: list[float], title: str,
                  keys: tuple[str, str]) -> str:
    """One line per row from a grey dot to a blue dot, with the change in % at the right."""
    left, y0 = 90, 42

    def x(v):
        return left + (RIGHT - 30 - left) * (v - lo) / (hi - lo)
    end = y0 + 28 * len(rows)
    out = [f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{y0}" y2="{end}"/>'
           f'<text class="soft" x="{x(t):.1f}" y="{end + 18}" text-anchor="middle">{t:.0f}</text>' for t in ticks]
    for i, (label, a, b) in enumerate(rows):
        y = y0 + 28 * i + 14
        out.append(f'<text x="16" y="{y + 5}">{escape(label)}</text><line class="link" x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{y}" y2="{y}"/>'
                   f'<circle class="off dot" cx="{x(a):.1f}" cy="{y}" r="7"/><circle class="on dot" cx="{x(b):.1f}" cy="{y}" r="7"/>'
                   f'<text class="num" x="{WIDTH - 16}" y="{y + 5}" text-anchor="end">{f'{100 * (b / a - 1):+.0f}'.replace('-', chr(8722))}%</text>')
    return svg(out, end + 32, title, keys)


def readme_charts(n: Numbers) -> dict[str, str]:
    """File name -> SVG. Battery profit is shown as a share of perfect foresight."""
    crps, pct = n.pooled["crps"], n.battery["pct_of_pf"]
    shown = sorted((m for m in MODELS if m in crps.index), key=lambda m: -crps[m])
    arms = sorted((a for a in STRATEGIES if a in pct.index), key=lambda a: -pct[a])
    z = n.zone.assign(gain=n.zone["A4_WX"] / n.zone["A4_NOCOV"]).sort_values("gain")
    hi = 5 * -(-z[["A4_NOCOV", "A4_WX"]].max().max() // 5)
    weather = ("Prices only", "With ECMWF weather forecast")
    return {
        "accuracy.svg": svg_bars([(MODELS[m][0], crps[m], MODELS[m][1]) for m in shown], 1.08 * crps[shown].max(), ".1f",
                                 "Average forecast error per model, EUR/MWh", weather),
        "weather_by_zone.svg": svg_dumbbells([(k, r["A4_NOCOV"], r["A4_WX"]) for k, r in z.iterrows()], 5, hi,
                                             list(range(5, int(hi) + 1, 5)), "Chronos-3 error per zone, without and with weather",
                                             ("Without weather", "With weather")),
        "battery.svg": svg_bars([(STRATEGIES[a][0], pct[a], STRATEGIES[a][1]) for a in arms], 108, ".1f",
                                "Battery profit per strategy, in % of perfect foresight", weather,
                                ref=("Perfect foresight = 100", 100)),
    }


# ---------------------------------------------------------------- page

def build(scores: Path, live: Path, test: Path | None = None) -> str:
    """The page as one HTML string. scores, live: folders with the score tables and the live logs; test: the final test's
    results, used in place of the validation tables once they exist."""
    final = test is not None and test.exists()
    n = final_numbers(test) if final else validation_numbers(scores)
    pooled, crps = n.pooled, n.pooled["crps"]
    shown = [m for m in MODELS if m in crps.index]
    shown.sort(key=lambda m: -crps[m])
    best = min((m for m in shown), key=lambda m: crps[m])
    first, last, days, cov = n.first, n.last, n.days, n.band
    without, with_wx = "A4_NOCOV", "A4_WX"  # the zone chart's pair
    zone = n.zone.assign(gain=1 - n.zone[with_wx] / n.zone[without]).sort_values("gain", ascending=False)

    bat = n.battery
    pf = bat.loc["PF", "eur_per_mw_day"]
    lead = next(iter(STRATEGIES))
    arms = sorted((a for a in STRATEGIES if a in bat.index), key=lambda a: -bat.loc[a, "eur_per_mw_day"])
    fc, sp = n.diff.loc[BETTER_FORECAST], n.diff.loc[SCENARIOS]

    rec = live_record(live)
    main_days = rec[rec["kind"] == "Afternoon before"] if len(rec) else rec
    tiles = [
        (f"{100 * (1 - crps[best] / crps[NAIVE]):.0f}%", "lower error than the naive forecast", MODELS[best][0]),
        (f"{100 * pooled.loc[best, 'PI90']:.1f}%", "of real prices inside its 90% band", "Target: 90%"),
        (f"{bat.loc[lead, 'pct_of_pf']:.0f}%", "of the best possible battery profit", "Simulated, every bid accepted"),
        (f"{len(main_days)}", "live forecasts stamped on time", f"Since {main_days['delivery_date'].min()}" if len(main_days)
         else "Not started"),
    ]
    tile_html = "".join(f'<div class="tile"><b>{escape(v)}</b><span>{escape(t)}</span><small>{escape(s)}</small></div>'
                        for v, t, s in tiles)

    top = 1.12 * crps[shown].max()
    model_bars = bars([(MODELS[m][0], crps[m], MODELS[m][1],
                        f"{MODELS[m][0]}: {crps[m]:.2f} EUR/MWh, {100 * (1 - crps[m] / crps[NAIVE]):.0f}% below naive")
                       for m in shown], top, ".1f")
    hi = 5 * -(-zone[[without, with_wx]].max().max() // 5)
    zone_chart = dumbbells([(z, r[without], r[with_wx], f"{z}: {r[without]:.1f} without weather, {r[with_wx]:.1f} with weather "
                                                     f"({-100 * r['gain']:+.0f}%)") for z, r in zone.iterrows()],
                           5, hi, list(range(5, int(hi) + 1, 5)), ".0f")
    order = cov["A2_WX"].sort_values().index
    cov_chart = dumbbells([(z, 100 * cov.loc[z, "A2_WX"], 100 * cov.loc[z, "A2_WX_CAL"],
                            f"{z}: {100 * cov.loc[z, 'A2_WX']:.0f}% before, {100 * cov.loc[z, 'A2_WX_CAL']:.0f}% after")
                           for z in order], 70, 100, [70, 80, 90, 100], ".0f", ref=90)
    bat_chart = bars([(STRATEGIES[a][0], bat.loc[a, "eur_per_mw_day"], STRATEGIES[a][1],
                       f"{STRATEGIES[a][0]}: {bat.loc[a, 'eur_per_mw_day']:.0f} EUR per MW and day, "
                       f"{bat.loc[a, 'pct_of_pf']:.0f}% of the maximum") for a in arms],
                     1.12 * pf, ".0f", ref=("Maximum with perfect foresight:", pf))

    live_rows = []
    for _, r in rec.sort_values(["delivery_date", "kind"], ascending=[False, True]).head(30).iterrows() if len(rec) else ():
        t = pd.Timestamp(r["first_gen_time"]).tz_convert(BERLIN)
        c = "; ".join(f"{LIVE_NAMES.get(m, m)} {v:.1f}" for m, v in r["crps"].items()) or "prices not out yet"
        live_rows.append([r["delivery_date"], r["kind"], f"{t:%d %b %H:%M}", f"{float(r['margin_s']) / 3600:.1f} h",
                          f"{r['zones_complete']}/10", c])
    live_html = (table(["Delivery day", "Forecast", "Stamped (Berlin)", "Before deadline", "Zones", "Mean error per model"],
                       live_rows) if live_rows else "<p>No live forecast yet.</p>").replace('class="scroll"', 'class="scroll live"')
    steps = "".join(f"<li><time>{t}</time><div><b>{escape(h)}</b><p>{escape(x)}</p></div></li>" for t, h, x in DAY)

    gains = int((zone["gain"] > 0).sum())
    z0, z1 = zone.index[0], zone.index[-1]
    sp_ci = f"{sp['ci_lo']:+.1f} to {sp['ci_hi']:+.1f}"
    def pays(x) -> str:
        return ("adds nothing measurable here" if x["ci_lo"] <= 0 <= x["ci_hi"] else
                "pays off" if x["diff_eur_mw_day"] > 0 else "costs money")
    second = shown[-2]
    state = (f"Final test, {first:%d %b %Y} to {last:%d %b %Y} ({days} days that every zone has). The plan was fixed and "
             "timestamped first, and the test was run once." if final else
             f"Validation results only, {first:%d %b %Y} to {last:%d %b %Y} ({days} days). The final test on "
             f"{scoring.TEST[0]:%B} to {scoring.TEST[1]:%B %Y} has not been run.")
    verdict_html = ("<section><h2>What we claimed before the test, and what came out</h2>"
                    "<p>The plan named six claims. Each got one check, fixed in advance.</p>"
                    + table(["Claim", "Result", "Holds?"], n.verdicts).replace("<table>", '<table class="wrap">')
                    + "</section>") if final else ""
    v0, v1 = scoring.VALIDATION
    body = f"""
<p class="draft"><b>Private draft.</b> {state}</p>
<header><h1>Forecasting tomorrow's power prices, and proving it was done the day before</h1>
<p class="lede">Every day this project forecasts the 96 quarter-hour electricity prices of the next day in ten European
price zones, has the forecast timestamped by independent servers before the auction closes, and then scores it. A simulated
10&nbsp;MW battery in Germany trades on the result.</p></header>
<section class="tiles">{tile_html}</section>

{verdict_html}

<section><h2>{escape(MODELS[best][0])} is the most accurate</h2>
<p>Average forecast error over ten zones and {days} days, in EUR/MWh. It scores the whole range of predicted prices, not
only the middle (CRPS); lower is better. The best model is {100 * (1 - crps[best] / crps[second]):.0f}% ahead of the next one
shown here.</p>
{legend("Prices only", "With ECMWF weather forecast")}{model_bars}
{details(["Model", "Error, EUR/MWh", "Below naive", "In 80% band", "In 90% band"],
         [[MODELS[m][0], f"{crps[m]:.2f}", f"{100 * (1 - crps[m] / crps[NAIVE]):.1f}%",
           f"{100 * pooled.loc[m, 'PI80']:.1f}%", f"{100 * pooled.loc[m, 'PI90']:.1f}%"]
          for m in shown])}</section>

<section><h2>How much weather helps depends on the zone</h2>
<p>{escape(MODELS[with_wx][0].split(" with")[0])} without and with weather, error in EUR/MWh. Weather lowers the error in {gains} of {len(zone)} zones:
by {100 * zone.loc[z0, 'gain']:.0f}% in {z0}, but {100 * zone.loc[z1, 'gain']:.0f}% in {z1}.</p>
{legend("Without weather", "With weather", dot=True)}{zone_chart}
{details(["Zone", "Without", "With", "Change"],
         [[z, f"{r[without]:.2f}", f"{r[with_wx]:.2f}", f"{-100 * r['gain']:+.1f}%"] for z, r in zone.iterrows()])}</section>

<section><h2>One model's bands had to be corrected before they could be trusted</h2>
<p>A 90% band should contain the real price 90% of the time. The boosted-tree model was too sure of itself. Each band is now
widened by the model's own recent errors, using only prices that were already public.</p>
{legend("Before", "After correction", dot=True)}{cov_chart}
<p class="note">Share of real prices inside the 90% band, in %. Dashed line: the 90% target.</p>
{details(["Zone", "Before", "After"], [[z, f"{100 * cov.loc[z, 'A2_WX']:.1f}%", f"{100 * cov.loc[z, 'A2_WX_CAL']:.1f}%"]
                                       for z in order])}</section>

<section><h2>For the battery, the better forecast {pays(fc)}, and the cleverer optimiser {pays(sp)}</h2>
<p>Simulated profit of a 10&nbsp;MW / 20&nbsp;MWh battery in Germany, in EUR per MW and day. It sells grid-balancing reserve
(FCR) and trades in the day-ahead auction. Chronos-3 with weather makes {fc['diff_eur_mw_day']:+.1f} EUR per MW and day compared with the
regression with the same weather (95% interval {fc['ci_lo']:+.1f} to {fc['ci_hi']:+.1f}). Planning on 50 price scenarios instead of one
forecast makes {sp['diff_eur_mw_day']:+.1f} EUR (interval {sp_ci}).</p>
{legend("No weather forecast", "With weather forecast")}{bat_chart}
{details(["Strategy", "EUR per MW and day", "Share of maximum"],
         [["Perfect foresight", f"{pf:.1f}", "100%"], *[[STRATEGIES[a][0], f"{bat.loc[a, 'eur_per_mw_day']:.1f}",
                                                         f"{bat.loc[a, 'pct_of_pf']:.1f}%"] for a in arms]])}
<p class="note">Optimistic on purpose, and the same for every strategy: all bids are accepted, the battery is too small to move
prices, and delivering reserve costs no energy. Battery wear is charged at 10 EUR per MWh, with at most 1.5 full cycles a day.</p>
</section>

<section><h2>The day before delivery</h2><ol class="day">{steps}</ol></section>

<section><h2>Live record</h2>
<p>Every forecast file is hashed and timestamped by up to three independent servers (RFC 3161) and anchored in Bitcoin
(OpenTimestamps). Only forecasts stamped before 11:30 count. Mean error in EUR/MWh; a few days say nothing about quality yet.</p>
{live_html}</section>

<section><h2>What keeps the results honest</h2><ul>
<li>Every input carries the time it was first available. A test fails the build if a model sees anything later than its
decision time.</li>
<li>All choices were made on {v0:%B %Y} to {v1:%B %Y}. The months after that {"were" if final else "are"} locked in code until the
test plan {"was" if final else "is"} timestamped, and the test {"ran" if final else "runs"} once.</li>
<li>The {scoring.TEST[0]:%B} to {scoring.TEST[1]:%B} {scoring.TEST[1]:%Y} test covers days that have already happened. Only the
live record is a true forecast of the future.</li>
<li>Results without an effect are reported too.</li></ul></section>

<footer><p>Weather: &copy; {date.today().year} ECMWF, based on data and products of ECMWF (CC BY 4.0), averaged per price zone.
Prices and reserve results from ENTSO-E and regelleistung.net are used for scoring only and are not shown.
Chronos models: Amazon, Apache 2.0. Research project, not trading advice.</p></footer>"""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>EU power desk</title><style>{CSS}</style></head>
<body><main>{body}</main><div id="tip" role="status" hidden></div><script>{JS}</script></body></html>
"""


CSS = """
:root{color-scheme:light;--bg:#fff;--ink:#191919;--soft:#5f5f5f;--line:#e4e4e4;--mute:#8c8c8c;--on:#257de0;--wash:#f5f6f8}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--soft:#a6a6a6;--line:#343434;
--mute:#7b7b7b;--on:#338ced;--wash:#222325}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,"Segoe UI",sans-serif}
main{max-width:820px;margin:0 auto;padding:24px 20px 64px}
.draft{background:var(--wash);border-radius:6px;padding:10px 14px;margin:0 0 40px;font-size:14px;color:var(--soft)}
.draft b{color:var(--ink)}
h1{font-size:clamp(28px,5vw,42px);line-height:1.14;letter-spacing:-.02em;font-weight:650;margin:0 0 16px;text-wrap:balance}
.lede{font-size:18px;color:var(--soft);margin:0;max-width:64ch}
h2{font-size:22px;line-height:1.25;letter-spacing:-.01em;margin:0 0 8px;text-wrap:balance}
section{margin-top:56px}section>p,li p{max-width:68ch;margin:0 0 12px}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:24px;margin-top:40px;border-block:1px solid var(--line);padding:20px 0}
.tile b{display:block;font-size:34px;line-height:1.1;font-weight:650;letter-spacing:-.02em}
.tile span{display:block;margin-top:6px;font-size:14px;line-height:1.35}.tile small{color:var(--soft);font-size:13px}
.legend{font-size:14px;color:var(--soft);display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.key{width:14px;height:10px;border-radius:2px;background:var(--mute)}.key.on{background:var(--on);margin-left:14px}
.key.dotkey{width:10px;border-radius:50%}
.chart{position:relative;margin:8px 0 12px}
.row{display:grid;grid-template-columns:300px 1fr;gap:14px;align-items:center;min-height:34px}
.lab{font-size:14px;line-height:1.25}.track{position:relative;display:block;height:34px;border-radius:4px;outline-offset:2px}
.track:focus-visible{outline:2px solid var(--on)}
.bar{position:absolute;left:0;top:8px;height:18px;border-radius:0 4px 4px 0;background:var(--mute)}
.bar.on,.dot.on{background:var(--on)}.track:hover .bar{filter:brightness(1.1)}
.track b{position:absolute;top:5px;margin-left:8px;font-size:14px;font-weight:600}
.hasref .row:not(.refrow) .track::after{content:"";position:absolute;top:0;bottom:0;left:var(--ref);border-left:1.5px dashed var(--soft)}
.hasref .track b{margin-left:0;transform:translateX(calc(-100% - 8px));color:#fff}.refrow{min-height:24px}.refrow .track{height:24px}
.refrow em{position:absolute;right:auto;transform:translateX(-100%);white-space:nowrap;font-style:normal;font-size:13px;
color:var(--soft);padding-right:0}
.row.dumb{grid-template-columns:64px 1fr;min-height:30px}.dumb .track{height:30px}
.dumb u{position:absolute;top:0;bottom:0;border-left:1px solid var(--line)}
.dumb s{position:absolute;top:0;bottom:0;border-left:1.5px dashed var(--soft)}
.link{position:absolute;top:14px;height:2px;background:var(--mute)}
.dot{position:absolute;top:9px;width:12px;height:12px;margin-left:-6px;border-radius:50%;background:var(--mute);
box-shadow:0 0 0 2px var(--bg)}
.axis{grid-template-columns:64px 1fr;min-height:20px}.axis .track{height:20px}
.axis em{position:absolute;transform:translateX(-50%);font-style:normal;font-size:12px;color:var(--soft)}
.note{font-size:14px;color:var(--soft)}details+.note{margin-top:14px}
details{font-size:14px;margin-top:4px}summary{cursor:pointer;color:var(--soft)}summary:hover{color:var(--ink)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;margin-top:8px}
th{text-align:left;font-weight:600;color:var(--soft)}th,td{padding:7px 14px 7px 0;border-bottom:1px solid var(--line);
white-space:nowrap}.wrap td{white-space:normal;vertical-align:top}
.live td{vertical-align:top}.live td:last-child{white-space:normal;min-width:190px}
.day{list-style:none;margin:16px 0 0;padding:0}.day li{display:grid;grid-template-columns:64px 1fr;gap:14px;padding-bottom:14px}
.day time{font-variant-numeric:tabular-nums;font-weight:650}.day p{margin:0;color:var(--soft);font-size:15px}
section ul{padding-left:20px;margin:0;max-width:68ch}section ul li{margin-bottom:8px}
footer{margin-top:64px;border-top:1px solid var(--line);padding-top:16px;font-size:13px;color:var(--soft)}
#tip{position:fixed;z-index:2;max-width:280px;padding:8px 10px;border-radius:6px;background:var(--ink);color:var(--bg);
font-size:13px;line-height:1.35;pointer-events:none}
@media (max-width:640px){.tiles{grid-template-columns:1fr 1fr}.row:not(.dumb):not(.axis){grid-template-columns:1fr;gap:0}
.row:not(.dumb):not(.axis) .lab{padding-top:8px}.refrow .lab{display:none}}
"""

JS = """
const tip=document.getElementById('tip');
function show(el,x,y){tip.textContent=el.dataset.tip;tip.hidden=false;const w=tip.offsetWidth,h=tip.offsetHeight;
tip.style.left=Math.max(8,Math.min(innerWidth-w-8,x-w/2))+'px';tip.style.top=(y-h-14<8?y+18:y-h-14)+'px'}
document.querySelectorAll('[data-tip]').forEach(el=>{
el.addEventListener('pointermove',e=>show(el,e.clientX,e.clientY));
el.addEventListener('pointerleave',()=>tip.hidden=true);
el.addEventListener('focus',()=>{const r=el.getBoundingClientRect();show(el,r.left+r.width/2,r.top)});
el.addEventListener('blur',()=>tip.hidden=true)});
"""


def main() -> None:
    log = setup_logging("website")
    page = build(DATA / "scores", DATA / "live", TEST_RESULTS)
    write_bytes_atomic(OUT, page.encode("utf-8"))
    numbers = final_numbers(TEST_RESULTS) if TEST_RESULTS.exists() else validation_numbers(DATA / "scores")
    for name, chart in readme_charts(numbers).items():
        write_bytes_atomic(CHARTS / name, chart.encode("utf-8"))
    log.info("REPORT website: %s (%d kB) and the README charts written", OUT.relative_to(DATA.parent).as_posix(), len(page) // 1024)


if __name__ == "__main__":
    main()
