"""One self-contained results page (HTML, no external files) built from the score tables: data/site/index.html.

Publishable numbers only: CRPS, coverage and P&L averaged over days, and the live record (stamp times, mean CRPS per day
over the zones). No ENTSO-E price, no FCR result, no forecast value is read: the inputs are score tables and decision logs.
Every number on the page comes from those tables, so a rerun after a new result updates the page.

A draft until the final test has run: the banner says so, and the output stays under data/ (never committed).

Run: uv run python -m eu_power_desk.website
"""

from __future__ import annotations

from datetime import date
from html import escape

import pandas as pd

from . import scoring
from .common import BERLIN, DATA, setup_logging, write_bytes_atomic

OUT = DATA / "site" / "index.html"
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
STRATEGIES = {
    "SP-COP-A2_WX": ("50 price scenarios, boosted trees with weather", True),
    "PTO-A2_WX": ("Single forecast, boosted trees with weather", True),
    "PTO-A4_WX": ("Single forecast, Chronos-3 with weather", True),
    "PTO-A3_NOCOV": ("Single forecast, Chronos-2 without weather", False),
    "PTO-A1": ("Single forecast, regression without weather", False),
    "FCR-MAX": ("Reserve market only, no price forecast", False),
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


def live_record(folder) -> pd.DataFrame:
    """One row per stamped live forecast: day, log, first token, margin, on time, mean CRPS per model."""
    logs = []
    for name, label in (("decision_log.csv", "Main"), ("decision_log_wx.csv", "Weather")):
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


# ---------------------------------------------------------------- page

def build(scores, live) -> str:
    """The page as one HTML string. scores, live: folders with the score tables and the live logs."""
    d = losses(scores)
    pooled = d.groupby("model").agg(crps=("loss", "mean"), n=("n", "sum"), h80=("hits_PI80", "sum"), h90=("hits_PI90", "sum"))
    crps = pooled["crps"]
    shown = [m for m in MODELS if m in crps.index]
    shown.sort(key=lambda m: -crps[m])
    best = min((m for m in shown), key=lambda m: crps[m])
    first, last = scoring.VALIDATION
    days = d["delivery_date"].nunique()

    zone = d.pivot_table(index="zone", columns="model", values="loss", aggfunc="mean")
    without, with_wx = ("A4_NOCOV", "A4_WX") if "A4_WX" in zone else ("A1", "A1_WX")  # the zone chart's pair
    zone = zone.assign(gain=1 - zone[with_wx] / zone[without]).sort_values("gain", ascending=False)
    cov = d.groupby(["zone", "model"])[["hits_PI90", "n"]].sum()
    cov = (cov["hits_PI90"] / cov["n"]).unstack()

    bat = pd.read_parquet(scores / "stochastic_summary.parquet").set_index("arm")
    diff = pd.read_parquet(scores / "stochastic_differences.parquet").set_index(["a", "b"])
    pf = bat.loc["PF", "eur_per_mw_day"]
    arms = [a for a in STRATEGIES if a in bat.index and (a == "FCR-MAX" or a.split("-")[-1] in crps.index)]
    lead = arms[0]
    wx = diff.loc[("PTO-A2_WX", "PTO-A1")]
    sp = diff.loc[("SP-COP-A2_WX", "PTO-A2_WX")]

    rec = live_record(live)
    main_days = rec[rec["kind"] == "Main"] if len(rec) else rec
    tiles = [
        (f"{100 * (1 - crps[best] / crps[NAIVE]):.0f}%", "lower error than the naive forecast", MODELS[best][0]),
        (f"{100 * pooled.loc[best, 'h90'] / pooled.loc[best, 'n']:.1f}%", "of real prices inside its 90% band", "Target: 90%"),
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
        c = ", ".join(f"{m} {v:.1f}" for m, v in r["crps"].items()) or "prices not out yet"
        live_rows.append([r["delivery_date"], r["kind"], f"{t:%d %b %H:%M}", f"{float(r['margin_s']) / 3600:.1f} h",
                          f"{r['zones_complete']}/10", c])
    live_html = (table(["Delivery day", "Forecast", "Stamped (Berlin)", "Before deadline", "Zones", "Mean error per model"],
                       live_rows) if live_rows else "<p>No live forecast yet.</p>")
    steps = "".join(f"<li><time>{t}</time><div><b>{escape(h)}</b><p>{escape(x)}</p></div></li>" for t, h, x in DAY)

    gains = int((zone["gain"] > 0).sum())
    z0, z1 = zone.index[0], zone.index[-1]
    sp_ci = f"{sp['ci_lo']:+.1f} to {sp['ci_hi']:+.1f}"
    sp_verdict = ("adds nothing measurable here" if sp["ci_lo"] <= 0 <= sp["ci_hi"] else
                  "pays off" if sp["diff_eur_mw_day"] > 0 else "costs money")
    second = shown[-2]
    newest = ""
    if ("PTO-A2_WX", "PTO-A4_WX") in diff.index:
        x = diff.loc[("PTO-A2_WX", "PTO-A4_WX")]
        tie = x["ci_lo"] <= 0 <= x["ci_hi"]
        newest = (f"<p>The most accurate forecast does not earn {'more' if tie or x['diff_eur_mw_day'] > 0 else 'less'}: with "
                  f"Chronos-3 the battery makes {bat.loc['PTO-A4_WX', 'eur_per_mw_day']:.0f} EUR, against "
                  f"{bat.loc['PTO-A2_WX', 'eur_per_mw_day']:.0f} with the boosted trees. At 07:30, when reserve is offered, the "
                  f"trees already use a weather forecast and Chronos-3 does not yet.</p>") if tie or x["diff_eur_mw_day"] > 0 else ""
    body = f"""
<p class="draft"><b>Private draft.</b> Validation results only, {first:%d %b %Y} to {last:%d %b %Y} ({days} days). The final
test on {scoring.TEST[0]:%B} to {scoring.TEST[1]:%B %Y} has not been run.</p>
<header><h1>Forecasting tomorrow's power prices, and proving it was done the day before</h1>
<p class="lede">Every day this project forecasts the 96 quarter-hour electricity prices of the next day in ten European
price zones, has the forecast timestamped by independent servers before the auction closes, and then scores it. A simulated
10&nbsp;MW battery in Germany trades on the result.</p></header>
<section class="tiles">{tile_html}</section>

<section><h2>{escape(MODELS[best][0])} is the most accurate</h2>
<p>Average forecast error over ten zones and {days} days, in EUR/MWh. It scores the whole range of predicted prices, not
only the middle (CRPS); lower is better. The best model is {100 * (1 - crps[best] / crps[second]):.0f}% ahead of the next one
shown here.</p>
{legend("Prices only", "With ECMWF weather forecast")}{model_bars}
{details(["Model", "Error, EUR/MWh", "Below naive", "In 80% band", "In 90% band"],
         [[MODELS[m][0], f"{crps[m]:.2f}", f"{100 * (1 - crps[m] / crps[NAIVE]):.1f}%",
           f"{100 * pooled.loc[m, 'h80'] / pooled.loc[m, 'n']:.1f}%", f"{100 * pooled.loc[m, 'h90'] / pooled.loc[m, 'n']:.1f}%"]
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

<section><h2>For the battery, a weather forecast pays and the cleverer optimiser does not</h2>
<p>Simulated profit of a 10&nbsp;MW / 20&nbsp;MWh battery in Germany, in EUR per MW and day. It sells grid-balancing reserve
(FCR) and trades in the day-ahead auction. The boosted trees with weather add {wx['diff_eur_mw_day']:.0f} EUR per MW and day over the
regression without weather (95% interval {wx['ci_lo']:.0f} to {wx['ci_hi']:.0f}). Planning on 50 price scenarios instead of one
forecast {sp_verdict} ({sp['diff_eur_mw_day']:+.1f} EUR, interval {sp_ci}).</p>{newest}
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
<li>All choices were made on {first:%B %Y} to {last:%B %Y}. The months after that are locked in code until the test plan is
published and timestamped, and the test runs once.</li>
<li>The {scoring.TEST[0]:%B} to {scoring.TEST[1]:%B} {scoring.TEST[1]:%Y} test covers days that have already happened. Only the
live record is a true forecast of the future.</li>
<li>Results without an effect are reported too, such as the scenario planner above.</li></ul></section>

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
.row{display:grid;grid-template-columns:250px 1fr;gap:14px;align-items:center;min-height:34px}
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
white-space:nowrap}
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
    page = build(DATA / "scores", DATA / "live")
    write_bytes_atomic(OUT, page.encode("utf-8"))
    log.info("REPORT website: %s written, %d kB", OUT.relative_to(DATA.parent).as_posix(), len(page) // 1024)


if __name__ == "__main__":
    main()
