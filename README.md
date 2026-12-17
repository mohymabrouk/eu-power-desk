# eu-power-desk

Research project: point-in-time EU power data, day-ahead price forecasts and battery bidding (FCR and day-ahead) for 10 bidding zones.

## Setup

```powershell
uv sync                                   # create .venv from uv.lock
copy .env.example .env                    # then fill in the keys
uv run python -m eu_power_desk.<module>   # fcr, entsoe, energy_charts, crosscheck, ecmwf, calendars, zones, weather, features, a0, a1, a2, a3, a4, recal, battery, stochastic, final_test, website
uv run pytest                             # logic tests; data contracts run only where data/ exists
```

Model arms (validation window only until the pre-registration is stamped): `a0` seasonal naives, `a1` LEAR-QRA,
`a2` LightGBM quantiles, `a3` Chronos-2 zero-shot on CPU (downloads the pinned `amazon/chronos-2` weights, ~0.5 GB,
once), `a4` Chronos-3 small on exactly the same inputs (~0.3 GB). torch comes from PyTorch's CPU-only index. `--weather`
adds ECMWF zone weather to `a1`, `a2` and `a3` (`a4` always runs with and without it); `recal` corrects bands that are too narrow or too wide from each model's own past errors.

`battery` runs a 10 MW / 20 MWh DE-LU battery over the validation days: FCR offer first, then the day-ahead schedule
(MILP, HiGHS through scipy), on each model's median and with perfect foresight as the upper bound. `settle` checks
and settles every schedule independently of the optimiser.

`stochastic` bids the same battery from price scenarios instead of a single forecast: a Gaussian copula on each model's
past errors gives 50 weighted day-ahead paths, a first program sets the FCR offer at 07:30 and a second one the
day-ahead bid curves at 11:30. It runs next to the deterministic arms on the same forecasts, with two variants:
independent quarter-hours, and no FCR. Orders the battery cannot deliver at the realised prices are curtailed at an
imbalance cost. Finished days are kept, so a rerun only solves what is missing.

`final_test` is the one run on the locked test window. It refuses to start until the pre-registration is stamped, the code
matches its hashes. `--rehearse` runs the same code on validation days.

`website` builds a self-contained results page (`data/site/index.html`) from the aggregated score tables; it holds no prices
or FCR results.

Stamping and live jobs (needs `openssl`; Git for Windows ships one):

```powershell
uv run python -m eu_power_desk.stamp FILE             # RFC 3161 tokens (freeTSA, DigiCert, Sectigo) + OpenTimestamps
uv run python -m eu_power_desk.stamp --verify FILE    # check the tokens and the Bitcoin proof
uv run python -m eu_power_desk.daily JOB              # prices | load | fcr | forecast | bid-fcr | ... (times in daily.py)
```

Live jobs on the server (Linux, one machine only: the decision log is append-only). The systemd timers in
`deploy/systemd/` run them at Berlin times (DST handled) and serialise them with a lock file:

```bash
sudo cp deploy/systemd/eu* /etc/systemd/system/ && sudo systemctl daemon-reload
sudo systemctl enable --now eu-fcr.timer eu-load.timer eu-forecast.timer eu-prices.timer eu-score.timer \
    eu-heartbeat-check.timer
systemctl list-timers 'eu-*'                            # next runs
journalctl -u 'eu-daily@*' --since today                # what ran
```

Weather forecast: a second forecast for tomorrow (A2_WX: LightGBM quantiles with ECMWF zone weather, raw and
recalibrated) is issued in the morning, once the 00z ECMWF run is complete and before 11:30 Berlin. It has its own lock
and decision log (`decision_log_wx.csv`); if the run is late there is none, and the afternoon forecast stands. The headline
model (A4_WX: Chronos-3 with the same weather) follows three minutes later, with its own stamp and log
(`decision_log_c3.csv`).

```bash
sudo systemctl start eu-wx@seed-wx.service              # once: past forecasts the recalibration learns from
sudo systemctl start eu-wx@fit-wx.service               # first model; later ones are fitted on the first of each month
sudo systemctl enable --now eu-fit-wx.timer eu-forecast-wx.timer eu-forecast-c3.timer
journalctl -u 'eu-wx@*' --since today
```

Battery bids: every day the DE-LU battery is bid for tomorrow with both strategies (schedule on the median, and price
scenarios), FCR by 07:30 and day-ahead by 11:30 Berlin. Simulated: nothing is sent to an exchange. Each bid is a JSON file
in `data/live/bids/`, stamped before its decision time or counted as missed (`decision_log_bids.csv`). The day-ahead bid
waits for the weather forecast until 10:50 and then falls back, step by step, to simpler forecasts and finally to no
trade. The score job settles the bids on realised prices (`battery_pnl.csv`).

```bash
sudo systemctl start eu-bid@seed-bids.service           # once, after seed-wx: past forecasts behind the price scenarios
sudo systemctl enable --now eu-bid-fcr.timer eu-bid-da.timer
journalctl -u 'eu-bid@*' --since today
```

Failures Python cannot report reach Telegram through `deploy/alert.sh`: a job unit that fails for any reason
(the job never started, the lock timed out) starts `eu-alert@.service`, and a check at 16:00 alerts if the day's
heartbeat did not go out. A dead server sends nothing; that needs an outside check.

`prereg/v1.yaml` is the pre-registration draft, filled from validation results. It stays a draft until the validation work is done; the test
window opens only after its OpenTimestamps proof is in a Bitcoin block.

## Layout

| Path | Contents |
|---|---|
| `docs/` | Requirements and design notes (local only, git-ignored) |
| `src/eu_power_desk/` | Code |
| `prereg/` | Pre-registration (hypotheses, tests, kill criteria), stamped before the test run |
| `deploy/systemd/` | Timers for the live jobs on the server, failure alert, heartbeat check |
| `deploy/alert.sh` | Telegram alert from outside Python (unit failures, missing heartbeat) |
| `tests/` | Logic tests (run on every push) and data contracts (local only) |
| `data/` | Downloaded and derived data (git-ignored) |

## Data and licences

- **Weather:** © 2024–2026 ECMWF. Based on data and products of the European Centre for Medium-Range Weather Forecasts (ECMWF), licensed under CC BY 4.0. Changes: cropped to Europe and aggregated per bidding zone.
- **Bidding-zone shapes:** from entsoe-py (MIT): Natural Earth (public domain) for single-zone countries; NO2 contains data under the Norwegian licence for Open Government data (NLOD) 2.0 made available by NVE; SE3/SE4 drawn by the entsoe-py authors from Svenska kraftnät's zone map.
- **Holidays:** the `holidays` Python package (MIT).
- **ENTSO-E prices and regelleistung.net FCR results** are for private use. They are never committed; only forecasts and aggregated scores are published.
