# Daily jobs on a server

The live jobs run on one Linux machine only, because the decision log is append-only. The systemd timers in `systemd/` start them at
Berlin times (summer time handled) and a lock file keeps them from overlapping. They need `openssl` and a filled-in `.env`.
All times and job names are in [`daily.py`](../src/eu_power_desk/daily.py).

## Forecasts

```bash
sudo cp deploy/systemd/eu* /etc/systemd/system/ && sudo systemctl daemon-reload
sudo systemctl enable --now eu-fcr.timer eu-load.timer eu-forecast.timer eu-prices.timer eu-score.timer \
    eu-heartbeat-check.timer
systemctl list-timers 'eu-*'                            # next runs
journalctl -u 'eu-daily@*' --since today                # what ran
```

## Morning forecasts with weather

Two more forecasts for tomorrow are issued once the midnight ECMWF run is complete and before 11:30 Berlin: boosted trees (A2_WX), then
the headline model Chronos-3 (A4_WX). Each has its own stamp and decision log (`decision_log_wx.csv`, `decision_log_c3.csv`). If the
weather run is late there is none, and the forecast of the afternoon before stands.

```bash
sudo systemctl start eu-wx@seed-wx.service              # once: past forecasts the band correction learns from
sudo systemctl start eu-wx@fit-wx.service               # first model; later ones are fitted on the first of each month
sudo systemctl enable --now eu-fit-wx.timer eu-forecast-wx.timer eu-forecast-c3.timer
journalctl -u 'eu-wx@*' --since today
```

## Battery bids

The German battery is bid for tomorrow with two strategies (one forecast, and price scenarios): FCR by 07:30 and day-ahead by 11:30
Berlin. This is simulated, nothing is sent to an exchange. Each bid is a JSON file, stamped before its decision time or counted as
missed (`decision_log_bids.csv`). The day-ahead bid waits for the weather forecast until 10:50, then falls back step by step to simpler
forecasts and finally to no trade. The score job settles the bids on realised prices (`battery_pnl.csv`).

```bash
sudo systemctl start eu-bid@seed-bids.service           # once, after seed-wx: past forecasts behind the price scenarios
sudo systemctl enable --now eu-bid-fcr.timer eu-bid-da.timer
journalctl -u 'eu-bid@*' --since today
```

## Stamps

```bash
uv run python -m eu_power_desk.stamp FILE               # RFC 3161 tokens (freeTSA, DigiCert, Sectigo) + OpenTimestamps
uv run python -m eu_power_desk.stamp --verify FILE      # check the tokens and the Bitcoin proof
```

## Alerts

Failures reach Telegram through `alert.sh`: a job that fails for any reason starts `eu-alert@.service`, and a check at 16:00 alerts if
the day's report did not go out. A dead server sends nothing; that needs an outside check.
