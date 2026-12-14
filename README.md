# eu-power-desk

Research project: point-in-time EU power data, day-ahead price forecasts and battery bidding (FCR and day-ahead) for 10 bidding zones.

## Setup

```powershell
uv sync                                   # create .venv from uv.lock
copy .env.example .env                    # then fill in the keys
uv run python -m eu_power_desk.<module>   # fcr, entsoe, energy_charts, crosscheck, ecmwf
```

## Layout

| Path | Contents |
|---|---|
| `docs/` | Requirements and design notes (local only, git-ignored) |
| `src/eu_power_desk/` | Code |
| `data/` | Downloaded and derived data (git-ignored) |

## Data and licences

- **Weather:** © 2024–2026 ECMWF. Based on data and products of the European Centre for Medium-Range Weather Forecasts (ECMWF), licensed under CC BY 4.0. Changes: cropped to Europe and aggregated per bidding zone.
- **ENTSO-E prices and regelleistung.net FCR results** are for private use. They are never committed; only forecasts and aggregated scores are published.
