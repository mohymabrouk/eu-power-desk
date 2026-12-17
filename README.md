# EU power desk

Probabilistic forecasts of tomorrow's electricity prices in ten European price zones, and a simulated battery that trades on them.
Every forecast uses only data that was public at the time, and every live forecast is timestamped before the auction closes.

> **Status, December 2026:** the results below come from the validation period, 1 October 2025 to 28 February 2026 (151 days),
> which was also used to choose the model. The final test on March to November 2026 is locked in code and has not been run. It runs
> once, after the [test plan](prereg/v1.yaml) is timestamped, and its result will be published here whatever it is.

## Results

| Question | Result on validation |
|---|---|
| How good is the best model? | 48% lower error than the standard naive forecast |
| Does it beat a strong classic model? | 18% lower error than a regression (LEAR-QRA) that sees the same weather. Better in all 10 zones, by 13% to 24% |
| Can its uncertainty be trusted? | 89.3% of real prices fall inside its 90% band, 78.9% inside its 80% band |
| Is it worth money to a battery? | 94.3% of the best possible profit, against 90.6% with the regression (simulated, German zone) |

Error means CRPS, which scores the whole predicted price range and not only its middle. Lower is better.

### Chronos-3 with weather is the most accurate

Average error over ten zones, in EUR/MWh:

![Average error per model in EUR/MWh: naive 19.5, boosted trees 14.8, regression 13.7, Chronos-2 13.0, regression with weather 12.4, boosted trees with weather 12.2, Chronos-3 11.9, Chronos-2 with weather 11.9, Chronos-3 with weather 10.2](assets/accuracy.svg)

Chronos-2 and Chronos-3 are Amazon's pre-trained time-series models, used as published, with no further training. The regression and
the boosted trees were trained in this project.

### How much weather helps depends on the zone

Chronos-3 error in EUR/MWh, without and with the ECMWF weather forecast:

![Chronos-3 error per zone without and with weather. The error falls by 28% in DE-LU and NL, 20% in FR, 18% in PL, 17% in SE3, 16% in SE4, 7% in NO2, 6% in AT, 4% in CZ and 2% in HU](assets/weather_by_zone.svg)

### A better forecast earns the battery more

Profit of a 10 MW / 20 MWh battery in Germany, in % of what perfect foresight would earn. It sells balancing reserve (FCR) and trades
in the day-ahead auction:

![Battery profit in % of perfect foresight: 94.3 with Chronos-3 and weather, 93.9 with 50 price scenarios, 93.1 with boosted trees and weather, 90.6 with the regression and weather, 89.3 without weather, 80.1 for reserve only](assets/battery.svg)

The gain over the regression is 9.1 EUR per MW and day (95% interval 5.6 to 13.8).

### What did not work

- **Planning on 50 price scenarios** instead of one forecast costs the battery a little: -1.2 EUR per MW and day (95% interval -2.1 to -0.1).
- **The boosted trees were too sure of themselves.** Only 77% of prices fell inside their 90% band. A correction learned from their own
  past errors brings it to 90%.
- **Weather barely helps in Hungary and Czechia** (2% and 4%).

## Why the results can be checked

- **No look-ahead.** Every input row stores the earliest time it was public. Tests fail if a model sees anything later than its decision time.
- **One test, fixed in advance.** Hypotheses, statistical tests, code hashes and stop rules are written down in
  [`prereg/v1.yaml`](prereg/v1.yaml). The code refuses to open the test period until that file is anchored in the Bitcoin blockchain.
- **Live since 16 December 2026.** A server issues forecasts every day and has them timestamped by independent authorities (RFC 3161)
  and OpenTimestamps before the 11:30 deadline. The daily files are not published yet.
- **Two separate battery programs.** One plans the trades. The other never imports the planner: it checks the battery's limits
  and recomputes the profit.

## Limits

- The test period has already happened, so only the live forecasts are truly about the future.
- Chronos-3 was published on 30 November 2026, after the test period. Its model card says the training data ends in January 2025.
  This project relies on that statement.
- The battery is optimistic: every bid is accepted, the battery does not move prices, and delivering reserve costs no energy.
- Intraday trading and the aFRR reserve market are not included, and there is no comparison with commercial forecasts.

## How it works

1. **Collect** prices, reserve results and the ECMWF weather forecast, each with the time it became public.
2. **Forecast** the 96 quarter-hour prices of tomorrow as a range (21 quantiles), in ten zones.
3. **Timestamp** the forecast before the auction closes.
4. **Bid** the simulated battery: reserve (FCR) at 07:30, day-ahead at 11:30.
5. **Score** forecasts and bids once the real prices are out.

| Step | Code in `src/eu_power_desk/` |
|---|---|
| Download | `entsoe`, `fcr`, `ecmwf`, `energy_charts` (cross-check) |
| Features | `features`, `weather`, `zones`, `calendars` |
| Models | `a0` naive, `a1` regression (LEAR-QRA), `a2` boosted trees (LightGBM), `a3` Chronos-2, `a4` Chronos-3, `recal` band correction |
| Scoring | `scoring`: CRPS, coverage, Diebold-Mariano tests, model confidence set |
| Battery | `battery` and `stochastic` plan, `settle` checks and settles |
| Final test | `final_test`: one command, one run |
| Live | `daily`, `live_weather`, `live_battery`, `stamp` |
| Results | `website`: results page and the charts above |

Zones: DE-LU, FR, NL, AT, PL, CZ, HU, SE3, SE4, NO2.

## Run it

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Everything runs on a CPU.

```bash
uv sync
uv run pytest                             # works without any data
cp .env.example .env                      # then add a free ENTSO-E API key
uv run python -m eu_power_desk.entsoe     # any module above runs like this
```

Market data is not included, so the results cannot be rebuilt from the repo alone. Each download module fetches its own source and can
be stopped and restarted. Setting up the daily server jobs is described in [deploy/README.md](deploy/README.md).

## Data and licences

- **Weather:** © 2024–2026 ECMWF. Based on data and products of the European Centre for Medium-Range Weather Forecasts (ECMWF),
  licensed under CC BY 4.0. Changes: cropped to Europe and averaged per price zone.
- **Price-zone shapes:** from entsoe-py (MIT): Natural Earth (public domain) for single-zone countries; NO2 contains data under the
  Norwegian licence for Open Government data (NLOD) 2.0 made available by NVE; SE3/SE4 drawn by the entsoe-py authors from Svenska
  kraftnät's zone map.
- **Holidays:** the `holidays` Python package (MIT).
- **Models:** [Chronos](https://github.com/amazon-science/chronos-forecasting) by Amazon (Apache 2.0).
- **Prices (ENTSO-E) and reserve results (regelleistung.net)** are used for scoring only and are never committed. The repo holds only
  code and averaged scores.

Research project, not trading advice.
