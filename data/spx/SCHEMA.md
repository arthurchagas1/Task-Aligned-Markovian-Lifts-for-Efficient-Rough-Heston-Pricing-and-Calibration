# SPX option data — schema (data NOT included)

The SPX study (RQ4) calibrates the model to an end-of-day **SPX option panel from a
licensed OPRA feed**. That data is proprietary and is **not** redistributed, nor is
anything derived from it. To run the SPX study (`scripts/40_spx.sh`), supply your own
panel in the format below, here or in the folder given by `SPX_DATA` (see
`DATA_AVAILABILITY.md`).

Place two CSV files here:

```
data/spx/SPX_callOptions.csv
data/spx/SPX_putOptions.csv
```

Each file has one row per option contract per trading day, with these columns
(the loader reads exactly these):

| column       | type    | meaning                                              |
|--------------|---------|------------------------------------------------------|
| `date`       | date    | trading (observation) date, `YYYY-MM-DD`             |
| `type`       | string  | `call` or `put`                                      |
| `expiration` | date    | option expiry, `YYYY-MM-DD`                          |
| `exercise`   | float   | strike price (absolute)                              |
| `close`      | float   | end-of-day option price (used only for parity forward) |
| `volume`     | int     | contracts traded that day (liquidity filter `>0`)    |
| `UND`        | float   | underlying index level                               |
| `RFR`        | float   | annualised risk-free rate (decimal)                  |
| `IVOL`       | float   | Black–Scholes implied vol of the contract (decimal)  |

Notes:
* Maturities are computed as `(expiration - date)` in calendar days / 365.
* The forward per expiry is recovered by put–call parity from `close`; the smile
  uses `IVOL` at log-moneyness `k = log(strike / forward)`.
* Deep-ITM rows may have missing `IVOL`; they are dropped automatically.
