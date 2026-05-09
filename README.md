# MLOps Batch Pipeline — Rolling Signal on OHLCV Data

A minimal, production-style MLOps batch job that computes a rolling-mean trading signal on OHLCV close data. Designed for **reproducibility**, **observability**, and **Docker-first deployment**.

---

## Project Structure

```
.
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # 10 000-row OHLCV dataset
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── README.md         # This file
├── metrics.json      # Sample output from a successful run
└── run.log           # Sample log from a successful run
```

---

## Quick Start — Local Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

### 3. Inspect outputs

```bash
cat metrics.json   # structured metrics
cat run.log        # detailed timestamped log
```

---

## Docker Build & Run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container will:
1. Execute the full pipeline against the bundled `data.csv` and `config.yaml`
2. Print the final `metrics.json` to **stdout**
3. Exit with code **0** on success, non-zero on failure

### Retrieve output files from a named container

```bash
# Run with a name so you can copy files out
docker run --name mlops-run mlops-task
docker cp mlops-run:/app/metrics.json .
docker cp mlops-run:/app/run.log .
docker rm mlops-run
```

---

## Configuration (`config.yaml`)

| Field     | Type   | Description                           |
|-----------|--------|---------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility |
| `window`  | int    | Rolling mean window size (rows)       |
| `version` | string | Pipeline version tag                  |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Processing Logic

1. **Config validation** — all three fields required; type-checked.
2. **Dataset validation** — checks file existence, parseable CSV, non-empty, `close` column present.
3. **Set seed** — `numpy.random.seed(seed)` called immediately after config load.
4. **Rolling mean** — `close.rolling(window=window, min_periods=window).mean()`
   - First `window-1` rows yield `NaN` (warm-up); those rows receive **signal = 0** by design.
5. **Signal** — `1` if `close > rolling_mean`, else `0`.
6. **Metrics** — written to JSON in both success and error paths.

---

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4975,
  "latency_ms": 39,
  "seed": 42,
  "status": "success"
}
```

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Available columns: ['date', 'price']"
}
```

---

## Reproducibility

- `seed` in `config.yaml` controls `numpy.random.seed` — results are deterministic across runs on the same input data.
- All paths come from CLI flags — no hard-coded paths anywhere.

---

## Dependencies

| Package  | Version  | Purpose               |
|----------|----------|-----------------------|
| numpy    | 1.26.4   | Seed, numeric ops     |
| pandas   | 2.2.2    | CSV I/O, rolling mean |
| PyYAML   | 6.0.2    | Config parsing        |
