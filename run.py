"""
MLOps Batch Pipeline — MetaStackerBandit Technical Assessment
Computes a rolling-mean signal on OHLCV close data.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLOps rolling-signal batch job")
    parser.add_argument("--input",    required=True, help="Path to OHLCV CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path to write metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path to write log file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure root logger to write to both file and stdout."""
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler (detailed)
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler (INFO+)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_FIELDS = {"seed", "window", "version"}


def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Parse YAML config and validate required fields."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping.")

    missing = REQUIRED_CONFIG_FIELDS - cfg.keys()
    if missing:
        raise ValueError(f"Config is missing required fields: {sorted(missing)}")

    # Type checks
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"Config 'seed' must be an integer, got: {type(cfg['seed'])}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError(f"Config 'version' must be a non-empty string, got: {cfg['version']!r}")

    logger.info("Config loaded  — seed=%d | window=%d | version=%s",
                cfg["seed"], cfg["window"], cfg["version"])
    return cfg


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load CSV and validate that it is usable."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        # Read the CSV which has quoted data followed by empty fields
        with open(path, 'r', encoding='utf-8-sig') as f:
            header_line = f.readline().strip()
            columns = header_line.split(',')
            
            # Read data rows and extract quoted content
            data_rows = []
            for line in f:
                line = line.strip()
                if line:
                    # Extract content from quoted string
                    if line.startswith('"') and ',' in line:
                        # Find the closing quote and extract the quoted data
                        end_quote = line.find('"', 1)
                        if end_quote > 0:
                            quoted_data = line[1:end_quote]  # Remove quotes
                            row_values = quoted_data.split(',')
                            data_rows.append(row_values)
            
            df = pd.DataFrame(data_rows, columns=columns)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV '{input_path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Input file '{input_path}' is empty (zero rows).")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Coerce close to numeric; flag non-parseable values
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    n_bad = df["close"].isna().sum()
    if n_bad == len(df):
        raise ValueError("All values in 'close' column are non-numeric.")
    if n_bad > 0:
        logger.warning("%d non-numeric value(s) in 'close' column; they will be treated as NaN.", n_bad)

    logger.info("Dataset loaded — %d rows | %d columns | columns=%s",
                len(df), len(df.columns), list(df.columns))
    return df


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    """
    Rolling mean of 'close' with min_periods=window.
    The first (window-1) rows yield NaN; these rows receive signal=0.
    """
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()
    n_nan = rolling_mean.isna().sum()
    logger.info("Rolling mean computed — window=%d | warm-up rows (NaN)=%d", window, n_nan)
    return rolling_mean


def compute_signal(close: pd.Series, rolling_mean: pd.Series,
                   logger: logging.Logger) -> pd.Series:
    """
    signal = 1  if close > rolling_mean
    signal = 0  otherwise (including warm-up rows where rolling_mean is NaN)
    """
    signal = (close > rolling_mean).astype(int)
    # Rows where rolling_mean is NaN are treated as 0 (close > NaN is False)
    logger.info("Signal generated — 1s=%d | 0s=%d | NaN-warm-up rows set to 0",
                signal.sum(), (signal == 0).sum())
    return signal


# ---------------------------------------------------------------------------
# Metrics output
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, payload: dict, logger: logging.Logger) -> None:
    """Write metrics payload to JSON file and print to stdout."""
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Metrics written to '%s'", output_path)
    # Print to stdout as required by Docker spec
    print(json.dumps(payload, indent=2))


def error_metrics(version: str, message: str) -> dict:
    return {"version": version, "status": "error", "error_message": message}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    # Bootstrap logger first so every error path has a log
    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("Job START — input=%s | config=%s | output=%s",
                args.input, args.config, args.output)

    version = "unknown"
    t_start = time.perf_counter()

    try:
        # ── 1. Config ───────────────────────────────────────────────────────
        cfg = load_config(args.config, logger)
        version  = cfg["version"]
        seed     = cfg["seed"]
        window   = cfg["window"]

        # Set global numpy seed for reproducibility
        np.random.seed(seed)
        logger.debug("numpy random seed set to %d", seed)

        # ── 2. Dataset ──────────────────────────────────────────────────────
        df = load_dataset(args.input, logger)
        rows_processed = len(df)

        # ── 3. Rolling mean ─────────────────────────────────────────────────
        logger.info("Computing rolling mean (window=%d)…", window)
        rolling_mean = compute_rolling_mean(df, window, logger)

        # ── 4. Signal ───────────────────────────────────────────────────────
        logger.info("Generating binary signal…")
        signal = compute_signal(df["close"], rolling_mean, logger)

        # ── 5. Metrics ──────────────────────────────────────────────────────
        signal_rate = float(round(signal.mean(), 4))
        latency_ms  = int((time.perf_counter() - t_start) * 1000)

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          signal_rate,
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success",
        }

        logger.info("Metrics summary — rows_processed=%d | signal_rate=%.4f | latency_ms=%d",
                    rows_processed, signal_rate, latency_ms)

        write_metrics(args.output, metrics, logger)
        logger.info("Job END — status=success")
        logger.info("=" * 60)
        return 0

    except (FileNotFoundError, ValueError) as exc:
        latency_ms = int((time.perf_counter() - t_start) * 1000)
        logger.error("Validation/IO error: %s", exc)
        payload = error_metrics(version, str(exc))
        try:
            write_metrics(args.output, payload, logger)
        except Exception as write_exc:
            logger.error("Could not write error metrics: %s", write_exc)
        logger.info("Job END — status=error | latency_ms=%d", latency_ms)
        logger.info("=" * 60)
        return 1

    except Exception as exc:
        latency_ms = int((time.perf_counter() - t_start) * 1000)
        logger.exception("Unexpected error: %s", exc)
        payload = error_metrics(version, f"Unexpected error: {exc}")
        try:
            write_metrics(args.output, payload, logger)
        except Exception as write_exc:
            logger.error("Could not write error metrics: %s", write_exc)
        logger.info("Job END — status=error | latency_ms=%d", latency_ms)
        logger.info("=" * 60)
        return 2


if __name__ == "__main__":
    sys.exit(main())
