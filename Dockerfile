# ── Stage: runtime ──────────────────────────────────────────────────────────
FROM python:3.9-slim

# Keeps Python output unbuffered (important for Docker log streaming)
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first (layer-cache friendly)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy pipeline source and data
COPY run.py       .
COPY config.yaml  .
COPY data.csv     .

# Default command — all paths relative to WORKDIR, no hard-coding
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
