FROM python:3.12-slim

# XGBoost needs the OpenMP library
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py xgboost.pkl ./

CMD gunicorn --bind 0.0.0.0:${PORT:-10000} app:app
