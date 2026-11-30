#!/usr/bin/env bash
set -e

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "Building C++17 native emotion engine..."
make -C "$ROOT_DIR/cpp_engine"

echo "Starting EmotiSense AI (Python + C++17) on http://localhost:8000 ..."
cd "$ROOT_DIR/backend"
exec "$ROOT_DIR/.venv/bin/uvicorn" app.main:app --host 0.0.0.0 --port 8000 --reload
