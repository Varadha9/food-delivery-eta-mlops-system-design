#!/bin/bash
set -e

PORT=${1:-8000}
echo "=========================================================="
echo " Starting Food Delivery ETA Prediction Stack on Port $PORT"
echo "=========================================================="

echo "1. Checking and freeing conflicting containers if needed..."
# Stop edge-cv-api if it was started by legacy system docker
if ss -tulpn | grep -q ":8000 "; then
  echo "Port 8000 occupied, freeing..."
  DOCKER_HOST=unix:///var/run/docker.sock docker stop edge-cv-api 2>/dev/null || true
fi

echo "2. Building & starting full Docker Compose stack (FastAPI + Prometheus + Grafana)..."
docker compose down 2>/dev/null || true
docker compose up -d --build

echo "3. Waiting for FastAPI service readiness on http://localhost:${PORT}/health..."
for i in {1..25}; do
  if curl -s http://localhost:${PORT}/health | grep -q "HEALTHY"; then
    echo "Service is healthy and ready!"
    break
  fi
  sleep 1
done

echo ""
echo "Health status:"
curl -s http://localhost:${PORT}/health | jq . 2>/dev/null || curl -s http://localhost:${PORT}/health
echo ""

echo "4. Executing sample ETA prediction:"
curl -s -X POST "http://localhost:${PORT}/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "distance_km": 4.5,
    "prep_time_p50_min": 18.0,
    "courier_load": 1,
    "zone_order_rate": 42.0,
    "hour_of_day": 19,
    "day_of_week": 5,
    "is_rain": 0,
    "traffic_index": 1.3,
    "time_since_accept_min": 3.0
  }' | jq . 2>/dev/null || true
echo ""

echo "=========================================================="
echo " 🚀 All Services are Live & Monitored in Docker!"
echo " 🌐 Interactive Demo UI: http://localhost:${PORT}/"
echo " 📊 Grafana Dashboard:   http://localhost:3000/d/eta-serving/food-delivery-eta-serving"
echo " 🎯 Prometheus Targets:  http://localhost:9090/targets"
echo " 📑 Swagger API Docs:    http://localhost:${PORT}/docs"
echo " 🩺 Health Check:        http://localhost:${PORT}/health"
echo "=========================================================="
