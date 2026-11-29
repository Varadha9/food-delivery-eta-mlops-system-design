import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["HEALTHY", "DEGRADED"]
    assert "uptime_seconds" in data

def test_single_eta_prediction_success():
    payload = {
        "order_id": "ORD-TEST-99",
        "restaurant_id": "REST-010",
        "customer_id": "CUST-500",
        "distance_km": 3.8,
        "item_count": 2,
        "cuisine_complexity": 1.2,
        "traffic_density": 0.5,
        "rain_intensity_mm": 1.0
    }
    response = client.post("/predict/eta", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["order_id"] == "ORD-TEST-99"
    assert data["total_eta_min"] > 0
    assert data["kitchen_prep_time_min"] > 0
    assert data["transit_time_min"] > 0
    assert "-" in data["estimated_arrival_window"]
    assert data["serving_mode"] in ["realtime_model", "degraded_fallback"]

def test_single_eta_validation_error():
    # Negative distance is invalid
    payload = {
        "order_id": "ORD-INVALID",
        "restaurant_id": "REST-001",
        "customer_id": "CUST-001",
        "distance_km": -5.0
    }
    response = client.post("/predict/eta", json=payload)
    assert response.status_code == 422  # Unprocessable Entity

def test_batch_eta_prediction():
    payload = {
        "orders": [
            {
                "order_id": f"ORD-B-{i}",
                "restaurant_id": "REST-005",
                "customer_id": f"CUST-{i}",
                "distance_km": 2.5 + i
            }
            for i in range(3)
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["batch_size"] == 3
    assert len(data["predictions"]) == 3

def test_prometheus_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "eta_requests_total" in response.text

def test_web_ui_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "Food Delivery ETA Predictor" in response.text
    assert "ORDER FEATURES" in response.text or "Order Features" in response.text

def test_unified_quick_predict_endpoint():
    payload = {
        "distance_km": 4.5,
        "prep_time_p50_min": 18.0,
        "courier_load": 1,
        "zone_order_rate": 42.0,
        "hour_of_day": 19,
        "day_of_week": 5,
        "is_rain": 0,
        "traffic_index": 1.3,
        "time_since_accept_min": 3.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_delivery_min"] > 0
    assert data["kpt_min"] > 0
    assert data["vtt_min"] > 0
    assert "model_version" in data
    assert "reference_estimate_min" in data

def test_stats_endpoint():
    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    assert "requests_served" in data
    assert "models" in data
    assert "xgboost" in data["models"]
