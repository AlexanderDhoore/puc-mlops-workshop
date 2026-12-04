from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.forecast import calendar_features

ROOT = Path(__file__).resolve().parents[1]
MODEL = joblib.load(ROOT / "artifacts" / "jfk-tree.joblib")
app = FastAPI(title="NYC pickup forecast", docs_url=None, redoc_url=None)
app.mount("/docs-assets", StaticFiles(directory=ROOT / "frontend/vendor/swagger"), name="docs-assets")


@app.get("/docs", include_in_schema=False)
def swagger_ui():
    return get_swagger_ui_html(
        openapi_url="/openapi.json", title="NYC pickup forecast · API",
        swagger_js_url="/docs-assets/swagger-ui-bundle.js",
        swagger_css_url="/docs-assets/swagger-ui.css",
        swagger_favicon_url="data:,",
    )


@app.get("/history")
def history(zone: int = 132, day: date = date(2024, 1, 28)):
    """Recorded pickups per local hour for one January day."""
    if zone not in (132, 138, 161):
        raise HTTPException(422, 'Choose zone 132, 138 or 161.')
    if (day.year, day.month) != (2024, 1):
        raise HTTPException(422, "Choose a day in January 2024.")
    with duckdb.connect() as db:
        rows = db.execute("""
            SELECT hour(hour), pickups FROM read_parquet('/data/hours.parquet')
            WHERE zone = ? AND hour >= ? AND hour < ? ORDER BY hour
        """, [zone, day, day + timedelta(days=1)]).fetchall()
    counts = dict(rows)
    return [{"hour": hour, "pickups": counts.get(hour, 0)} for hour in range(24)]


class ForecastRequest(BaseModel):
    forecast_hour: datetime = Field(examples=["2024-01-28T22:00:00"])
    model_config = {"json_schema_extra": {"examples": [{"forecast_hour": "2024-01-28T22:00:00"}]}}


@app.post("/predict")
def predict(request: ForecastRequest):
    """Forecast JFK pickups for one local hour during the held-out week."""
    hour = request.forecast_hour
    if (hour.tzinfo is not None or hour.minute or hour.second or hour.microsecond
            or not date(2024, 1, 22) <= hour.date() <= date(2024, 1, 28)):
        raise HTTPException(422, "Choose a whole New York local hour from 22 to 28 January 2024.")
    try:
        features = calendar_features(pd.DatetimeIndex([hour]))
    except NotImplementedError as exc:
        raise HTTPException(501, str(exc)) from exc
    return {"zone": 132, "forecast_hour": hour, "predicted_pickups": float(MODEL.predict(features)[0])}


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
