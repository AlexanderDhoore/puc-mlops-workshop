"""Tools the chat can call against the running forecast app."""
import json
from datetime import date
from typing import Literal
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field

FORECAST_API = "http://app:8000"


def call_api(path, payload=None):
    """GET by default. Pass a dictionary to send a JSON POST."""
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(FORECAST_API + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


class HistoryHour(BaseModel):
    model_config = ConfigDict(extra="forbid")
    zone: Literal[132, 138, 161] = Field(description="JFK = 132, LaGuardia = 138, Midtown Center = 161")
    day: date = Field(description="New York local date in January 2024")
    hour: int = Field(ge=0, le=23, description="New York local hour")


def lookup_pickups(args):
    query = urlencode({"zone": args.zone, "day": args.day.isoformat()})
    rows = call_api("/history?" + query)
    row = next(row for row in rows if row["hour"] == args.hour)
    return {**args.model_dump(mode="json"), "recorded_pickups": row["pickups"]}


# Add your prediction input, handler and registry entry here.
TOOLS = {
    "lookup_pickups": (
        "Look up the observed number of pickups for one zone and hour.",
        HistoryHour,
        lookup_pickups,
    ),
}
