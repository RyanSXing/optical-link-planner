"""Load the public route list into `optical.link.Route` objects.

The CSV carries geography columns that the physics does not use at all; they
exist to populate the snowflaked landing-station -> region -> country hierarchy
in the warehouse. Keeping them on the same row keeps the provenance together:
one line of `data/routes.csv` is one citable route.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from optical.link import Route

ROUTES_CSV = Path(__file__).resolve().parent.parent / "data" / "routes.csv"


@dataclass(frozen=True)
class RouteRecord:
    """A route plus the geography needed to build the snowflake dimensions."""

    route: Route
    landing_a: str
    city_a: str
    region_a: str
    country_a: str
    iso3_a: str
    landing_b: str
    city_b: str
    region_b: str
    country_b: str
    iso3_b: str
    distance_basis: str
    source_url: str


def load_route_records(path: Path | str = ROUTES_CSV) -> list[RouteRecord]:
    records: list[RouteRecord] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            route = Route(
                name=row["name"],
                distance_km=float(row["distance_km"]),
                span_length_km=float(row["span_length_km"]),
                cable_type=row["cable_type"],
                landing_a=row["landing_a"],
                landing_b=row["landing_b"],
                city_a=row["city_a"],
                city_b=row["city_b"],
                country_a=row["country_a"],
                country_b=row["country_b"],
                region=row["region_a"],
                source_url=row["source_url"],
            )
            records.append(
                RouteRecord(
                    route=route,
                    landing_a=row["landing_a"],
                    city_a=row["city_a"],
                    region_a=row["region_a"],
                    country_a=row["country_a"],
                    iso3_a=row["iso3_a"],
                    landing_b=row["landing_b"],
                    city_b=row["city_b"],
                    region_b=row["region_b"],
                    country_b=row["country_b"],
                    iso3_b=row["iso3_b"],
                    distance_basis=row["distance_basis"],
                    source_url=row["source_url"],
                )
            )
    return records


def load_routes(path: Path | str = ROUTES_CSV) -> list[Route]:
    return [r.route for r in load_route_records(path)]
