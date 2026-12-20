"""Keeps the final version of each event, then applies the cutoff."""

import numpy as np
import pandas as pd


def build_features(events, labels):
    rows = pd.DataFrame(
        {
            "row": np.arange(len(labels)),
            "entity": labels["entity_id"].to_numpy(),
            "as_of": labels["as_of"].to_numpy(),
        }
    )
    events = events.sort_values("ingested_at").drop_duplicates("event_id", keep="last")
    # Start from every event that ever belonged to the entity, then pull in all its versions:
    # a correction may have moved the event to another entity.
    ever = events[["entity_id", "event_id"]].drop_duplicates()
    pairs = rows.merge(ever, left_on="entity", right_on="entity_id").drop(columns="entity_id")
    known = pairs.merge(events, on="event_id")
    known = known[known["ingested_at"] <= known["as_of"]]
    current = known.sort_values("ingested_at").drop_duplicates(["row", "event_id"], keep="last")
    current = current[
        (current["entity_id"] == current["entity"]) & (current["event_time"] <= current["as_of"])
    ]

    age = (current["as_of"] - current["event_time"]) / pd.Timedelta(days=1)
    window = current[age < 30].groupby("row")["amount"]
    index = pd.RangeIndex(len(labels))
    out = pd.DataFrame(
        {
            "count_30d": window.size().reindex(index, fill_value=0).astype("int64"),
            "sum_30d": window.sum().reindex(index, fill_value=0.0).astype("float64"),
            "days_since_last": age.groupby(current["row"]).min().reindex(index).astype("float64"),
        }
    )
    out.index = labels.index
    return out
