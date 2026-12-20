import pandas as pd


def build_features(events, labels):
    events = events.sort_values("ingested_at").drop_duplicates("event_id", keep="last")
    joined = labels.merge(events, on="entity_id", how="left")
    age = joined["as_of"] - joined["event_time"]
    recent = joined[age < pd.Timedelta(days=30)]
    grouped = recent.groupby(["entity_id", "as_of"])
    return grouped.agg(
        count_30d=("event_id", "count"),
        sum_30d=("amount", "sum"),
        days_since_last=("event_time", lambda t: 0.0),
    ).reset_index(drop=True)
