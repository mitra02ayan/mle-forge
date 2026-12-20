import numpy as np
import pandas as pd

COLUMNS = ["count_30d", "sum_30d", "days_since_last"]
T0 = pd.Timestamp("2026-01-01")


def days(values):
    return T0 + pd.to_timedelta(values, unit="D")


def make(seed, n_events=250, n_labels=80, entities=8):
    r = np.random.default_rng(seed)
    base = pd.DataFrame(
        {
            "event_id": np.arange(n_events),
            "entity_id": r.integers(0, entities, n_events),
            "amount": r.integers(1, 100, n_events).astype(float),
            "event_time": r.integers(0, 120, n_events),
        }
    )
    base["ingested_at"] = base["event_time"] + r.choice([0, 1, 5, 40], n_events)
    fixes = base.sample(frac=0.5, random_state=seed).copy()
    fixes["ingested_at"] += r.integers(1, 40, len(fixes))
    fixes["amount"] += 1000.0
    moved = r.random(len(fixes)) < 0.4
    fixes.loc[moved, "entity_id"] = r.integers(0, entities, moved.sum())
    shifted = r.random(len(fixes)) < 0.4
    fixes.loc[shifted, "event_time"] -= r.integers(1, 35, shifted.sum())
    events = pd.concat([base, fixes]).sample(frac=1, random_state=seed).reset_index(drop=True)
    events["event_time"] = days(events["event_time"])
    events["ingested_at"] = days(events["ingested_at"])
    labels = pd.DataFrame(
        {
            # Two entities have no events at all.
            "entity_id": r.integers(0, entities + 2, n_labels),
            "as_of": days(r.integers(0, 170, n_labels)),
            "target": r.integers(0, 2, n_labels),
        },
        index=r.permutation(n_labels) * 3 + 7,
    )
    return events, pd.concat([labels, labels.iloc[:3]])


def oracle(events, labels):
    """Replay the warehouse one label at a time."""
    versions = sorted(events.to_dict("records"), key=lambda e: e["ingested_at"])
    out = []
    for entity, as_of in zip(labels["entity_id"], labels["as_of"], strict=True):
        state = {e["event_id"]: e for e in versions if e["ingested_at"] <= as_of}
        mine = [e for e in state.values() if e["entity_id"] == entity and e["event_time"] <= as_of]
        ages = [(as_of - e["event_time"]).total_seconds() / 86400 for e in mine]
        recent = [e["amount"] for e, a in zip(mine, ages, strict=True) if a < 30]
        out.append((len(recent), float(sum(recent)), min(ages) if ages else np.nan))
    return pd.DataFrame(out, columns=COLUMNS, index=labels.index)


def compare(got, want, columns=COLUMNS):
    assert len(got) == len(want), f"{len(got)} rows, expected {len(want)}"
    for c in columns:
        a, b = got[c].to_numpy(float), want[c].to_numpy(float)
        bad = ~np.isclose(a, b, equal_nan=True)
        assert not bad.any(), f"{c}: {bad.sum()} wrong rows, first {a[bad][0]} != {b[bad][0]}"


def check_counts_and_sums(sol, seed):
    events, labels = make(seed)
    compare(sol.build_features(events, labels), oracle(events, labels), COLUMNS[:2])


def check_days_since_last(sol, seed):
    events, labels = make(seed)
    compare(sol.build_features(events, labels), oracle(events, labels), COLUMNS[2:])


def check_future_is_invisible(sol, seed):
    """Features at a date cannot change when rows ingested after it are rewritten or removed."""
    events, labels = make(seed)
    cut = T0 + pd.Timedelta(days=70)
    early = labels[labels["as_of"] <= cut]
    later = events["ingested_at"] > cut
    edited = events.copy()
    edited.loc[later, "amount"] = 1e6
    base = sol.build_features(events, early)
    compare(sol.build_features(edited, early), base)
    compare(sol.build_features(events[~later], early), base)


def check_index_and_inputs(sol, seed):
    events, labels = make(seed)
    before = events.copy(), labels.copy()
    got = sol.build_features(events, labels)
    assert list(got.columns) == COLUMNS, f"columns are {list(got.columns)}"
    assert got.index.equals(labels.index), "index or row order differs from labels"
    pd.testing.assert_frame_equal(events, before[0])
    pd.testing.assert_frame_equal(labels, before[1])
