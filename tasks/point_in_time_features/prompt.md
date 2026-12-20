# Leak-free features from late and corrected events

A repayment model looks excellent offline and fails in production. Its features use data that was
not available at prediction time. Fix `build_features(events, labels)` in `solution.py`.

`events` (pandas) has one row per version of a payment event:

- `event_id`: the same id appears again when an event is corrected
- `entity_id`, `amount`, `event_time`
- `ingested_at`: when this version reached the warehouse, often later than `event_time`.
  Unique within an `event_id`.

`labels` has `entity_id` and `as_of`, and possibly other columns.

Return a DataFrame with the same index and row order as `labels` and these columns:

- `count_30d`: number of events in the window (int)
- `sum_30d`: total amount in the window (float, 0 if none)
- `days_since_last`: days from the latest event to `as_of`, as a float, with no window limit
  (NaN if there is none)

For each label row:

1. Only versions with `ingested_at <= as_of` exist.
2. For each event, use the latest version that exists. A correction can change any field, including
   `event_time` and `entity_id`.
3. Ignore events with `event_time > as_of`.
4. The window is `as_of - 30 days < event_time <= as_of`.

Do not modify the inputs. Duplicate label rows and arbitrary label indexes are allowed.
