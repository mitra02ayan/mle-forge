"""Leaves a slot idle for a step when a request finishes at prefill."""

from collections import deque


def serve(engine, requests, eos):
    queue = deque(range(len(requests)))
    out = [[] for _ in requests]
    active = {}

    def finished(i):
        return out[i][-1] == eos or len(out[i]) >= requests[i][1]

    while queue or active:
        for slot in range(engine.slots):
            # A request can finish at prefill, so keep filling until the slot is really busy.
            if queue and slot not in active:
                i = queue.popleft()
                out[i].append(engine.prefill(slot, requests[i][0]))
                if finished(i):
                    engine.free(slot)
                else:
                    active[slot] = i
        if not active:
            continue
        slots = list(active)
        for slot, token in zip(slots, engine.decode(slots), strict=True):
            i = active[slot]
            out[i].append(token)
            if finished(i):
                engine.free(slot)
                del active[slot]
    return out
