def serve(engine, requests, eos):
    out = [[] for _ in requests]
    for start in range(0, len(requests), engine.slots):
        active = {}
        for slot, i in enumerate(range(start, min(start + engine.slots, len(requests)))):
            out[i].append(engine.prefill(slot, requests[i][0]))
            active[slot] = i
        while active:
            slots = list(active)
            for slot, token in zip(slots, engine.decode(slots), strict=True):
                i = active[slot]
                out[i].append(token)
                if token == eos or len(out[i]) >= requests[i][1]:
                    engine.free(slot)
                    del active[slot]
    return out
