# Continuous batching scheduler for LLM serving

Implement `serve(engine, requests, eos)` in `solution.py`. The starter uses static batching: it
waits for a whole batch to finish before admitting new requests.

`requests` is a list of `(prompt, max_new)` with `max_new >= 1`. Return a list of token lists in
request order. Generation stops after `max_new` tokens or after emitting `eos`, which is included
in the output.

The engine holds one sequence per slot:

- `engine.slots`: number of slots
- `engine.prefill(slot, prompt)`: load a prompt into a free slot and return its first new token
- `engine.decode(slots)`: advance the listed occupied slots by one token and return a list of
  tokens in the same order. The cost is one step, however many slots are listed.
- `engine.free(slot)`: release a slot

Requirements:

1. Outputs match running each request alone.
2. Before every `decode`, every free slot is refilled from the queue in request order. The number
   of `decode` calls must not exceed what that policy needs.
3. Only decode unfinished requests. Every slot is free when `serve` returns.
