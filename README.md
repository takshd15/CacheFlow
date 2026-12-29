# CacheFlow

A cache-aware load balancer for LLM inference servers (vLLM). It sends each request to the server
that should start answering first: the one that already has the text cached, unless its queue is too
long.

## Run the demo

You need Docker. This starts the router, four mock workers and a live dashboard:

```bash
docker compose up --build
```

The dashboard is at <http://127.0.0.1:3000>. The workers are **simulated**: they answer with fake
text, as fast as a real GPU server did in our measurements. No GPU is needed.

To see something happen, open a second terminal. This part needs [uv](https://docs.astral.sh/uv/):

```bash
# two minutes of chat traffic
uv run python benchmarks/run.py --workload chat --rate 40 --count 4800 \
  --workers "4 mock containers (simulated)" --out /tmp/cacheflow_demo.csv

# meanwhile, in a third terminal: a worker dies, and comes back
docker compose kill worker-1
docker compose start worker-1
```

Stop everything with `docker compose down -v`.

All ports are only open on your own computer. The router has no password, so do not put it on the
internet.
