"""What the benchmark asks the workers themselves, over HTTP.

Works the same for vLLM and for the mock worker, and does not depend on the router.
"""

import time
from collections.abc import Sequence

import httpx

IDLE_TIMEOUT_S = 180
MOCK_VERSION = "mock (simulated)"


def get(url: str) -> httpx.Response:
    return httpx.get(url, trust_env=False, timeout=5).raise_for_status()


def is_up(url: str) -> bool:
    try:
        return httpx.get(f"{url}/health", trust_env=False, timeout=2).is_success
    except httpx.HTTPError:
        return False


def engine(urls: Sequence[str]) -> str:
    """The version that all workers run. A mock says so itself."""
    versions = {get(f"{url}/version").json()["version"] for url in urls}
    if len(versions) > 1:
        raise SystemExit(f"the workers run different versions: {sorted(versions)}")
    return versions.pop()


def model(urls: Sequence[str]) -> str:
    models = {get(f"{url}/v1/models").json()["data"][0]["id"] for url in urls}
    if len(models) > 1:
        raise SystemExit(f"the workers serve different models: {sorted(models)}")
    return models.pop()


def metric(text: str, name: str) -> float:
    """Sum of one vLLM metric over all its labels."""
    values = [
        float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith((f"vllm:{name}{{", f"vllm:{name} "))
    ]
    if not values:
        raise SystemExit(f"no metric vllm:{name} on the worker")
    return sum(values)


def finished(urls: Sequence[str]) -> list[int]:
    """How many requests each worker has finished since it started."""
    return [
        round(metric(get(f"{url}/metrics").text, "request_success_total"))
        for url in urls
    ]


def wait_until_idle(urls: Sequence[str]) -> None:
    deadline = time.monotonic() + IDLE_TIMEOUT_S
    for url in urls:
        while True:
            text = get(f"{url}/metrics").text
            busy = metric(text, "num_requests_running")
            if busy + metric(text, "num_requests_waiting") == 0:
                break
            if time.monotonic() > deadline:
                raise SystemExit(f"{url} is still busy after {IDLE_TIMEOUT_S} s")
            time.sleep(0.2)


def clear_caches(urls: Sequence[str]) -> None:
    """Empty every prefix cache, or stop: a filled one would spoil the next run."""
    wait_until_idle(urls)
    for url in urls:
        for _ in range(20):
            reply = httpx.post(f"{url}/reset_prefix_cache", trust_env=False, timeout=30)
            if reply.status_code == 404:
                raise SystemExit(
                    f"{url} has no /reset_prefix_cache. In vLLM it is a development "
                    "endpoint: try starting it with VLLM_SERVER_DEV_MODE=1"
                )
            if reply.raise_for_status().json()["success"]:
                break
            time.sleep(0.5)  # vLLM refuses while something still uses a block
        else:
            raise SystemExit(f"{url} did not clear its cache")
