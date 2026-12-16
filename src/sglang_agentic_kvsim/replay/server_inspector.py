from __future__ import annotations

import asyncio
import json
import math
import re
import time
from statistics import fmean

import aiohttp

from .records import EffectiveServerConfig, PrometheusSnapshot

_SAMPLE = re.compile(
    r"sglang:(prompt_tokens_total|generation_tokens_total|cached_tokens_total|cache_hit_rate)"
    r'(?:\{((?:[^"}]|"(?:[^"\\]|\\.)*")*)\})?\s+(\S+)'
)
_LABEL = re.compile(r'(\w+)\s*=\s*"((?:[^"\\]|\\.)*)"')


def parse_prometheus_metrics(text: str, timestamp_s: float) -> PrometheusSnapshot:
    snapshot = PrometheusSnapshot(timestamp_s=timestamp_s)
    gauges = []
    for line in text.splitlines():
        match = _SAMPLE.match(line.lstrip())
        if not match:
            continue
        metric, labels, sample = match.groups()
        try:
            value = float(sample)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        if metric == "cache_hit_rate":
            gauges.append(value)
        elif metric == "cached_tokens_total":
            source = dict(_LABEL.findall(labels or "")).get("cache_source", "all")
            if source in ("device", "host", "storage", "all"):
                field = f"cached_tokens_{source}_total"
                setattr(snapshot, field, getattr(snapshot, field) + value)
        else:
            setattr(snapshot, metric, getattr(snapshot, metric) + value)
    snapshot.cache_hit_rate_gauge = fmean(gauges) if gauges else None
    return snapshot


def compute_prometheus_delta_hit_rate(
    before: PrometheusSnapshot, after: PrometheusSnapshot
) -> float | None:
    prompts = after.prompt_tokens_total - before.prompt_tokens_total
    if prompts <= 0:
        return None
    cached = after.cached_tokens_all_total - before.cached_tokens_all_total
    if not (before.cached_tokens_all_total or after.cached_tokens_all_total):
        cached = sum(
            getattr(after, name) - getattr(before, name)
            for name in (
                "cached_tokens_device_total",
                "cached_tokens_host_total",
                "cached_tokens_storage_total",
            )
        )
    return cached / prompts if cached >= 0 else None


async def inspect_server_config(
    session: aiohttp.ClientSession, base_url: str
) -> EffectiveServerConfig:
    async with session.get(f"{base_url.rstrip('/')}/get_server_info") as response:
        response.raise_for_status()
        info = await response.json()
    args = info.get("server_args") or {}
    state = (info.get("internal_states") or [{}])[0] or {}
    config = {}
    for name in EffectiveServerConfig.model_fields:
        for source in (info, args, state):
            if source.get(name) is not None:
                config[name] = source[name]
                break
    for source in (state, info, args):
        if source.get("max_total_num_tokens") is not None:
            config["max_total_tokens"] = source["max_total_num_tokens"]
            break
    policy_config = config.get("radix_eviction_policy_config")
    if isinstance(policy_config, str):
        config["radix_eviction_policy_config"] = json.loads(policy_config or "null")
    return EffectiveServerConfig.model_validate(config)


async def flush_server_cache(
    session: aiohttp.ClientSession, base_url: str, *, retries: int = 10, retry_delay_s: float = 0.1
) -> None:
    url = f"{base_url.rstrip('/')}/flush_cache"
    for attempt in range(retries):
        async with session.post(url) as response:
            if response.status == 405:
                break
            if response.status == 400 and attempt + 1 < retries:
                await asyncio.sleep(retry_delay_s)
                continue
            response.raise_for_status()
            return
    for attempt in range(retries):
        async with session.get(url) as response:
            if response.status == 400 and attempt + 1 < retries:
                await asyncio.sleep(retry_delay_s)
                continue
            response.raise_for_status()
            return


async def scrape_prometheus_snapshot(
    session: aiohttp.ClientSession, base_url: str
) -> PrometheusSnapshot:
    async with session.get(f"{base_url.rstrip('/')}/metrics") as response:
        response.raise_for_status()
        return parse_prometheus_metrics(await response.text(), time.time())
