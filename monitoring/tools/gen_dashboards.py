#!/usr/bin/env python3
"""Generate the provisioned Grafana dashboards.

* vllm-throughput.json: our throughput overview (written from scratch).
* vllm-official.json / vllm-performance.json: upstream vLLM dashboards
  (tools/upstream/, vllm-project/vllm examples/observability) with
  server/instance/role variables injected into every vllm:* selector, so
  several instances serving the same model_name are no longer merged.

Run after editing:  python3 monitoring/tools/gen_dashboards.py
"""
import copy
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "grafana" / "dashboards"
DS = {"type": "prometheus", "uid": "${DS_PROMETHEUS}"}
F = 'job="vllm",server=~"$server",instance=~"$instance",role=~"$role"'
FL = 'job="lmcache",server=~"$server"'
FR = 'job="vllm-router",server=~"$server"'
FG = 'job="gpu",server=~"$server"'
RI = "$__rate_interval"


# --------------------------------------------------------------- variables
def ds_var():
    return {"name": "DS_PROMETHEUS", "label": "Datasource", "type": "datasource",
            "query": "prometheus", "current": {}, "hide": 0, "regex": "",
            "refresh": 1}


def q_var(name, label, query, include_all=True):
    return {"name": name, "label": label, "type": "query", "datasource": DS,
            "definition": query, "query": {"query": query, "refId": name},
            "refresh": 2, "multi": True, "includeAll": include_all,
            "allValue": ".*", "current": {"text": ["All"], "value": ["$__all"]},
            "sort": 1, "hide": 0, "options": [], "regex": ""}


def common_vars():
    return [
        ds_var(),
        q_var("server", "server", 'label_values(vllm:num_requests_running{job="vllm"}, server)'),
        q_var("role", "role", 'label_values(vllm:num_requests_running{job="vllm",server=~"$server"}, role)'),
        q_var("instance", "instance",
              'label_values(vllm:num_requests_running{job="vllm",server=~"$server",role=~"$role"}, instance)'),
    ]


# ------------------------------------------------------------------ panels
_id = [0]


def nid():
    _id[0] += 1
    return _id[0]


def tgt(expr, legend="", ref="A", instant=False, interval=None, fmt=None):
    t = {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref,
         "range": not instant, "instant": instant}
    if fmt:
        t["format"] = fmt
    if interval:
        t["interval"] = interval
    return t


def ts(title, targets, x, y, w=12, h=10, unit="short", desc="", stack=False,
       bars=False, decimals=None, minv=0, maxv=None, bold_names=("total",),
       legend_place="bottom", color_map=None):
    defaults = {"unit": unit, "min": minv,
                "custom": {"drawStyle": "bars" if bars else "line",
                           "lineInterpolation": "linear" if (stack or bars) else "smooth",
                           "fillOpacity": 85 if stack else (75 if bars else 15),
                           "gradientMode": "none" if (stack or bars) else "opacity",
                           "lineWidth": 1 if (stack or bars) else 2,
                           "showPoints": "never", "spanNulls": False,
                           "stacking": {"mode": "normal" if stack else "none"}}}
    if maxv is not None:
        defaults["max"] = maxv
    if decimals is not None:
        defaults["decimals"] = decimals
    overrides = [
        {"matcher": {"id": "byName", "options": name},
         "properties": [{"id": "custom.lineWidth", "value": 3},
                        {"id": "custom.fillOpacity", "value": 0},
                        {"id": "custom.stacking", "value": {"mode": "none"}}]}
        for name in bold_names
    ]
    for name, color in (color_map or {}).items():
        overrides.append(
            {"matcher": {"id": "byName", "options": name},
             "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": color}}]}
        )
    return {"id": nid(), "type": "timeseries", "title": title, "description": desc,
            "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "targets": [tgt(*t) if isinstance(t, tuple) else t for t in targets],
            "fieldConfig": {"defaults": defaults, "overrides": overrides},
            "options": {"legend": {"displayMode": "table", "placement": legend_place,
                                   "calcs": ["mean", "max", "lastNotNull"]},
                        "tooltip": {"mode": "multi", "sort": "desc"}}}


def stat(title, expr, x, y, w=4, h=4, unit="short", desc="", decimals=None,
         instant=False, color="blue", thresholds=None, graph=True):
    if thresholds is not None:
        d = {"unit": unit,
             "color": {"mode": "thresholds"},
             "thresholds": {"mode": "absolute", "steps": thresholds}}
    else:
        d = {"unit": unit, "color": {"mode": "fixed", "fixedColor": color}}
    if decimals is not None:
        d["decimals"] = decimals
    return {"id": nid(), "type": "stat", "title": title, "description": desc,
            "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "targets": [tgt(expr, "", "A", instant)],
            "fieldConfig": {"defaults": d, "overrides": []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"], "values": False},
                        "colorMode": "value",
                        "graphMode": "area" if (graph and not instant) else "none",
                        "textMode": "value"}}


def row(title, y, collapsed=False, panels=None):
    return {"id": nid(), "type": "row", "title": title, "collapsed": collapsed,
            "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": panels or []}


def text(content, x, y, w=24, h=5):
    return {"id": nid(), "type": "text", "title": "Accounting & Metric Definitions",
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "options": {"mode": "markdown", "content": content}}


def table(title, targets, x, y, w=24, h=8, unit="short"):
    return {"id": nid(), "type": "table", "title": title, "datasource": DS,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "targets": targets,
            "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
            "transformations": [
                {"id": "merge"},
                {"id": "organize", "options": {
                    "excludeByName": {"Time": True},
                    "renameByName": {"Value #A": "generation tokens",
                                     "Value #B": "prompt tokens",
                                     "Value #C": "prompt computed locally",
                                     "Value #D": "prompt from local prefix cache",
                                     "Value #E": "prompt from external KV",
                                     "Value #F": "finished requests"}}}],
            "options": {"showHeader": True, "footer": {"show": True,
                        "reducer": ["sum"], "fields": ""}}}


GEN = f'vllm:generation_tokens_total{{{F},role!="prefill"}}'
PROMPT = f'vllm:prompt_tokens_total{{{F},role!="prefill"}}'
LOCAL_COMPUTE = f'vllm:prompt_tokens_by_source_total{{{F},source="local_compute"}}'
REQ = f'vllm:request_success_total{{{F},role!="prefill"}}'

NOTE = """**PD + Prefill-Bypass Accounting (matches router-returned `usage`, no double counting)**: every target carries a `role` label (`prefill` / `decode` / `unified`, inferred from `VLLM_METRICS_TARGETS` or set via `;role=`).
Every user request completes on `decode` (or `unified`), including requests that bypass `prefill` via KVEvents / short-prompt routing, so:
- **Generation tokens, user prompt tokens & finished requests**: exclude `role="prefill"`.
- **Uncached prompt compute (`local_compute`)**: summed across all roles (`prefill` + `decode` + `unified`, no overlap).
- **Effective cached prompt tokens & total cache hit rate**: `user_prompt(role!=prefill) - local_compute(all roles)`, matching router-reported `cached_tokens`.
- **LMCache L1 / L2 historical hits**: `external_kv_transfer` on `role!="decode"` (excludes intra-request `prefill -> decode` handoff), split by `lmcache_mp_lookup_hit_{l1,l2}_tokens_total` share.

**DSpark Speculative Decoding (step-weighted, not per-request average)**:
- **Mean accepted length (tok/step)** = `1 + rate(accepted_tokens) / rate(drafts)` (true step-weighted committed tokens per decode step).
- **Mean K (verified)** = `rate(verified_tokens) / rate(drafts)` (average adaptive verification depth `K`).
- **Per-position acceptance (pos 1..5)** = `rate(accepted_per_pos[i]) / rate(verified_per_pos[i])` (normalized by actual verified steps at each position, accurate under adaptive `K`)."""


def throughput():
    _id[0] = 0
    p = []
    y = 0

    # ================================================================ 1. Overview KPIs
    p.append(row("Overview (filtered by server / role / instance)", y)); y += 1
    # Row 1: Live Throughput & Cache (4 wide cards, w=6 each)
    cache_hit_rate = (
        f"clamp_min((sum(rate({PROMPT}[{RI}])) - sum(rate({LOCAL_COMPUTE}[{RI}])))"
        f" / sum(rate({PROMPT}[{RI}])), 0)"
    )
    p += [
        stat("Generation tokens/s", f"sum(rate({GEN}[{RI}]))", 0, y, w=6,
             unit="none", decimals=1, color="green", desc="sum over role!=prefill"),
        stat("Prompt tokens/s", f"sum(rate({PROMPT}[{RI}]))", 6, y, w=6,
             unit="none", decimals=1, color="blue",
             desc="sum over role!=prefill (all user prompts, incl. prefill bypass)"),
        stat("Uncached prompt tokens/s",
             f"sum(rate({LOCAL_COMPUTE}[{RI}]))",
             12, y, w=6, unit="none", decimals=1, color="orange",
             desc="all roles, source=local_compute (prefill + decode bypass compute)"),
        stat("Total cache hit rate",
             cache_hit_rate,
             18, y, w=6, unit="percentunit", decimals=1,
             thresholds=[{"color": "red", "value": None},
                         {"color": "yellow", "value": 0.5},
                         {"color": "green", "value": 0.8}],
             desc="effective cached / total user prompt tokens = 1 - local_compute(all) / prompt(role!=prefill)"),
    ]
    y += 4
    # Row 2: Concurrency, DSpark & KV Pools (6 spacious cards)
    p += [
        stat("Running", f"sum(vllm:num_requests_running{{{F}}})", 0, y, w=3,
             decimals=0, color="super-light-blue"),
        stat("Waiting", f'sum(vllm:num_requests_waiting_by_reason{{{F},reason="capacity"}})', 3, y, w=3,
             decimals=0,
             thresholds=[{"color": "green", "value": None},
                         {"color": "yellow", "value": 1},
                         {"color": "red", "value": 8}],
             desc="requests waiting for capacity (excludes async external KV fetch)"),
        stat("DSpark accepted len",
             f"1 + sum(rate(vllm:spec_decode_num_accepted_tokens_total{{{F}}}[{RI}])) / sum(rate(vllm:spec_decode_num_drafts_total{{{F}}}[{RI}]))",
             6, y, w=5, unit="none", decimals=2, color="purple",
             desc="step-weighted tokens/step = 1 + accepted/drafts"),
        stat("DSpark mean K",
             f"sum(rate(vllm:spec_decode_num_verified_tokens_total{{{F}}}[{RI}])) / sum(rate(vllm:spec_decode_num_drafts_total{{{F}}}[{RI}]))",
             11, y, w=4, unit="none", decimals=2, color="semi-dark-purple",
             desc="step-weighted adaptive verified K = verified_tokens/drafts"),
        stat("GPU KV usage", f"max(vllm:kv_cache_usage_perc{{{F}}})",
             15, y, w=4, unit="percentunit", decimals=1,
             thresholds=[{"color": "green", "value": None},
                         {"color": "yellow", "value": 0.75},
                         {"color": "red", "value": 0.9}]),
        stat("LMCache L1 usage", f"max(lmcache_mp_l1_usage_ratio{{{FL}}})",
             19, y, w=5, unit="percentunit", decimals=1,
             thresholds=[{"color": "green", "value": None},
                         {"color": "yellow", "value": 0.85},
                         {"color": "red", "value": 0.95}]),
    ]
    y += 4
    # Row 3: Range Totals & System Health (6 equal cards, w=4 each)
    p += [
        stat("Generation tokens", f"sum(increase({GEN}[$__range]))",
             0, y, w=4, unit="short", instant=True, color="green",
             desc="total over dashboard time range (role!=prefill)"),
        stat("User prompt tokens", f"sum(increase({PROMPT}[$__range]))",
             4, y, w=4, unit="short", instant=True, color="blue",
             desc="total over dashboard time range (role!=prefill, incl. prefill bypass)"),
        stat("Cached prompt tokens",
             f"clamp_min(sum(increase({PROMPT}[$__range])) - sum(increase({LOCAL_COMPUTE}[$__range])), 0)",
             8, y, w=4, unit="short", instant=True, color="light-blue",
             desc="effective cached prompt tokens over time range = user prompt(role!=prefill) - local_compute(all)"),
        stat("Finished requests", f"sum(increase({REQ}[$__range]))",
             12, y, w=4, instant=True, color="blue",
             desc="total over dashboard time range (role!=prefill)"),
        stat("Min GPU free VRAM", f"min(nvidia_smi_memory_free_bytes{{{FG}}})",
             16, y, w=4, unit="bytes", decimals=0,
             thresholds=[{"color": "red", "value": None},
                         {"color": "yellow", "value": 209715200},
                         {"color": "green", "value": 335544320}],
             desc="min free VRAM across GPUs (<200 MiB red, <320 MiB yellow)"),
        stat("Targets up", f"sum(up{{{F}}}) / count(up{{{F}}})", 20, y, w=4,
             unit="percentunit", decimals=0, graph=False,
             thresholds=[{"color": "red", "value": None},
                         {"color": "yellow", "value": 0.5},
                         {"color": "green", "value": 0.99}]),
    ]
    y += 4

    # ======================================================= 2. Core Metrics (Top)
    prompt_total = f'sum(rate({PROMPT}[{RI}]))'
    uncached_rate = f'sum(rate({LOCAL_COMPUTE}[{RI}]))'
    ext_prompt = f'(sum(rate(vllm:prompt_tokens_by_source_total{{{F},role!="decode",source="external_kv_transfer"}}[{RI}])) or vector(0))'
    l2_share = f'((sum(rate(lmcache_mp_lookup_hit_l2_tokens_total{{{FL}}}[{RI}])) / clamp_min(sum(rate(lmcache_mp_lookup_hit_tokens_total{{{FL}}}[{RI}])), 1)) or vector(0))'
    p.append(row("Core Metrics (Throughput · Cache · Concurrency · DSpark)", y)); y += 1
    p += [
        ts("Generation tokens/s", [
            (f"sum by (instance) (rate(vllm:generation_tokens_total{{{F}}}[{RI}]))", "{{instance}}", "A"),
            (f"sum(rate({GEN}[{RI}]))", "total", "B")],
           0, y, w=12, unit="none",
           desc="per instance (all roles); total excludes role=prefill"),
        ts("Prompt tokens/s breakdown (Uncached + LMCache L2/L1 + GPU cache)", [
            (uncached_rate, "uncached (local_compute)", "A"),
            (f"({ext_prompt}) * {l2_share}", "LMCache L2 (NVMe)", "B"),
            (f"({ext_prompt}) * (1 - {l2_share})", "LMCache L1 (RAM)", "C"),
            (f"clamp_min(({prompt_total}) - ({uncached_rate}) - ({ext_prompt}), 0)",
             "GPU cache", "D")],
           12, y, w=12, unit="none", stack=True,
           bold_names=(),
           color_map={
               "uncached (local_compute)": "#F2495C",
               "LMCache L2 (NVMe)": "#FF9830",
               "LMCache L1 (RAM)": "#5794F2",
               "GPU cache": "#73BF69",
           },
           desc="exact additive breakdown matching router usage: uncached (all roles) + LMCache L2/L1 (role!=decode) + effective GPU cache = total user prompts (role!=prefill)"),
    ]
    y += 10
    p += [
        ts("Cache hit rate (Total / GPU / LMCache L1 & L2)", [
            (cache_hit_rate, "total cache hit", "A"),
            (f"sum by (instance) (rate(vllm:prefix_cache_hits_total{{{F}}}[{RI}])) / sum by (instance) (rate(vllm:prefix_cache_queries_total{{{F}}}[{RI}]))",
             "{{instance}} GPU cache", "B"),
            (f"sum by (instance) (rate(lmcache_mp_lookup_hit_tokens_total{{{FL}}}[{RI}])) / sum by (instance) (rate(lmcache_mp_lookup_requested_tokens_total{{{FL}}}[{RI}]))",
             "{{instance}} LMCache total", "C"),
            (f"sum by (instance) (rate(lmcache_mp_lookup_hit_l1_tokens_total{{{FL}}}[{RI}])) / sum by (instance) (rate(lmcache_mp_lookup_requested_tokens_total{{{FL}}}[{RI}]))",
             "{{instance}} LMCache L1", "D"),
            (f"sum by (instance) (rate(lmcache_mp_lookup_hit_l2_tokens_total{{{FL}}}[{RI}])) / sum by (instance) (rate(lmcache_mp_lookup_requested_tokens_total{{{FL}}}[{RI}]))",
             "{{instance}} LMCache L2", "E")],
           0, y, w=12, unit="percentunit", maxv=1,
           bold_names=("total cache hit",),
           desc="total user cache hit rate + GPU prefix cache + LMCache L1/L2 lookup hit rates"),
        ts("Running / Waiting requests", [
            (f"sum by (instance) (vllm:num_requests_running{{{F}}})", "{{instance}} running", "A"),
            (f'sum by (instance) (vllm:num_requests_waiting_by_reason{{{F},reason="capacity"}})', "{{instance}} waiting", "B")],
           12, y, w=12, decimals=0,
           desc="running requests and capacity-queued waiting requests (excludes async KV fetch)"),
    ]
    y += 10
    p += [
        ts("DSpark mean accepted length vs 1+K ceiling (step-weighted)", [
            (f"1 + sum by (instance) (rate(vllm:spec_decode_num_accepted_tokens_total{{{F}}}[{RI}])) / sum by (instance) (rate(vllm:spec_decode_num_drafts_total{{{F}}}[{RI}]))",
             "{{instance}} mean accepted len (tok/step)", "A"),
            (f"1 + sum by (instance) (rate(vllm:spec_decode_num_verified_tokens_total{{{F}}}[{RI}])) / sum by (instance) (rate(vllm:spec_decode_num_drafts_total{{{F}}}[{RI}]))",
             "{{instance}} mean max len (1+K)", "B")],
           0, y, w=12, unit="none", decimals=2,
           desc="step-weighted: accepted len = 1 + accepted/drafts (green) is always <= verified ceiling = 1 + verified/drafts (yellow); the gap is rejected draft tokens/step"),
        ts("DSpark acceptance rate by draft position (pos 1..5)", [
            (f'sum by (instance) (rate(vllm:spec_decode_num_accepted_tokens_per_pos_total{{{F},position="{pos}"}}[{RI}])) / sum by (instance) (rate(vllm:spec_decode_num_verified_tokens_per_pos_total{{{F},position="{pos}"}}[{RI}]))',
             f"{{{{instance}}}} pos {pos + 1}", "ABCDE"[pos])
            for pos in range(5)],
           12, y, w=12, unit="percentunit", maxv=1,
           desc="per-position acceptance = accepted_per_pos / verified_per_pos (accurate under adaptive K)"),
    ]
    y += 10

    # ============================================= 3. KV Pools (GPU + LMCache)
    p.append(row("KV Pool Usage (GPU + LMCache)", y)); y += 1
    p += [
        ts("KV pool usage (GPU KV + LMCache L1)", [
            (f"max by (instance) (vllm:kv_cache_usage_perc{{{F}}})", "GPU KV {{instance}}", "A"),
            (f"max by (instance) (lmcache_mp_l1_usage_ratio{{{FL}}})", "LMCache L1 {{instance}}", "B")],
           0, y, w=12, unit="percentunit", maxv=1,
           desc="GPU KV pool usage ratio + LMCache L1 RAM pool usage ratio"),
        ts("LMCache L1 / L2 capacity used", [
            (f"max by (instance) (lmcache_mp_l1_memory_usage_bytes{{{FL}}})", "{{instance}} L1 RAM", "A"),
            (f"max by (instance) (lmcache_mp_l2_usage_bytes{{{FL}}})", "{{instance}} L2 NVMe", "B")],
           12, y, w=12, unit="bytes",
           desc="LMCache L1 RAM and L2 NVMe storage bytes used"),
    ]
    y += 10

    # ======================================================= 4. Throughput Details
    p.append(row("Throughput Details (per instance)", y)); y += 1
    p += [
        ts("Prompt tokens/s by source (stacked per instance)", [
            (f"sum by (instance, source) (rate(vllm:prompt_tokens_by_source_total{{{F}}}[{RI}]))",
             "{{instance}} {{source}}", "A")], 0, y, w=12, unit="none", stack=True,
           desc="raw per-instance breakdown (all roles; in PD, non-bypassed prompts are reported by both prefill and decode)"),
        ts("Finished requests/s", [
            (f"sum by (instance) (rate(vllm:request_success_total{{{F}}}[{RI}]))", "{{instance}}", "A"),
            (f"sum(rate({REQ}[{RI}]))", "total", "B"),
            (f'sum by (finished_reason) (rate({REQ[:-1]},finished_reason!~"stop|length"}}[{RI}]))',
             "total {{finished_reason}}", "C")], 12, y, w=12, unit="reqps"),
    ]
    y += 10
    p += [
        ts("Per-request decode speed (tok/s/req)", [
            (f"sum by (instance) (rate(vllm:generation_tokens_total{{{F},role!=\"prefill\"}}[{RI}])) / clamp_min(sum by (instance) (vllm:num_requests_running{{{F},role!=\"prefill\"}}), 1)",
             "{{instance}}", "A")], 0, y, w=8, unit="none", decimals=1,
           desc="generation tokens/s divided by running requests"),
        ts("External (LMCache / KV connector) hit rate (vLLM view)", [
            (f"sum by (instance) (rate(vllm:external_prefix_cache_hits_total{{{F}}}[{RI}])) / sum by (instance) (rate(vllm:external_prefix_cache_queries_total{{{F}}}[{RI}]))",
             "{{instance}}", "A")], 8, y, w=8, unit="percentunit", maxv=1),
        ts("DSpark overall draft acceptance (accepted / verified)", [
            (f"sum by (instance) (rate(vllm:spec_decode_num_accepted_tokens_total{{{F}}}[{RI}])) / sum by (instance) (rate(vllm:spec_decode_num_verified_tokens_total{{{F}}}[{RI}]))",
             "{{instance}}", "A")], 16, y, w=8, unit="percentunit", maxv=1),
    ]
    y += 10

    # ======================================================= 5. Latency
    p.append(row("Latency (per instance)", y)); y += 1
    for i, (name, metric) in enumerate([("TTFT", "time_to_first_token_seconds"),
                                         ("ITL (inter-token)", "inter_token_latency_seconds"),
                                         ("E2E request latency", "e2e_request_latency_seconds"),
                                         ("Queue time", "request_queue_time_seconds")]):
        p.append(ts(f"{name} p50 / p90 / p99", [
            (f"histogram_quantile({q}, sum by (le, instance) (rate(vllm:{metric}_bucket{{{F}}}[{RI}])))",
             f"{{{{instance}}}} p{int(float(q)*100)}", "ABC"[k])
            for k, q in enumerate(["0.5", "0.9", "0.99"])], (i % 2) * 12, y, unit="s"))
        if i % 2:
            y += 10

    # ======================================================= 6. Cumulative Tokens
    p.append(row("Cumulative Token Totals", y)); y += 1
    p += [
        ts("Generation tokens per hour", [
            tgt(f"sum by (instance) (increase({GEN}[1h]))", "{{instance}}", "A", interval="1h")],
           0, y, w=8, unit="short", stack=True, bars=True, desc="role!=prefill"),
        ts("Generation tokens per day (last 30d)", [
            tgt(f"sum by (instance) (increase({GEN}[1d]))", "{{instance}}", "A", interval="1d")],
           8, y, w=8, unit="short", stack=True, bars=True,
           desc="fixed 30d window, 1d steps; role!=prefill"),
        ts("User prompt tokens per day (last 30d)", [
            tgt(f"sum by (instance) (increase({PROMPT}[1d]))", "{{instance}}", "A", interval="1d")],
           16, y, w=8, unit="short", stack=True, bars=True,
           desc="fixed 30d window, 1d steps; role!=prefill (all user prompts, incl. prefill bypass)"),
    ]
    p[-2]["timeFrom"] = p[-1]["timeFrom"] = "30d"
    y += 10
    p.append(table("Range Totals (dashboard time range, per instance)", [
        tgt(f"sum by (instance, role) (increase(vllm:generation_tokens_total{{{F}}}[$__range]))", "", "A", True, fmt="table"),
        tgt(f"sum by (instance, role) (increase(vllm:prompt_tokens_total{{{F}}}[$__range]))", "", "B", True, fmt="table"),
        tgt(f'sum by (instance, role) (increase(vllm:prompt_tokens_by_source_total{{{F},source="local_compute"}}[$__range]))', "", "C", True, fmt="table"),
        tgt(f'sum by (instance, role) (increase(vllm:prompt_tokens_by_source_total{{{F},source="local_cache_hit"}}[$__range]))', "", "D", True, fmt="table"),
        tgt(f'sum by (instance, role) (increase(vllm:prompt_tokens_by_source_total{{{F},source="external_kv_transfer"}}[$__range]))', "", "E", True, fmt="table"),
        tgt(f"sum by (instance, role) (increase(vllm:request_success_total{{{F}}}[$__range]))", "", "F", True, fmt="table"),
    ], 0, y, h=9, unit="short"))
    y += 10

    # ========================================= 7. vllm-router / LMCache / GPU
    p.append(row("vllm-router / LMCache / GPU (optional jobs)", y)); y += 1
    p += [
        ts("LMCache load throughput (L0↔L1 / L2, GB/s)", [
            (f"sum by (instance) (rate(lmcache_mp_l0_l1_load_throughput_GB_per_second_sum{{{FL}}}[{RI}])) / sum by (instance) (rate(lmcache_mp_l0_l1_load_throughput_GB_per_second_count{{{FL}}}[{RI}]))",
             "{{instance}} L0↔L1 load", "A"),
            (f"sum by (instance) (rate(lmcache_mp_l2_load_throughput_GB_per_second_sum{{{FL}}}[{RI}])) / sum by (instance) (rate(lmcache_mp_l2_load_throughput_GB_per_second_count{{{FL}}}[{RI}]))",
             "{{instance}} L2 NVMe load", "B")],
           0, y, w=8, unit="GBytess", decimals=2),
        ts("LMCache L1 eviction rate (chunks/s)", [
            (f"sum by (instance) (rate(lmcache_mp_l1_evicted_chunks_total{{{FL}}}[{RI}]))",
             "{{instance}} evicted", "A")],
           8, y, w=8, unit="short", decimals=2),
        ts("Router healthy pods", [
            (f"max by (instance) (vllm:healthy_pods_total{{{FR}}})", "{{instance}} healthy pods", "A")],
           16, y, w=8, decimals=0),
    ]
    y += 10
    p += [
        ts("GPU free VRAM", [
            (f"nvidia_smi_memory_free_bytes{{{FG}}}", "{{instance}} {{uuid}}", "A")],
           0, y, w=8, unit="bytes", legend_place="bottom",
           desc="per-GPU free VRAM (watch for low headroom)"),
        ts("GPU utilization (nvidia-smi exporter)", [
            (f"nvidia_smi_utilization_gpu_ratio{{{FG}}}", "{{instance}} {{uuid}}", "A")],
           8, y, w=8, unit="percentunit", maxv=1, legend_place="bottom"),
        ts("GPU power", [
            (f"nvidia_smi_power_draw_watts{{{FG}}}", "{{instance}} {{uuid}}", "A")],
           16, y, w=8, unit="watt", legend_place="bottom"),
    ]
    y += 10

    # ======================================================= 8. Collapsed Accounting Note
    p.append(row("Accounting & Metric Definitions (click to expand)", y, collapsed=True,
                 panels=[text(NOTE, 0, y + 1, w=24, h=6)]))

    return {"uid": "vllm-throughput", "title": "vLLM Throughput Overview",
            "tags": ["vllm"], "timezone": "browser", "schemaVersion": 41,
            "editable": False, "graphTooltip": 1, "refresh": "30s",
            "time": {"from": "now-6h", "to": "now"},
            "templating": {"list": common_vars()}, "annotations": {"list": []},
            "panels": p}


# --------------------------------------------------------------- upstream
SEL = re.compile(r"(vllm:[a-zA-Z0-9_:]+)(\{([^}]*)\})?")


def inject(expr):
    def rep(m):
        inner = (m.group(3) or "").strip()
        inner = re.sub(r'model_name="\$model_name"', 'model_name=~"$model_name"', inner)
        inner = re.sub(r'model_name=~"\$Deployment_id"', 'model_name=~"$model_name"', inner)
        return f"{m.group(1)}{{{F}{',' + inner if inner else ''}}}"
    expr = SEL.sub(rep, expr)
    # keep instances apart in aggregations
    expr = re.sub(r"sum by ?\(le\)", "sum by (le, instance)", expr)
    expr = re.sub(r"sum by ?\(le, model_name\)", "sum by (le, instance, model_name)", expr)
    expr = re.sub(r"sum by ?\(finished_reason\)", "sum by (instance, finished_reason)", expr)
    return expr


def adapt(src, uid, title):
    d = json.loads((HERE / "upstream" / src).read_text())
    d = copy.deepcopy(d)
    for k in ("id", "__inputs", "__requires", "__elements"):
        d.pop(k, None)
    d["uid"], d["title"], d["editable"] = uid, title, False
    keep = [v for v in d.get("templating", {}).get("list", [])
            if v["type"] == "custom"]
    model = q_var("model_name", "model_name",
                  f'label_values(vllm:num_requests_running{{{F}}}, model_name)')
    d["templating"] = {"list": common_vars() + [model] + keep}

    def walk(o):
        if isinstance(o, dict):
            if "datasource" in o and isinstance(o["datasource"], dict):
                o["datasource"] = DS
            if isinstance(o.get("expr"), str) and "vllm:" in o["expr"]:
                o["expr"] = inject(o["expr"])
                lf = o.get("legendFormat", "") or ""
                if "{{instance}}" not in lf:
                    o["legendFormat"] = ("{{instance}} " + lf).strip() if lf not in ("", "__auto") else "{{instance}}"
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(d)
    d["tags"] = sorted(set(d.get("tags", [])) | {"vllm", "upstream"})
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {
        "vllm-throughput.json": throughput(),
        "vllm-official.json": adapt("grafana.json", "vllm-official", "vLLM (official, per instance)"),
        "vllm-performance.json": adapt("performance_statistics.json", "vllm-performance",
                                       "vLLM performance statistics (official, per instance)"),
    }
    for name, d in out.items():
        (OUT / name).write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
