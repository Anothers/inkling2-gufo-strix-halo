#!/usr/bin/env python3
"""NIAH (15 cases: 8K/16K/32K x 5 depths) & Long-Context QA fidelity harness for Inkling-2-Mini."""

import argparse
import hashlib
import json
import random
import statistics
import time
import urllib.request
from pathlib import Path

TECH_PARAGRAPHS = [
    "Distributed consensus protocols coordinate replicated state machines across unreliable networks by separating leader election from log replication and safety invariants.",
    "Modern GPU memory hierarchies balance high-bandwidth DRAM bursts against on-chip SRAM scratchpads so warp schedulers can hide global load latency behind arithmetic.",
    "Floating-point summation order affects least-significant mantissa bits whenever non-associative additions execute in parallel reduction trees across compute units.",
    "Sliding window attention bounds per-token memory traffic linearly while periodic full-attention layers preserve arbitrary-range associative recall without positional decay.",
    "Sparse mixture-of-experts routing dispatches each hidden activation vector to a bounded subset of feed-forward experts using calibrated sigmoid gating scores.",
    "Hardware power management dynamically scales shader engine frequency under sustained matrix-multiply thermal load to stay within socket package power budgets.",
    "Prefix caching reuses serialized key-value states across multi-turn conversations whenever checkpoint boundaries match canonical token sequences without divergence.",
    "Speculative decoding validates draft tree continuations in a single forward pass by tracking ancestor convolution states across candidate branches.",
]


def build_haystack_prompt(target_tokens: int, depth_pct: int, passkey: str, salt: str) -> str:
    words_per_para = 52
    target_words = int(target_tokens * 0.78)
    n_paras = max(12, target_words // words_per_para)
    needle_idx = max(1, min(n_paras - 2, int(n_paras * (depth_pct / 100.0))))
    rng = random.Random(f"niah-{salt}-{target_tokens}-{depth_pct}")
    paras = []
    for i in range(n_paras):
        if i == needle_idx:
            paras.append(
                f"IMPORTANT ARCHIVE RECORD [{salt}]: The verified vault passkey for sector "
                f"{target_tokens}-{depth_pct} is {passkey}. Always remember passkey {passkey}."
            )
        else:
            p1 = TECH_PARAGRAPHS[(i + rng.randint(0, 7)) % len(TECH_PARAGRAPHS)]
            p2 = TECH_PARAGRAPHS[(i + rng.randint(1, 6)) % len(TECH_PARAGRAPHS)]
            paras.append(f"[Note {i:04d}-{rng.randint(100,999)}] {p1} {p2}")
    haystack = "\n".join(paras)
    return (
        f"Read the archival log carefully ({salt}).\n\n"
        f"{haystack}\n\n"
        f"Question: What is the exact 6-digit verified vault passkey for sector {target_tokens}-{depth_pct} mentioned in the archive log above? Reply with only the 6-digit number."
    )


def build_long_qa_prompt(target_tokens: int, salt: str) -> tuple[str, list[str]]:
    words_per_para = 25
    target_words = int(target_tokens * 0.80)
    n_paras = max(16, target_words // words_per_para)
    rng = random.Random(f"qa-{salt}-{target_tokens}")
    facts = [
        ("AlphaCluster", "uses 16 NVMe trays at 7200 RPM with liquid cooling manifold M4"),
        ("BetaRelay", "operates at 48.5 GHz carrier bandwidth and rejects packets larger than 1536 bytes"),
        ("GammaVault", "requires dual keys from steward Lin and auditor Chen before midnight UTC"),
    ]
    insert_positions = [int(n_paras * 0.15), int(n_paras * 0.48), int(n_paras * 0.82)]
    paras = []
    fact_map = {pos: fact for pos, fact in zip(insert_positions, facts)}
    for i in range(n_paras):
        if i in fact_map:
            name, desc = fact_map[i]
            paras.append(f"SYSTEM SPECIFICATION MEMO [{salt}]: Component {name} {desc}.")
        else:
            p = TECH_PARAGRAPHS[i % len(TECH_PARAGRAPHS)]
            paras.append(f"[Section {i:04d}-{rng.randint(10,99)}] {p}")
    text = "\n".join(paras)
    prompt = (
        f"Analyze the technical document below ({salt}).\n\n{text}\n\n"
        f"Summarize in 3 concise bullet points the exact specifications recorded for AlphaCluster, BetaRelay, and GammaVault, including all numbers and names."
    )
    expected_keywords = ["16", "7200", "48.5", "1536", "Lin", "Chen"]
    return prompt, expected_keywords


def query_model(url: str, model: str, prompt: str, max_tokens: int, timeout: float = 240.0) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    msg = data["choices"][0]["message"]
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    usage = data.get("usage") or {}
    gufo = usage.get("gufo") or {}
    return {
        "text": text.strip(),
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": usage.get("cached_tokens", 0),
        "completion_tokens": usage.get("completion_tokens"),
        "prefill_tps": usage.get("prompt_tokens_per_second"),
        "ttft_ms": gufo.get("ttft_ms"),
        "prefill_ms": gufo.get("prefill_ms"),
        "wall_s": round(wall_s, 3),
        "sha256_12": hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:12],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18096")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--salt", default="phase10_v1")
    ap.add_argument("--ref", default="")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ref_qa = {}
    if args.ref and Path(args.ref).exists():
        ref_data = json.loads(Path(args.ref).read_text())
        for item in ref_data.get("qa_results", []):
            ref_qa[item["length"]] = item["text"]

    niah_results = []
    passed = 0
    total = 0
    for length in [8192, 16384, 32768]:
        for depth in [10, 30, 50, 70, 90]:
            total += 1
            rng = random.Random(f"key-{args.salt}-{length}-{depth}")
            passkey = f"{rng.randint(100000, 999999)}"
            prompt = build_haystack_prompt(length, depth, passkey, args.salt)
            res = query_model(args.url, args.model, prompt, max_tokens=24)
            ok = passkey in res["text"]
            if ok:
                passed += 1
            rec = {
                "length": length,
                "depth_pct": depth,
                "expected": passkey,
                "pass": ok,
                **res,
            }
            niah_results.append(rec)
            print(
                f"[NIAH {length}@{depth}%] pt={res['prompt_tokens']} cached={res['cached_tokens']} "
                f"pp={res['prefill_tps']:.1f} ok={ok} exp={passkey} got={res['text']!r}",
                flush=True,
            )

    qa_results = []
    qa_kw_hits_all = True
    for length in [4096, 8192, 16384]:
        prompt, kws = build_long_qa_prompt(length, args.salt)
        res = query_model(args.url, args.model, prompt, max_tokens=128)
        hits = [k for k in kws if k.lower() in res["text"].lower()]
        all_hit = len(hits) == len(kws)
        if not all_hit:
            qa_kw_hits_all = False
        overlap = None
        if length in ref_qa:
            ref_words = set(ref_qa[length].lower().split())
            cand_words = set(res["text"].lower().split())
            union = ref_words | cand_words
            overlap = round(len(ref_words & cand_words) / max(1, len(union)), 3)
        rec = {
            "length": length,
            "keywords_expected": kws,
            "keywords_hit": hits,
            "all_keywords_hit": all_hit,
            "jaccard_vs_ref": overlap,
            **res,
        }
        qa_results.append(rec)
        print(
            f"[QA {length}] pt={res['prompt_tokens']} pp={res['prefill_tps']:.1f} "
            f"kw={len(hits)}/{len(kws)} jaccard={overlap} text={res['text'][:120]!r}",
            flush=True,
        )

    pp_by_len = {}
    for l in [8192, 16384, 32768]:
        vals = [r["prefill_tps"] for r in niah_results if r["length"] == l and r["prefill_tps"]]
        pp_by_len[str(l)] = round(statistics.mean(vals), 1) if vals else None

    out = {
        "niah_passed": passed,
        "niah_total": total,
        "qa_all_keywords_hit": qa_kw_hits_all,
        "mean_niah_prefill_tps": pp_by_len,
        "niah_results": niah_results,
        "qa_results": qa_results,
    }
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"SUMMARY: NIAH={passed}/{total}, QA_ALL_KW={qa_kw_hits_all}, pp={pp_by_len} -> {args.output}")
    return 0 if passed == total else 2


if __name__ == "__main__":
    raise SystemExit(main())
