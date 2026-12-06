"""Scrape public multi-chain DeFi, DEX, and wallet docs via Firecrawl to ground the portfolio simulator.

Reads FIRECRAWL_API from the environment. Writes a compact, attributed grounding catalog to
experiments/ministral-portfolio-agent/data/grounding_catalog.json for dataset generation and
Firecrawl partner-track disclosure.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "data" / "grounding_catalog.json"
FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v1/scrape"

# Curated public multi-chain protocol, DEX, and wallet safety documentation pages.
SOURCES: list[dict[str, str]] = [
    {
        "id": "base-about",
        "category": "network",
        "chain": "base",
        "url": "https://docs.base.org/get-started/base",
    },
    {
        "id": "arbitrum-intro",
        "category": "network",
        "chain": "arbitrum",
        "url": "https://docs.arbitrum.io/welcome/arbitrum-gentle-introduction",
    },
    {
        "id": "optimism-overview",
        "category": "network",
        "chain": "optimism",
        "url": "https://docs.optimism.io/stack/getting-started",
    },
    {
        "id": "polygon-pos",
        "category": "network",
        "chain": "polygon",
        "url": "https://docs.polygon.technology/pos/",
    },
    {
        "id": "solana-tokens",
        "category": "network",
        "chain": "solana",
        "url": "https://solana.com/docs/core/tokens",
    },
    {
        "id": "solana-fees",
        "category": "fees",
        "chain": "solana",
        "url": "https://solana.com/docs/core/fees",
    },
    {
        "id": "uniswap-swaps",
        "category": "dex",
        "chain": "ethereum",
        "url": "https://docs.uniswap.org/concepts/protocol/swaps",
    },
    {
        "id": "uniswap-fees",
        "category": "fees",
        "chain": "ethereum",
        "url": "https://docs.uniswap.org/concepts/protocol/fees",
    },
    {
        "id": "jupiter-swap",
        "category": "dex",
        "chain": "solana",
        "url": "https://dev.jup.ag/docs/swap-api",
    },
    {
        "id": "ethereum-erc20",
        "category": "tokens",
        "chain": "ethereum",
        "url": "https://ethereum.org/en/developers/docs/standards/tokens/erc-20/",
    },
    {
        "id": "ethereum-gas",
        "category": "fees",
        "chain": "ethereum",
        "url": "https://ethereum.org/en/developers/docs/gas/",
    },
    {
        "id": "ethereum-security",
        "category": "safety",
        "chain": "ethereum",
        "url": "https://ethereum.org/en/security/",
    },
    {
        "id": "aave-overview",
        "category": "defi",
        "chain": "ethereum",
        "url": "https://aave.com/docs/concepts/overview",
    },
    {
        "id": "aerodrome-base",
        "category": "dex",
        "chain": "base",
        "url": "https://aerodrome.finance/docs",
    },
]

DOMAIN_KEYWORDS = (
    "slippage",
    "gas",
    "fee",
    "liquidity",
    "pool",
    "swap",
    "bridge",
    "wrapped",
    "confirm",
    "signature",
    "sign",
    "private key",
    "seed phrase",
    "approval",
    "allowance",
    "decimals",
    "token",
    "network",
    "mainnet",
    "layer 2",
    "rollup",
    "spl",
    "erc-20",
    "price impact",
    "route",
    "quote",
    "phishing",
    "scam",
)


def extract_highlights(markdown: str, max_sentences: int = 8) -> list[str]:
    """Pull compact domain-relevant sentences from scraped markdown for prompt grounding."""
    clean = re.sub(r"```.*?```", " ", markdown, flags=re.S)
    clean = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", clean)
    clean = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", clean)
    clean = re.sub(r"[#>*`|_]+", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    sentences = re.split(r"(?<=[.!?])\s+", clean)
    scored: list[tuple[int, str]] = []
    seen: set[str] = set()
    for sentence in sentences:
        s = sentence.strip()
        if not (45 <= len(s) <= 260):
            continue
        low = s.lower()
        if low in seen or "cookie" in low or "privacy policy" in low or "copyright" in low:
            continue
        score = sum(1 for kw in DOMAIN_KEYWORDS if kw in low)
        if score > 0:
            seen.add(low)
            scored.append((score, s))
    scored.sort(key=lambda item: (-item[0], len(item[1])))
    return [s for _, s in scored[:max_sentences]]


def scrape_url(api_key: str, url: str, timeout: int = 45, max_retries: int = 3) -> dict[str, Any]:
    for attempt in range(max_retries):
        resp = requests.post(
            FIRECRAWL_SCRAPE_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "url": url,
                "formats": ["markdown"],
                "onlyMainContent": True,
            },
            timeout=timeout,
        )
        if resp.status_code == 429 and attempt < max_retries - 1:
            time.sleep(15 * (attempt + 1))
            continue
        resp.raise_for_status()
        payload = resp.json()
        if not payload.get("success"):
            raise RuntimeError(f"Firecrawl unsuccessful for {url}: {payload}")
        return payload.get("data", {})
    raise RuntimeError(f"Firecrawl rate-limited for {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()

    api_key = os.environ.get("FIRECRAWL_API") or os.environ.get("FIRECRAWL_API_KEY")
    if not api_key:
        raise SystemExit("FIRECRAWL_API environment variable is required.")

    existing: dict[str, dict[str, Any]] = {}
    if args.out.exists():
        prev = json.loads(args.out.read_text())
        for page in prev.get("pages", []):
            existing[page["id"]] = page

    pages: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for src in SOURCES:
        if src["id"] in existing:
            pages.append(existing[src["id"]])
            print(f"[cached] {src['id']}", flush=True)
            continue
        try:
            data = scrape_url(api_key, src["url"])
            md = data.get("markdown") or ""
            meta = data.get("metadata") or {}
            highlights = extract_highlights(md, max_sentences=8)
            pages.append(
                {
                    "id": src["id"],
                    "category": src["category"],
                    "chain": src["chain"],
                    "url": src["url"],
                    "title": meta.get("title") or src["id"],
                    "chars": len(md),
                    "sha256": hashlib.sha256(md.encode("utf-8")).hexdigest(),
                    "highlights": highlights,
                }
            )
            print(f"[ok] {src['id']}: {len(md)} chars, {len(highlights)} highlights", flush=True)
        except Exception as exc:
            failed.append({"id": src["id"], "url": src["url"], "error": f"{type(exc).__name__}: {exc}"})
            print(f"[warn] {src['id']} failed: {exc}", flush=True)
        time.sleep(args.delay)

    catalog = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider": "firecrawl",
        "attempted_urls": len(SOURCES),
        "succeeded_urls": len(pages),
        "failed_urls": failed,
        "total_scraped_chars": sum(p["chars"] for p in pages),
        "pages": pages,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out} ({len(pages)}/{len(SOURCES)} pages, {catalog['total_scraped_chars']} chars)")


if __name__ == "__main__":
    main()
