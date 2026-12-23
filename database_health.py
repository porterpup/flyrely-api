"""Is the account database (Supabase) answering?

Supabase pauses free projects after a quiet week, which breaks sign-in while the site and /health still look fine.
`check` makes one small read. Any answer below 500 means the database is up: the anon key may read no rows, and being
refused by the table's own rules still proves that Postgres ran the query. Regular reads also count as activity.
"""

import logging
import os
import time

import httpx

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 8.0
CACHE_SECONDS = 300      # the endpoint is public, so callers cannot make it query more often than this
_last: tuple[float, bool] = (float("-inf"), False)


async def check() -> bool:
    global _last
    if time.monotonic() - _last[0] < CACHE_SECONDS:
        return _last[1]
    url, key = os.getenv("SUPABASE_URL", "").strip().rstrip("/"), os.getenv("SUPABASE_ANON_KEY", "").strip()
    ok = False
    if url and key:
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
                r = await client.get(f"{url}/rest/v1/user_flights", params={"select": "id", "limit": "1"},
                                     headers={"apikey": key, "Authorization": f"Bearer {key}"})
            ok = r.status_code < 500
            if not ok:
                logger.error("Supabase check returned %s", r.status_code)
        except httpx.HTTPError as e:
            logger.error("Supabase check failed: %s", type(e).__name__)
    else:
        logger.error("SUPABASE_URL / SUPABASE_ANON_KEY not set")
    _last = (time.monotonic(), ok)
    return ok
