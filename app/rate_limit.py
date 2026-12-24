"""M11 step 1: RATE LIMITING, so one visitor can't use up the day's LLM budget.

WHY: the daily spend cap (app/budget.py) protects the BILL, not the other members. On a
public demo it's $0.50 a day, about 700 replies at today's $0.0007 a reply. One script
sending a message a second would use all of it in 12 minutes, and everyone after that gets
the rule-based fallback until tomorrow. A rate limit makes each visitor's share small.

CONCEPT (TOKEN BUCKET): every key (an IP address, a member) has a bucket that holds at most
`burst` tokens. A request takes one token; with none left it's refused. Tokens come back at
a steady rate, `per_hour`. So a person can send a few messages quickly (the burst), but
over an hour no more than about burst + per_hour. Compared with the alternatives:
    fixed window   "30 per clock hour": allows 60 in two minutes around the hour change
    sliding log    exact, but stores the time of every request, per key
    token bucket   two numbers per key, smooth, and bursts are allowed on purpose

TWO KEYS, and a request needs a token from both:
    the client IP    in a demo every visitor may use the same token-asha, so a limit per
                     member alone would let one visitor lock everybody out
    the member       many people behind one office network share one IP, so a limit per IP
                     alone can't protect a member's own account from a stolen token

LIMITATION, like the spend tracker: the buckets live in this process's memory. They're
empty again after a restart, and a second server process would have its own. That's why the
Dockerfile runs one worker. More than one needs a shared store (Redis, with the bucket
updated by one atomic script) or the limit at the load balancer or API gateway.
"""

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from app.config import get_settings


@dataclass
class Bucket:
    tokens: float
    updated: float  # time.monotonic() of the last refill


class RateLimiter:
    """Token buckets by key. take(key) -> None if allowed, else seconds until a token is back."""

    def __init__(self, burst: int, per_hour: float, max_keys: int = 10_000,
                 now: Callable[[], float] = time.monotonic) -> None:
        self.burst = burst
        self.per_second = per_hour / 3600  # > 0: the settings refuse 0 (config.py)
        self.max_keys = max_keys
        # PYTHON: time.monotonic() only ever goes forward. time.time() can jump back when
        # the clock is corrected, and then a bucket could refill a negative amount.
        # `now` is a parameter so tests can move time forward without sleeping.
        self._now = now
        # PYTHON: an OrderedDict remembers the order keys were used in; move_to_end() marks
        # one as just used, and popitem(last=False) removes the one used longest ago.
        self._buckets: OrderedDict[str, Bucket] = OrderedDict()

    def take(self, key: str) -> float | None:
        # CONCEPT (async safety), as in budget.py: there's no `await` in here, so no other
        # request can run between reading a bucket and taking its token. No lock needed.
        now = self._now()
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = self._buckets[key] = Bucket(tokens=self.burst, updated=now)
            # SECURITY (MEMORY): the keys come from the outside world. Without a bound, a
            # flood from many IPs would grow this dict until the server runs out of memory,
            # a denial of service caused by the protection itself. The key dropped first is
            # the one idle longest, whose bucket is most likely full again anyway.
            while len(self._buckets) > self.max_keys:
                self._buckets.popitem(last=False)
        else:
            bucket.tokens = min(self.burst, bucket.tokens + (now - bucket.updated) * self.per_second)
            bucket.updated = now
            self._buckets.move_to_end(key)
        if bucket.tokens >= 1:
            bucket.tokens -= 1
            return None
        # How long until a whole token is back. Rounded UP: "retry in 0 seconds" would
        # invite an immediate retry that is refused again.
        # PYTHON: round() first. Floats aren't exact: 59 s at 1/60 a second leaves a wait
        # of 1.0000000000000009 s, and ceil() of that is 2 (a test caught it).
        return math.ceil(round((1 - bucket.tokens) / self.per_second, 6))

    def give_back(self, key: str) -> None:
        """Return a token taken for a request that was then refused for another reason."""
        bucket = self._buckets.get(key)
        if bucket is not None:
            bucket.tokens = min(self.burst, bucket.tokens + 1)


class RateLimited(Exception):
    def __init__(self, limit: str, retry_after_s: float) -> None:
        super().__init__(limit)
        self.limit = limit                  # "ip" or "member": which bucket was empty
        self.retry_after_s = retry_after_s


class ChatLimits:
    """The two limiters /chat and /chat/confirm use, built from the settings."""

    def __init__(self) -> None:
        s = get_settings()
        self.by_ip = RateLimiter(s.rate_limit_ip_burst, s.rate_limit_ip_per_hour)
        self.by_member = RateLimiter(s.rate_limit_member_burst, s.rate_limit_member_per_hour)

    def check(self, client_ip: str, member_id: str) -> None:
        """Take a token from both buckets, or raise RateLimited and take none."""
        wait = self.by_ip.take(client_ip)
        if wait is not None:
            raise RateLimited("ip", wait)
        wait = self.by_member.take(member_id)
        if wait is not None:
            # The IP's token was taken for a request we refuse: give it back, so a member
            # who is limited doesn't also use up the share of everyone on that IP.
            self.by_ip.give_back(client_ip)
            raise RateLimited("member", wait)


# One for the whole process, like budget.tracker. Tests replace it with a fresh one.
limits = ChatLimits()
