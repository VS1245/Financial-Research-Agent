# middleware.py
import asyncio
import time

class RateLimiterMiddleware:
    """
    Implements a thread-safe token bucket algorithm to protect
    third-party API channels from request bursts.
    """
    def __init__(self, requests_per_minute: int):
        self.rate = requests_per_minute
        self.max_tokens = requests_per_minute
        self.tokens = float(requests_per_minute)
        self.updated_at = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self):
        async with self.lock:
            while True:
                now = time.monotonic()
                elapsed = now - self.updated_at
                
                # Replenish the token balance smoothly over time
                self.tokens = min(self.max_tokens, self.tokens + elapsed * (self.rate / 60.0))
                self.updated_at = now
                
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return True
                
                # Back off before polling bucket parameters again
                await asyncio.sleep(0.1)

# Centralize limit matrices for downstream multi-agent nodes
tavily_limiter = RateLimiterMiddleware(requests_per_minute=20)