This Rust crate needs a token-bucket rate limiter for our router. Implement `TokenBucket` in `src/lib.rs`. The signatures are already there with `todo!()`.

Rules:
- `TokenBucket::new(capacity, refill_per_sec)`: the bucket starts full at time 0 (milliseconds). `capacity` is a u32, `refill_per_sec` is an f64 and can be fractional (for example 0.5 tokens per second).
- `try_acquire(n, now_ms)`: refill for the time since the last call, then take `n` tokens if they are available and return true, else return false and take nothing. Time never goes backwards in production, but if `now_ms` is smaller than the last seen time, treat it as no time passed.
- The bucket never holds more than `capacity` tokens.
- Refill must not lose fractions. Two calls 300 ms apart at 5 tokens/s must add up to the same tokens as one call after 600 ms.
- `time_until(n, now_ms) -> Option<u64>`: milliseconds until `try_acquire(n, ...)` would succeed, without taking tokens. `Some(0)` if it would succeed now. `None` if `n > capacity` or if the refill rate is 0 and there are not enough tokens. Round up to whole milliseconds.
- `available(now_ms) -> u32`: whole tokens available now (rounded down), without taking any.

No new dependencies. Add tests. Run `cargo test` before you finish.
