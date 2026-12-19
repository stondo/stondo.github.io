//! Token bucket used by the request router.

pub struct TokenBucket {
    // add fields
}

impl TokenBucket {
    pub fn new(capacity: u32, refill_per_sec: f64) -> Self {
        todo!()
    }

    pub fn try_acquire(&mut self, n: u32, now_ms: u64) -> bool {
        todo!()
    }

    pub fn time_until(&mut self, n: u32, now_ms: u64) -> Option<u64> {
        todo!()
    }

    pub fn available(&mut self, now_ms: u64) -> u32 {
        todo!()
    }
}
