use ratelimit::TokenBucket;

#[test]
fn starts_full() {
    let mut b = TokenBucket::new(10, 1.0);
    assert!(b.try_acquire(10, 0));
    assert!(!b.try_acquire(1, 0));
}
