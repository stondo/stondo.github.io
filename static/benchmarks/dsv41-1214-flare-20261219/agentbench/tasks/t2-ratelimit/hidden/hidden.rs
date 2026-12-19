use ratelimit::TokenBucket;

#[test]
fn starts_full_and_drains() {
    let mut b = TokenBucket::new(10, 1.0);
    assert_eq!(b.available(0), 10);
    assert!(b.try_acquire(4, 0));
    assert_eq!(b.available(0), 6);
    assert!(!b.try_acquire(7, 0));
    assert_eq!(b.available(0), 6, "failed acquire must not take tokens");
}

#[test]
fn refill_capped() {
    let mut b = TokenBucket::new(5, 100.0);
    assert!(b.try_acquire(5, 0));
    assert_eq!(b.available(10_000), 5);
}

#[test]
fn no_fraction_loss() {
    let mut a = TokenBucket::new(10, 5.0);
    let mut b = TokenBucket::new(10, 5.0);
    assert!(a.try_acquire(10, 0));
    assert!(b.try_acquire(10, 0));
    for t in (100..=600).step_by(100) {
        let _ = a.available(t);
    }
    assert_eq!(a.available(600), 3);
    assert_eq!(b.available(600), 3);
    assert!(a.try_acquire(3, 600));
}

#[test]
fn many_tiny_steps() {
    let mut b = TokenBucket::new(100, 1.0);
    assert!(b.try_acquire(100, 0));
    for t in 1..=1000u64 {
        let _ = b.available(t);
    }
    assert_eq!(b.available(1000), 1);
}

#[test]
fn fractional_rate() {
    let mut b = TokenBucket::new(3, 0.5);
    assert!(b.try_acquire(3, 0));
    assert!(!b.try_acquire(1, 1_999));
    assert!(b.try_acquire(1, 2_000));
}

#[test]
fn time_goes_backwards() {
    let mut b = TokenBucket::new(2, 1.0);
    assert!(b.try_acquire(2, 5_000));
    assert!(!b.try_acquire(1, 4_000));
    assert_eq!(b.available(4_000), 0);
    assert!(b.try_acquire(1, 6_000));
}

#[test]
fn time_until_values() {
    let mut b = TokenBucket::new(10, 4.0);
    assert_eq!(b.time_until(3, 0), Some(0));
    assert!(b.try_acquire(10, 0));
    assert_eq!(b.time_until(1, 0), Some(250));
    assert_eq!(b.time_until(2, 100), Some(400));
    assert_eq!(b.time_until(11, 100), None);
    assert_eq!(b.available(100), 0, "time_until must not take tokens");
}

#[test]
fn time_until_rounds_up() {
    let mut b = TokenBucket::new(5, 3.0);
    assert!(b.try_acquire(5, 0));
    assert_eq!(b.time_until(1, 0), Some(334));
    assert!(!b.try_acquire(1, 333));
    assert!(b.try_acquire(1, 334));
}

#[test]
fn zero_rate() {
    let mut b = TokenBucket::new(3, 0.0);
    assert!(b.try_acquire(2, 0));
    assert_eq!(b.time_until(1, 0), Some(0));
    assert_eq!(b.time_until(2, 0), None);
    assert!(!b.try_acquire(2, 1_000_000));
}

#[test]
fn large_times_no_overflow() {
    let mut b = TokenBucket::new(u32::MAX, 1_000_000.0);
    assert!(b.try_acquire(u32::MAX, 0));
    assert_eq!(b.available(u64::MAX / 2), u32::MAX);
}
