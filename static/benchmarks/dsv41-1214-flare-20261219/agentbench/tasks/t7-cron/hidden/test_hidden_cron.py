import time
from datetime import datetime as D
import pytest
from cronnext import next_run

CASES = [
 ("*/15 * * * *", D(2026,3,5,10,7,12), D(2026,3,5,10,15)),
 ("0 9 * * mon-fri", D(2026,12,18,9,0), D(2026,12,21,9,0)),
 ("0 9 * * MON-FRI", D(2026,12,19,8,0), D(2026,12,21,9,0)),
 ("30 2 1 * *", D(2026,1,31,23,59), D(2026,2,1,2,30)),
 ("0 0 29 2 *", D(2026,3,1), D(2028,2,29)),
 ("0 12 13 * 5", D(2026,1,1), D(2026,1,2,12,0)),
 ("0 12 13 * 5", D(2026,2,13,12,0), D(2026,2,20,12,0)),
 ("15 10 * * 7", D(2026,12,19,12,0), D(2026,12,20,10,15)),
 ("15 10 * * 0", D(2026,12,19,12,0), D(2026,12,20,10,15)),
 ("5/20 * * * *", D(2026,6,1,0,46), D(2026,6,1,1,5)),
 ("0 1-5/2 * * *", D(2026,6,1,3,0), D(2026,6,1,5,0)),
 ("0,30 8-10 * jan,jul *", D(2026,2,1), D(2026,7,1,8,0)),
 ("59 23 31 dec *", D(2026,12,31,23,59), D(2027,12,31,23,59)),
 ("0 0 1 1 *", D(2026,12,31,23,59,59), D(2027,1,1)),
 ("0 0 * * sun", D(2026,12,26), D(2026,12,27)),
 ("0 0 1,15 * 3", D(2026,4,2), D(2026,4,8)),
 ("*/7 */5 * * *", D(2026,1,1,23,58), D(2026,1,2,0,0)),
 ("0 0 31 * *", D(2026,4,1), D(2026,5,31)),
 ("0 0 * feb sat,sun", D(2027,2,27), D(2027,2,28)),
 ("0 4 8-14 * *", D(2026,5,14,4,0), D(2026,6,8,4,0)),
 ("0 12 * * 5-7", D(2026,12,19,13,0), D(2026,12,20,12,0)),
]


@pytest.mark.parametrize("expr,after,want", CASES)
def test_cases(expr, after, want):
    assert next_run(expr, after) == want


def test_strictly_after_and_seconds_zero():
    assert next_run("* * * * *", D(2026,1,1,10,0,0,1)) == D(2026,1,1,10,1)
    assert next_run("0 10 * * *", D(2026,1,1,10,0)) == D(2026,1,2,10,0)


@pytest.mark.parametrize("bad", ["* * * *", "* * * * * *", "60 * * * *", "* 24 * * *", "* * 0 * *", "* * 32 * *",
                                 "* * * 13 *", "* * * * 8", "*/0 * * * *", "5-1 * * * *", "* * * foo *", "* * * * funday", "", "a b c d e"])
def test_invalid(bad):
    with pytest.raises(ValueError):
        next_run(bad, D(2026,1,1))


def test_impossible_date_raises_quickly():
    t = time.time()
    with pytest.raises(ValueError):
        next_run("0 0 31 2 *", D(2026,1,1))
    with pytest.raises(ValueError):
        next_run("0 0 30 feb *", D(2026,1,1))
    assert time.time() - t < 2


def test_speed():
    t = time.time()
    for i in range(1000):
        next_run("0 0 29 2 *", D(2026,3,1))
        next_run("0 9 * * mon-fri", D(2026,12,18,9,i % 60))
    assert time.time() - t < 3
