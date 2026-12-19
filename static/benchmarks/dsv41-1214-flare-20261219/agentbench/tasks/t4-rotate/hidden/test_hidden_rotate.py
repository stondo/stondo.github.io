import os
from rotate import rotate


def touch(d, name, text=None):
    (d / name).write_text(name if text is None else text)


def names(d):
    return sorted(os.listdir(d))


def test_simple(tmp_path):
    touch(tmp_path, "app.log", "live")
    touch(tmp_path, "app.log.1", "old")
    assert rotate(str(tmp_path), "app", 5) == []
    assert (tmp_path / "app.log.1").read_text() == "live"
    assert (tmp_path / "app.log.2").read_text() == "old"
    assert (tmp_path / "app.log").read_text() == ""


def test_incident_double_digits(tmp_path):
    touch(tmp_path, "app.log")
    for i in range(1, 11):
        touch(tmp_path, f"app.log.{i}")
    touch(tmp_path, "app.log.11.gz")
    deleted = rotate(str(tmp_path), "app", 10)
    assert deleted == ["app.log.11", "app.log.12.gz"]
    for i in range(2, 11):
        assert (tmp_path / f"app.log.{i}").read_text() == f"app.log.{i-1}"
    assert (tmp_path / "app.log.1").read_text() == "app.log"
    assert not (tmp_path / "app.log.11").exists()


def test_no_overwrite_contents(tmp_path):
    touch(tmp_path, "app.log")
    for i in range(1, 13):
        touch(tmp_path, f"app.log.{i}")
    rotate(str(tmp_path), "app", 20)
    for i in range(2, 14):
        assert (tmp_path / f"app.log.{i}").read_text() == f"app.log.{i-1}"


def test_gz_keeps_suffix_and_counts(tmp_path):
    touch(tmp_path, "app.log")
    touch(tmp_path, "app.log.1")
    touch(tmp_path, "app.log.2.gz")
    touch(tmp_path, "app.log.3.gz")
    assert rotate(str(tmp_path), "app", 3) == ["app.log.4.gz"]
    assert (tmp_path / "app.log.3.gz").read_text() == "app.log.2.gz"
    assert (tmp_path / "app.log.2").read_text() == "app.log.1"


def test_other_bases_untouched(tmp_path):
    for n in ["app.log", "app.log.1", "app-audit.log", "app-audit.log.1", "app-audit.log.2.gz", "application.log.1", "app.log.bak"]:
        touch(tmp_path, n)
    rotate(str(tmp_path), "app", 1)
    assert (tmp_path / "app-audit.log.1").read_text() == "app-audit.log.1"
    assert (tmp_path / "app-audit.log.2.gz").exists()
    assert (tmp_path / "application.log.1").exists()
    assert (tmp_path / "app.log.bak").exists()
    assert not (tmp_path / "app.log.2").exists()


def test_hyphen_base(tmp_path):
    for n in ["app-audit.log", "app-audit.log.1", "app-audit.log.2", "app.log.1"]:
        touch(tmp_path, n)
    assert rotate(str(tmp_path), "app-audit", 2) == ["app-audit.log.3"]
    assert (tmp_path / "app.log.1").read_text() == "app.log.1"


def test_dotted_base(tmp_path):
    for n in ["api.v2.log", "api.v2.log.1", "apixv2.log.1"]:
        touch(tmp_path, n)
    assert rotate(str(tmp_path), "api.v2", 5) == []
    assert (tmp_path / "api.v2.log.2").read_text() == "api.v2.log.1"
    assert (tmp_path / "apixv2.log.1").read_text() == "apixv2.log.1"


def test_keep_zero(tmp_path):
    touch(tmp_path, "app.log")
    touch(tmp_path, "app.log.1")
    assert rotate(str(tmp_path), "app", 0) == ["app.log.1", "app.log.2"]
    assert names(tmp_path) == ["app.log"]


def test_deleted_sorted_newest_first(tmp_path):
    touch(tmp_path, "app.log")
    for i in [1, 2, 9, 10, 11]:
        touch(tmp_path, f"app.log.{i}")
    assert rotate(str(tmp_path), "app", 2) == ["app.log.3", "app.log.10", "app.log.11", "app.log.12"]
