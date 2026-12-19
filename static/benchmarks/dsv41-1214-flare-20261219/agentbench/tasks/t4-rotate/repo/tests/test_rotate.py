from rotate import rotate


def touch(d, name, text=""):
    (d / name).write_text(text)


def test_simple(tmp_path):
    touch(tmp_path, "app.log", "live")
    touch(tmp_path, "app.log.1", "old")
    assert rotate(str(tmp_path), "app", 5) == []
    assert (tmp_path / "app.log.1").read_text() == "live"
    assert (tmp_path / "app.log.2").read_text() == "old"
    assert (tmp_path / "app.log").read_text() == ""
