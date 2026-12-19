import copy
import pytest
from jpatch import apply_patch, PatchError

OK = [
 # RFC 6902 appendix A
 ({"foo": "bar"}, [{"op": "add", "path": "/baz", "value": "qux"}], {"baz": "qux", "foo": "bar"}),
 ({"foo": ["bar", "baz"]}, [{"op": "add", "path": "/foo/1", "value": "qux"}], {"foo": ["bar", "qux", "baz"]}),
 ({"baz": "qux", "foo": "bar"}, [{"op": "remove", "path": "/baz"}], {"foo": "bar"}),
 ({"foo": ["bar", "qux", "baz"]}, [{"op": "remove", "path": "/foo/1"}], {"foo": ["bar", "baz"]}),
 ({"baz": "qux", "foo": "bar"}, [{"op": "replace", "path": "/baz", "value": "boo"}], {"baz": "boo", "foo": "bar"}),
 ({"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}}, [{"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}],
  {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}}),
 ({"foo": ["all", "grass", "cows", "eat"]}, [{"op": "move", "from": "/foo/1", "path": "/foo/3"}], {"foo": ["all", "cows", "eat", "grass"]}),
 ({"foo": "bar"}, [{"op": "add", "path": "/child", "value": {"grandchild": {}}}], {"foo": "bar", "child": {"grandchild": {}}}),
 ({"foo": "bar"}, [{"op": "add", "path": "/baz", "value": "qux", "xyz": 123}], {"foo": "bar", "baz": "qux"}),
 ({"foo": ["bar"]}, [{"op": "add", "path": "/foo/-", "value": ["abc", "def"]}], {"foo": ["bar", ["abc", "def"]]}),
 ({"/": 9, "~1": 10}, [{"op": "test", "path": "/~01", "value": 10}], {"/": 9, "~1": 10}),
 ({"a/b": 1, "m~n": 2}, [{"op": "replace", "path": "/a~1b", "value": 3}, {"op": "remove", "path": "/m~0n"}], {"a/b": 3}),
 # whole document and edge cases
 ({"a": 1}, [{"op": "replace", "path": "", "value": [1, 2]}], [1, 2]),
 ({"a": 1}, [{"op": "add", "path": "", "value": {"b": 2}}], {"b": 2}),
 ([1, 2], [{"op": "add", "path": "/2", "value": 3}], [1, 2, 3]),
 ({"a": {"b": 1}}, [{"op": "copy", "from": "/a", "path": "/c"}, {"op": "replace", "path": "/c/b", "value": 2}], {"a": {"b": 1}, "c": {"b": 2}}),
 ({"a": 1}, [{"op": "move", "from": "/a", "path": "/a"}], {"a": 1}),
 ({"a": {"b": [1, {"c": 2}]}}, [{"op": "test", "path": "/a", "value": {"b": [1.0, {"c": 2}]}}], {"a": {"b": [1, {"c": 2}]}}),
 ({"": 1}, [{"op": "replace", "path": "/", "value": 2}], {"": 2}),
 ({"a": None}, [{"op": "test", "path": "/a", "value": None}, {"op": "remove", "path": "/a"}], {}),
 ({"x": [1]}, [{"op": "add", "path": "/x/0", "value": 0}, {"op": "remove", "path": "/x/1"}, {"op": "add", "path": "/x/-", "value": 5}], {"x": [0, 5]}),
]

BAD = [
 ({"foo": "bar"}, [{"op": "add", "path": "/baz/bat", "value": "qux"}]),
 ({"foo": ["bar", "baz"]}, [{"op": "add", "path": "/foo/3", "value": "x"}]),
 ({"foo": ["bar"]}, [{"op": "add", "path": "/foo/01", "value": "x"}]),
 ({"foo": ["bar"]}, [{"op": "remove", "path": "/foo/-"}]),
 ({"foo": ["bar"]}, [{"op": "replace", "path": "/foo/1", "value": 1}]),
 ({"foo": ["bar"]}, [{"op": "add", "path": "/foo/-1", "value": 1}]),
 ({"foo": "bar"}, [{"op": "remove", "path": "/nope"}]),
 ({"foo": "bar"}, [{"op": "replace", "path": "/nope", "value": 1}]),
 ({"baz": "qux"}, [{"op": "test", "path": "/baz", "value": "bar"}]),
 ({"a": True}, [{"op": "test", "path": "/a", "value": 1}]),
 ({"a": 1}, [{"op": "test", "path": "/a", "value": True}]),
 ({"a": [1, 2]}, [{"op": "test", "path": "/a", "value": [2, 1]}]),
 ({"a": 1}, [{"op": "add", "path": "/b"}]),
 ({"a": 1}, [{"op": "move", "path": "/b"}]),
 ({"a": 1}, [{"op": "frobnicate", "path": "/a"}]),
 ({"a": 1}, [{"path": "/a"}]),
 ({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b/c"}]),
 ({"a": 1}, [{"op": "add", "path": "a", "value": 1}]),
 ({"a": "str"}, [{"op": "add", "path": "/a/0", "value": 1}]),
 ({"a": 1}, [{"op": "copy", "from": "/missing", "path": "/b"}]),
 ({"a": {"~": 1}}, [{"op": "remove", "path": "/a/~2"}]),
]


@pytest.mark.parametrize("doc,patch,want", OK)
def test_ok(doc, patch, want):
    before = copy.deepcopy(doc)
    assert apply_patch(doc, patch) == want
    assert doc == before


@pytest.mark.parametrize("doc,patch", BAD)
def test_bad(doc, patch):
    with pytest.raises(PatchError):
        apply_patch(doc, patch)


def test_atomic_no_mutation():
    doc = {"a": [1, 2, 3], "b": {"c": 1}}
    before = copy.deepcopy(doc)
    with pytest.raises(PatchError):
        apply_patch(doc, [{"op": "remove", "path": "/a/0"}, {"op": "replace", "path": "/b/c", "value": 9}, {"op": "test", "path": "/b/c", "value": 1}])
    assert doc == before


def test_copy_is_deep():
    doc = {"a": {"b": [1]}}
    out = apply_patch(doc, [{"op": "copy", "from": "/a", "path": "/c"}, {"op": "add", "path": "/c/b/-", "value": 2}])
    assert out == {"a": {"b": [1]}, "c": {"b": [1, 2]}}
    assert doc == {"a": {"b": [1]}}


def test_result_shares_nothing_with_input():
    doc = {"a": {"b": [1]}}
    out = apply_patch(doc, [])
    out["a"]["b"].append(2)
    assert doc == {"a": {"b": [1]}}


def test_patcherror_subclass_message():
    try:
        apply_patch({}, [{"op": "remove", "path": "/x"}])
    except PatchError as e:
        assert str(e)
    else:
        assert False
