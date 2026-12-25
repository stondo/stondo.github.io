import json
import pathlib

import pytest

from cmark import to_html
from normalize import normalize_html

EXAMPLES = json.loads((pathlib.Path(__file__).parent / "examples.json").read_text())


@pytest.mark.parametrize("ex", EXAMPLES, ids=[f"{e['example']}-{e['section']}" for e in EXAMPLES])
def test_example(ex):
    assert normalize_html(to_html(ex["markdown"])) == normalize_html(ex["html"])
