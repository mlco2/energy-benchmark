import pytest

from energy_benchmark.vllm_runner.redo import parse_redo


def test_parse_redo():
    assert parse_redo("", {"a"}) == set()
    assert parse_redo(" a, b ,", {"a", "b", "c"}) == {"a", "b"}


def test_parse_redo_unknown_raises():
    with pytest.raises(ValueError, match="typo"):
        parse_redo("a,typo", {"a"})
