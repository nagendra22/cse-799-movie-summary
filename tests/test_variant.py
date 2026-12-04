import pytest

from src.config import resolve_variant

CFG = {"describe": {"default_variant": "wemm-video-9b"}, "describe_variants": {"wemm-video-9b": {}, "other": {}}}


def test_default_variant_is_used_when_none_is_given():
    assert resolve_variant(CFG, None) == "wemm-video-9b"


def test_base_means_the_describe_block_itself():
    assert resolve_variant(CFG, "base") is None
    assert resolve_variant({"describe": {}}, None) is None


def test_named_variant_wins_and_unknown_names_are_rejected():
    assert resolve_variant(CFG, "other") == "other"
    with pytest.raises(SystemExit):
        resolve_variant(CFG, "nope")
