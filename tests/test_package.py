import importlib


def test_hojo_jp_is_importable() -> None:
    module = importlib.import_module("hojo_jp")
    assert module.__name__ == "hojo_jp"
