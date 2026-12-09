from xnch_llm.daemon.prompt_enhancer import parse_enhancement


def test_parses_plain_json():
    out = parse_enhancement('{"positive": "a red barn", "negative": "blurry"}', "orig")
    assert out == {"positive": "a red barn", "negative": "blurry"}


def test_parses_fenced_json():
    text = '```json\n{"positive": "a barn", "negative": "lowres"}\n```'
    assert parse_enhancement(text, "orig")["positive"] == "a barn"


def test_parses_json_with_chatter():
    text = 'Sure! {"positive": "a barn at dawn", "negative": "blurry"} hope that helps'
    assert parse_enhancement(text, "orig")["positive"] == "a barn at dawn"


def test_falls_back_on_garbage():
    assert parse_enhancement("hello from fake", "orig") == {"positive": "orig", "negative": ""}


def test_falls_back_on_wrong_shape():
    assert parse_enhancement('{"foo": 1}', "orig") == {"positive": "orig", "negative": ""}
