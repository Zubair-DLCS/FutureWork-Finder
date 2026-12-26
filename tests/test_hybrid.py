import pytest
from futurework import hybrid, llm
from futurework.pipeline import analyze


def row(text, section="Conclusion", page=2):
    return dict(section=section, text=text, page=page)


def test_intent_over_heading():
    items = hybrid.extract([row("We evaluated the model on six benchmarks.", "Future Work"),
                            row("A natural extension is to test alternative encoders.")])
    assert len(items) == 1 and items[0]["quote"].startswith("A natural extension")


def test_source_only_and_context(monkeypatch):
    context = row("We evaluated the model on six benchmarks.")
    target = row("An intriguing question is whether the method generalizes across populations.")
    def ask(prompt, *, allowed_ids):
        assert "s1" in allowed_ids
        assert context["text"] in prompt and target["text"] in prompt
        return '{"s1":"FUTURE"}'
    monkeypatch.setattr(llm, "ask", ask)
    items = hybrid.extract([context, target], verify=True)
    assert len(items) == 1 and items[0]["quote"] == items[0]["direction"] == target["text"]


@pytest.mark.parametrize("raw", ['[false]', '[-1]', '[9]', '{"id":0}', '["made up"]', 'oops', '{"s0":"yes"}', '{"s0":"FUTURE","s2":"OTHER"}'])
def test_reject_invalid_ids(monkeypatch, raw):
    monkeypatch.setattr(llm, "ask", lambda p, **kw: raw)
    with pytest.raises(ValueError):
        hybrid.select_ids([{"id": 0}])


def test_wrapped_and_references(tmp_path):
    import pymupdf
    path = tmp_path / "test.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((30, 40), "CONCLUSIONS\nFuture work will focus on\n"
                                   "larger multilingual data sets.\nReferences\nFuture Work\n"
                                   "We plan to run a misleading experiment.")
        doc.save(path)
    result = analyze([path])[0]
    assert not result["error"]
    assert [r["quote"] for r in result["items"]] == ["Future work will focus on larger multilingual data sets."]


def test_unknown_mode():
    with pytest.raises(ValueError):
        analyze(["unused.pdf"], "typo")


def test_queue_does_not_pollute_findings_or_groups():
    from futurework.gaps import compare
    from futurework.pipeline import to_markdown
    rows = [row("An intriguing question is whether the method generalizes across populations."),
            row("In future work, we will explore more clinical settings.")]
    queue = []
    items = hybrid.extract(rows, review_queue=queue)
    results = [dict(paper="paper.pdf", error=None, items=items, review_queue=queue)]
    assert len(queue) == len(items) == 1
    assert queue[0]["text"] == rows[0]["text"]
    assert queue[0]["text"] not in to_markdown(results)
    assert len(compare(results)) == 1
    assert compare(results)[0]["sources"][0]["quote"] == rows[1]["text"]


def test_wire_schema(monkeypatch):
    import io
    import json

    def fake(request, timeout):
        body = json.loads(request.data)
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["required"] == ["s2", "s7"] and not schema["additionalProperties"]
        return io.BytesIO(json.dumps({"choices": [{"message": {
            "content": '{"s2":"OTHER","s7":"FUTURE"}'}}]}).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    assert hybrid.select_ids([{"id": 2}, {"id": 7}]) == {7}
