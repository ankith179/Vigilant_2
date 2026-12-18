"""Live change analysis prototype demo tests."""
import io
import json

from live import DEMOS, live_change


def _run(demo_id):
    demo = next(d for d in DEMOS if d["id"] == demo_id)
    result = live_change({"demo": demo["id"],
                          "requirement": demo["requirement"],
                          "files": demo["files"]})
    assert "error" not in result, result
    return result


def test_live_demos_all_run():
    assert len(DEMOS) >= 5
    for demo in DEMOS:
        result = _run(demo["id"])
        assert result["changed_files"]
        assert result["diffs"]
        assert result["er_before"] and result["er_after"]
        assert result["auto_edit"] is False
        # Frontend and backend effect shown for every scenario.
        fb = result["frontend_backend"]
        assert fb["frontend_affected"], demo["id"]
        assert fb["api_affected"] or fb["backend_affected"], demo["id"]
        assert fb["test_affected"], demo["id"]
        directions = {row["direction"] for row in result["impact"]}
        assert "upstream" in directions, demo["id"]


def test_live_field_rename_breaks_frontend_reference():
    result = _run("api-field-rename")
    fb = result["frontend_backend"]
    assert result["human_level"] == "L2"
    broken = {b["name"]: b for b in fb["broken_references"]}
    assert "title" in broken
    assert "client/TaskList.jsx" in broken["title"]["still_used_in"]
    upstream = [r for r in result["impact"]
                if r["direction"] == "upstream"
                and r["layer"] == "frontend"]
    assert upstream and "CALLS_API" in upstream[0]["via"]


def test_live_route_rename_route_break():
    result = _run("route-rename")
    assert result["frontend_backend"]["route_breaks"] == ["/api/users"]
    assert result["human_level"] == "L2"


def test_live_threshold_decision_flips():
    result = _run("threshold-change")
    assert result["finding_before"]["decision"] == "supported"
    assert result["finding_after"]["decision"] == "contradicted"
    assert result["decision_changed"] is True
    assert result["human_level"] == "L3"
    # Both directions: frontend upstream, requirement downstream.
    paths = {(r["direction"], r["layer"]) for r in result["impact"]}
    assert ("upstream", "frontend") in paths
    assert ("upstream", "api") in paths
    assert ("downstream", "requirement") in paths


def test_live_remove_validation_unresolved():
    result = _run("remove-validation")
    assert result["finding_before"]["decision"] == "supported"
    assert result["finding_after"]["decision"] == "unresolved"
    assert result["human_level"] == "L4"


def test_live_no_change_and_errors():
    demo = DEMOS[0]
    same = [{"name": f["name"], "before": f["before"],
             "after": f["before"]} for f in demo["files"]]
    result = live_change({"requirement": demo["requirement"],
                          "files": same})
    assert result["changed_files"] == []
    assert result["changed_entities"] == []
    assert live_change({"files": same})["error"]
    assert live_change({"requirement": "REQ-1 must work",
                        "files": []})["error"]
    # .env and traversal names are never read.
    result = live_change({
        "requirement": demo["requirement"],
        "files": same + [{"name": ".env", "before": "SECRET=1",
                          "after": "SECRET=2"},
                         {"name": "../evil.py", "before": "x=1",
                          "after": "x=2"}]})
    assert ".env" not in result["changed_files"]
    assert "../evil.py" not in result["changed_files"]


def test_live_page_and_endpoint():
    from app import application, page
    text = page()
    assert "Live change analysis" in text
    assert "prototype demo" in text
    for demo in DEMOS:
        assert demo["id"] in text
    demo = DEMOS[3]
    body = json.dumps({"demo": demo["id"],
                       "requirement": demo["requirement"],
                       "files": demo["files"]}).encode()
    status = []
    out = b"".join(application(
        {"PATH_INFO": "/live", "REQUEST_METHOD": "POST",
         "CONTENT_LENGTH": str(len(body)),
         "wsgi.input": io.BytesIO(body)},
        lambda code, headers: status.append(code)))
    assert status == ["200 OK"]
    data = json.loads(out)
    assert data["decision_changed"] is True
    assert data["frontend_backend"]["frontend_affected"]
