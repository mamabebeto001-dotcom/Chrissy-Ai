from app.services.code_review import analyze_code


def test_code_review_finds_debugger_and_todo():
    result = analyze_code("const x = 1;\ndebugger; // TODO remove")
    assert result["lines"] == 2
    assert {item["rule_id"] for item in result["findings"]} == {"debugger", "todo"}


def test_code_review_flags_possible_secret():
    result = analyze_code('const API_KEY = "super-secret-value-123";')
    assert result["findings"][0]["severity"] == "critical"


def test_code_review_never_executes_source():
    result = analyze_code("eval(userInput)")
    assert result["findings"][0]["rule_id"] == "dynamic-eval"
