import json
from mas.benchmarks.tasks import load_math_jsonl


def test_math_loader_filters_integer_answers_and_level(tmp_path):
    rows = [{"problem": "p1", "answer": "12", "level": 4}, {"problem": "p2", "answer": "\\frac{1}{2}", "level": 5},
            {"problem": "p3", "answer": "-7", "level": 2}, {"problem": "p4", "answer": "-7", "level": 3}]
    f = tmp_path / "m.jsonl"; f.write_text("\n".join(json.dumps(r) for r in rows))
    t = load_math_jsonl(f)
    assert [x.question for x in t] == ["p1", "p4"] and t[1].answer == "-7" and t[0].domain == "math"
