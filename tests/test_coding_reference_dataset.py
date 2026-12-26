import re
import subprocess
import sys
from collections import Counter

from services.coding.evaluator import load_question_bank, public_question
from services.coding.harnesses import build_execution_source, CPP_DRIVERS, PYTHON_DRIVERS


def _signature(source):
    return re.sub(r"\s+", " ", source.split("{", 1)[0]).strip()


def test_full_coding_bank_has_complete_cases_and_driver_coverage():
    questions = load_question_bank()
    assert len(questions) == 150
    assert [question["id"] for question in questions] == list(range(1, 151))
    assert set(range(1, 151)) <= CPP_DRIVERS.keys()
    assert set(range(1, 151)) <= PYTHON_DRIVERS.keys()

    for question in questions:
        assert question["difficulty"] in {"Easy", "Medium", "Hard"}
        assert question["title"] and question["description"]
        assert question["constraints"] and question["input_format"] and question["output_format"]
        assert len(question["description"].split()) >= 20
        assert len(question["description"].split()) <= 100
        assert len(question["examples"]) >= 2
        public_pairs = {
            (case["input"], case["expected_output"])
            for case in question["test_cases"] if case["is_sample"]
        }
        assert len({example["input"] for example in question["examples"]}) == len(question["examples"])
        for example in question["examples"]:
            assert example["input"] and example["output"] is not None and example["explanation"]
            assert (example["input"], example["output"]) in public_pairs
        assert "TODO" in question["starter_code_cpp"]
        assert question["starter_code_cpp"].count("\n") >= 2
        assert "def " in question["starter_code_python"]
        assert len(question["test_cases"]) == 5
        assert [case["test_number"] for case in question["test_cases"]] == [1, 2, 3, 4, 5]
        assert [case["is_sample"] for case in question["test_cases"]] == [True, True, True, False, False]

        for language in ("cpp", "python"):
            reference = question[f"reference_solution_{language}"]
            assert question["function_name"] in reference
            wrapped = build_execution_source(question, language, reference)
            assert question["function_name"] in wrapped
        public = public_question(question)
        assert "reference_solution_cpp" not in public
        assert "reference_solution_python" not in public
        assert "test_cases" not in public
        assert len(public["examples"]) == len(question["examples"])
        assert all(example["explanation"] for example in public["examples"])

    legacy_question = dict(questions[0])
    legacy_question.pop("examples")
    assert len(public_question(legacy_question)["examples"]) == 3


def test_replacement_catalogue_covers_major_dsa_topics_and_difficulty_levels():
    questions = load_question_bank()[25:]
    topics = Counter(question["topic"] for question in questions)
    assert len(topics) >= 12
    assert {"Easy", "Medium", "Hard"} <= {question["difficulty"] for question in questions}
    assert len({question["title"] for question in questions}) == 125
    assert len({question["function_name"] for question in questions}) == 125


def test_replacement_python_references_match_all_five_expected_outputs():
    questions = load_question_bank()[25:]
    for question in questions:
        namespace = {}
        exec(question["reference_solution_python"], namespace)
        function = namespace[question["function_name"]]
        for case in question["test_cases"]:
            values = list(map(int, case["input"].split()))
            count = values[0]
            result = function(values[1 : count + 1])
            if isinstance(result, (int, bool)):
                result = [int(result)]
            actual = " ".join(map(str, result))
            assert actual == case["expected_output"], (
                question["id"], case["test_number"], actual, case["expected_output"]
            )


def test_preserved_python_references_run_through_the_function_harness():
    for question in load_question_bank()[:25]:
        source = build_execution_source(question, "python", question["reference_solution_python"])
        for case in question["test_cases"]:
            run = subprocess.run(
                [sys.executable, "-c", source],
                input=case["input"],
                text=True,
                capture_output=True,
                check=True,
                timeout=5,
            )
            assert run.stdout.strip() == case["expected_output"], (
                question["id"], case["test_number"], run.stdout, case["expected_output"]
            )
