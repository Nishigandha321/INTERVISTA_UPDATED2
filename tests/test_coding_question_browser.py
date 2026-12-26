import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from database import Base
from models import CodingAttempt, CodingQuestionResult, User
from services.coding import routes
from services.coding.evaluator import find_question, load_question_bank
from services.coding.routes import create_coding_router


@pytest.fixture
def coding_client(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    with sessions() as db:
        db.add(User(username="browser-user", password="not-used"))
        db.commit()

    def get_db():
        db = sessions()
        try:
            yield db
        finally:
            db.close()

    def get_current_user(request, db):
        return db.query(User).filter_by(username="browser-user").one_or_none()

    app = FastAPI()
    app.include_router(create_coding_router(get_current_user, get_db))
    expected_by_input = {
        case["input"]: case["expected_output"]
        for question in load_question_bank()
        for case in question["test_cases"]
    }

    def validate_language(language):
        return "python-3.14" if language == "python" else "g++-15"

    async def execute(source_code, language, stdin):
        return {
            "status": {"id": 3, "description": "Accepted"},
            "status_id": 3,
            "stdout": expected_by_input[stdin] + "\n",
            "stderr": "",
            "compile_output": None,
            "time": "0.01",
            "memory": 512,
        }

    monkeypatch.setattr(routes.coding_execution_service, "validate_language", validate_language)
    monkeypatch.setattr(routes.coding_execution_service, "execute", execute)
    with TestClient(app) as client:
        yield client, sessions
    engine.dispose()


def test_catalogue_and_workspace_are_mutually_exclusive_and_hide_private_data(coding_client):
    client, _ = coding_client
    page = client.get("/coding")
    assert page.status_code == 200
    assert 'id="topic-filter"' in page.text
    assert 'id="difficulty-filter"' in page.text
    assert 'id="question-list"' in page.text
    assert 'id="coding-workspace"' not in page.text
    assert 'id="monaco-editor"' not in page.text
    assert 'id="language-select"' not in page.text
    assert 'id="run-code"' not in page.text
    assert 'id="submit-code"' not in page.text
    assert "monaco-editor@" not in page.text
    solve_page = client.get("/coding/solve/1")
    assert solve_page.status_code == 200
    assert 'data-question-id="1"' in solve_page.text
    assert 'id="question-browser"' not in solve_page.text
    assert 'id="coding-workspace" class="coding-workspace"' in solve_page.text
    assert 'id="monaco-editor"' in solve_page.text
    assert 'id="language-select"' in solve_page.text
    assert client.get("/coding/solve/99999").status_code == 404

    listed = client.get("/api/coding/questions")
    assert listed.status_code == 200
    bank = load_question_bank()
    assert {item["topic"] for item in listed.json()} == {item["topic"] for item in bank}
    assert len(listed.json()) == 150
    assert all(item.get("description") for item in listed.json())
    assert len({item["topic"] for item in listed.json()}) == 18
    detail = client.get("/api/coding/questions/1")
    assert detail.status_code == 200
    assert detail.json()["title"] == find_question(1)["title"]
    assert "reference_solution_python" not in detail.json()
    assert "test_cases" not in detail.json()
    assert client.get("/api/coding/questions/99999").status_code == 404


def test_selected_question_switch_run_submit_report_and_storage(coding_client):
    client, sessions = coding_client
    first = client.post("/api/coding/attempt/start", json={"question_id": 1})
    assert first.status_code == 200, first.text
    first_data = first.json()
    assert first_data["question"]["id"] == 1
    assert first_data["total_questions"] == 1
    with sessions() as db:
        attempt = db.query(CodingAttempt).filter_by(id=first_data["attempt_id"]).one()
        rows = db.query(CodingQuestionResult).filter_by(coding_attempt_id=attempt.id).all()
        assert attempt.total_questions == 1 and attempt.total_test_cases == 5
        assert [row.question_id for row in rows] == [1]

    second = client.post("/api/coding/attempt/start", json={"question_id": 7})
    assert second.status_code == 200 and second.json()["question"]["id"] == 7
    resumed = client.post("/api/coding/attempt/start", json={"question_id": 1})
    assert resumed.status_code == 200
    assert resumed.json()["attempt_id"] == first_data["attempt_id"]

    question = resumed.json()["question"]
    body = {
        "attempt_id": resumed.json()["attempt_id"],
        "question_id": question["id"],
        "language": "python",
        "source_code": question["starter_code_python"],
    }
    run = client.post("/api/coding/run", json=body)
    assert run.status_code == 200
    assert len(run.json()["results"]) == 3
    submitted = client.post("/api/coding/submit", json=body)
    assert submitted.status_code == 200 and submitted.json()["completed"] is True
    report = client.get(f"/api/coding/attempt/{first_data['attempt_id']}/result")
    assert report.status_code == 200
    assert report.json()["total_questions"] == 1
    assert report.json()["questions"][0]["question_id"] == 1
    with sessions() as db:
        stored = db.query(CodingAttempt).filter_by(id=first_data["attempt_id"]).one()
        result = db.query(CodingQuestionResult).filter_by(coding_attempt_id=stored.id).one()
        assert stored.status == "completed" and stored.attempted_questions == 1
        assert result.submission_count == 1


def test_invalid_selected_question_is_rejected(coding_client):
    client, _ = coding_client
    assert client.post("/api/coding/attempt/start", json={"question_id": 99999}).status_code == 404
    assert client.post("/api/coding/attempt/start", json={"question_id": "1"}).status_code == 422
