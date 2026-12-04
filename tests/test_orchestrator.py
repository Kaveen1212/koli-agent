import pytest

from app.agent.orchestrator import process_message


@pytest.mark.needs_gemini
def test_process_message_returns_response_and_blocks():
    out = process_message(user_id="test_user", message="Hello")
    assert isinstance(out["response"], str), "response must be a string"
    assert len(out["response"]) > 0, "Response must not be empty"
    assert isinstance(out["blocks"], list)


@pytest.mark.needs_gemini
def test_process_message_no_image():
    out = process_message(user_id="test_user_2", message="Show me some art", image_url=None)
    assert isinstance(out["response"], str) and isinstance(out["blocks"], list)
