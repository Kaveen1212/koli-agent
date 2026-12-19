"""Real-stack follow-ups: commission picks the viewed work, filter_shop stays on the shop
page, and a Stop does not spam LangChain's callback-error log."""
import logging
import threading

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.agent.commission import COMMISSION_PROMPT
from app.agent.page_actions import PAGE_ACTIONS_RULES
from app.agent.steps import StepEmitter, TurnCancelled
from app.agent.tools.shop import filter_shop


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_commission_prompt_says_the_viewed_work_wins():
    text = _flat(COMMISSION_PROMPT)
    assert "viewing a work" in text
    assert '"this", "like this"' in text
    assert "use the viewed work" in text
    assert "names or clearly points to" in text


def test_filter_shop_rules_keep_browse_asks_on_cards():
    text = _flat(PAGE_ACTIONS_RULES)
    assert "only when a note says the shopper is on the shop page" in text
    assert "search_art or filter_by_category" in text
    assert "ask to see or filter the shop itself" in text


def test_filter_shop_docstring_matches_the_rules():
    doc = _flat(filter_shop.description)
    assert "shop page" in doc
    assert "search_art or filter_by_category" in doc


def test_stop_does_not_log_a_callback_error(caplog):
    cancel = threading.Event()
    em = StepEmitter(None, cancel=cancel)
    model = GenericFakeChatModel(messages=iter([AIMessage(content="hi")]))
    cancel.set()
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(TurnCancelled):
            model.invoke("x", config={"callbacks": [em]})
    assert not [r for r in caplog.records if "TurnCancelled" in r.getMessage()]


def test_other_callback_errors_are_still_logged(caplog):
    class Boom(StepEmitter):
        def on_chat_model_start(self, *a, **k):
            raise RuntimeError("real bug")

    model = GenericFakeChatModel(messages=iter([AIMessage(content="hi")]))
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(RuntimeError):
            model.invoke("x", config={"callbacks": [Boom(None)]})
    assert any("real bug" in r.getMessage() for r in caplog.records)
