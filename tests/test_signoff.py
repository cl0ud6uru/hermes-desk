"""No remote requests, audio hardware or captured speech."""

import pytest

from desk import signoff


def test_primary_goodbyes_also_work_without_the_optional_model(monkeypatch):
    monkeypatch.setattr(signoff, "local_model", lambda: None)
    for text in (
        "I'm done.",
        "That’s all I needed!",
        "Thanks, Hermes. I am all done.",
        "Okay, I think we're done for now, thanks!",
        "Alright. Talk to you later!",
    ):
        assert signoff.natural_signoff(text), text
    assert not signoff.natural_signoff("That completely answers my questions.")


def test_questions_quotes_tasks_and_continuations_do_not_end_calls():
    for text in (
        "Thanks!",
        "I'm good",
        "Goodnight",
        "I'm not done",
        "I’m done cooking.",
        "I’m done with the report",
        "No, don't hang up",
        "No goodbye",
        "Are we done?",
        "She's saying goodbye",
        "What if I say I'm done",
        "'I'm done'",
        "I am almost done",
        "That's all I needed for the report",
        "I’m done, but I have another question.",
        "That is all I needed. Actually one more thing.",
        "That answers my first question.",
        "I have everything I need for dinner",
        "We can talk now",
        "Please say goodbye",
    ):
        assert not signoff.natural_signoff(text), text


def test_local_paraphrases_not_in_examples():
    if not signoff._ASSETS.exists():
        pytest.skip("Optional pinned MiniLM weights not installed")
    assert signoff.local_model() is not None
    for text in (
        "Okay, that completely answers my questions. Thanks!",
        "We should finish the chat.",
        "Thanks, that takes care of all the questions I had.",
        "I have no other questions.",
    ):
        assert signoff.natural_signoff(text), text
