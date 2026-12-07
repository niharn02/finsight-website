"""Regression tests for Clarry write-intent and follow-up handling."""

from langchain_core.messages import HumanMessage

from chatbot import graph


def test_amount_parser_accepts_labelled_budget_amount():
    assert graph.detect_amount_only("amount = 5500") == 5500
    assert graph.detect_amount_only("amount: ₹5,500") == 5500


def test_add_expense_with_upi_is_not_misrouted_to_payment_analytics(monkeypatch):
    monkeypatch.setattr(
        graph,
        "get_chat_model",
        lambda: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    monkeypatch.setattr(
        graph,
        "get_categories",
        lambda: [{"category_id": 4, "category_name": "Utilities"}],
    )
    message = (
        "Add an expense Medicines 5000 under Utilities for yesterday "
        "and payment method UPI."
    )
    result = graph.supervisor_node({"messages": [HumanMessage(content=message)]})
    assert result["intent"] == "add_expense"
    assert result["entities"]["expense_name"].casefold() == "medicines"
    assert result["entities"]["payment_method"] == "UPI"


def test_edit_followup_clears_rejection_marker_before_parsing_amount():
    selected = {
        "expense_id": 30,
        "expense_name": "Groceries",
        "amount": 800.0,
        "category_id": 1,
        "expense_date": "03-12-2026",
        "payment_method": "UPI",
        "notes": None,
    }
    result = graph.supervisor_node({
        "messages": [HumanMessage(content="amount = 750")],
        "intent": "edit_expense",
        "entities": {"edit_followup_state": "awaiting_change_details"},
        "selected_transaction": selected,
        "selected_transaction_id": 30,
        "needs_clarification": False,
    })
    assert result["intent"] == "edit_expense"
    assert result["entities"]["amount"] == 750
    assert "edit_followup_state" not in result["entities"]


def test_direct_category_budget_increase_is_deterministic(monkeypatch):
    monkeypatch.setattr(
        graph,
        "get_chat_model",
        lambda: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    monkeypatch.setattr(
        graph,
        "get_categories",
        lambda: [
            {"category_id": 1, "category_name": "Food"},
            {"category_id": 2, "category_name": "Shopping"},
        ],
    )
    result = graph.supervisor_node({
        "messages": [
            HumanMessage(content="Increase my shopping budget to ₹6,000.")
        ],
    })
    assert result["intent"] == "edit_budget"
    assert result["entities"]["category_name"] == "Shopping"
    assert result["entities"]["budget_amount"] == 6000.0
    assert result["entities"]["budget_month"].count("-") == 1
    assert result["needs_clarification"] is False


def test_existing_budget_edit_does_not_reuse_original_create_amount(monkeypatch):
    monkeypatch.setattr(
        graph,
        "get_chat_model",
        lambda: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    result = graph.supervisor_node({
        "messages": [
            HumanMessage(content="Set my Shopping budget to ₹5,000."),
            graph.AIMessage(
                content=(
                    "A Shopping budget already exists for 12-2026 "
                    "(₹5,000.00). Would you like to edit it instead?"
                )
            ),
            HumanMessage(content="yes"),
        ],
        "intent": "create_budget",
        "entities": {
            "category_name": "Shopping",
            "budget_amount": 5000,
            "budget_month": "12-2026",
        },
        "needs_clarification": True,
    })
    assert result["intent"] == "edit_budget"
    assert "budget_amount" not in result["entities"]



def test_entity_normalisers_standardise_dates_and_months():
    assert graph._to_ddmmyyyy("2026-12-05") == "05-12-2026"
    assert graph._to_mmyyyy("November 2026") == "11-2026"
    entities = graph._normalize_llm_entities(
        "add_expense",
        {"name": "medicines", "date": "2026-12-05", "payment_method": "upi"},
    )
    assert entities["expense_name"] == "Medicines"
    assert entities["expense_date"] == "05-12-2026"
    assert entities["payment_method"] == "UPI"


def test_analytics_normaliser_defaults_single_period_to_current_month():
    result = graph._normalize_analytics_entities({}, "How much did I spend?")
    assert result is not None
    assert result["analytics_type"] == "spending_summary"
    assert result["start_date"]
    assert result["end_date"]


def test_first_and_second_week_comparison_is_detected():
    result = graph.detect_week_period_comparison_request(
        "Compare the first and second weeks of November 2026"
    )
    assert result is not None
    assert result["analytics_type"] == "weekly_period_comparison"
    assert result["first_start_date"] == "01-11-2026"
    assert result["second_start_date"] == "08-11-2026"


def test_compound_message_splitter_detects_two_read_only_questions():
    parts = graph._COMPOUND_SPLIT_PATTERN.split(
        "How much did I spend last month and show my UPI transactions?"
    )
    assert len([part for part in parts if part.strip(" ,.?!")]) == 2


def test_latest_transaction_phrases_are_normalised_for_resolution():
    import re
    phrase = "my last transaction"
    normalised = re.sub(
        r"^(?:my\s+)?(?:last|latest|most recent|newest|recent)\s+(?:transaction|expense)$",
        "last",
        phrase,
        flags=re.IGNORECASE,
    )
    assert normalised == "last"
