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
    assert result["analytics_type"] == "total_spending"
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


def test_category_wise_spending_phrase_is_detected():
    result = graph.detect_period_analytics_request(
        "Show my spending category-wise this month."
    )
    assert result is not None
    assert result["analytics_type"] == "category_percentages"


def test_first_week_period_resolves_to_first_seven_calendar_days():
    from datetime import date

    start, end = graph._resolve_analytics_period(
        "How much did I spend in the first week of this month?",
        today=date(2026, 12, 7),
    )
    assert start == date(2026, 12, 1)
    assert end == date(2026, 12, 7)


def test_first_and_second_week_comparison_phrase_is_detected():
    from datetime import date

    result = graph.detect_week_period_comparison_request(
        "Compare my first week and second week spending",
        today=date(2026, 12, 7),
    )
    assert result is not None
    assert result["analytics_type"] == "weekly_period_comparison"
    assert result["first_start_date"] == "01-12-2026"
    assert result["first_end_date"] == "07-12-2026"
    assert result["second_start_date"] == "08-12-2026"
    assert result["second_end_date"] == "14-12-2026"


def test_second_week_followup_reuses_previous_month():
    result = graph.resolve_analytics_week_followup(
        "and second week?",
        "analytics",
        {
            "analytics_type": "total_spending",
            "start_date": "01-12-2026",
            "end_date": "07-12-2026",
            "period_label": "1st week of December 2026",
        },
    )
    assert result is not None
    assert result["start_date"] == "08-12-2026"
    assert result["end_date"] == "14-12-2026"
    assert result["period_label"] == "2nd week of December 2026"


def test_upi_and_credit_card_comparison_is_detected():
    from datetime import date

    result = graph.detect_payment_method_comparison_request(
        "Compare my UPI and Credit Card spending.",
        today=date(2026, 12, 7),
    )
    assert result is not None
    assert result["analytics_type"] == "payment_method_comparison"
    assert result["payment_methods"] == ["UPI", "Credit Card"]
    assert result["start_date"] == "01-12-2026"
    assert result["end_date"] == "07-12-2026"


def test_compound_top_expenses_and_average_daily_spending_are_split(monkeypatch):
    monkeypatch.setattr(graph, "get_categories", lambda: [])
    monkeypatch.setattr(
        graph,
        "get_chat_model",
        lambda: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    result = graph._classify_compound_message(
        "Show my top 5 expenses and my average daily spending."
    )
    assert result is not None
    assert len(result["multi_requests"]) == 2
    assert result["multi_requests"][0]["entities"]["analytics_type"] == "top_expenses"
    assert result["multi_requests"][1]["entities"]["analytics_type"] == "average_daily_spending"


def test_compound_total_and_highest_category_are_split(monkeypatch):
    monkeypatch.setattr(graph, "get_categories", lambda: [])
    monkeypatch.setattr(
        graph,
        "get_chat_model",
        lambda: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    result = graph._classify_compound_message(
        "How much did I spend this month and which category was highest?"
    )
    assert result is not None
    assert len(result["multi_requests"]) == 2
    assert result["multi_requests"][0]["entities"]["analytics_type"] == "total_spending"
    assert result["multi_requests"][1]["entities"]["analytics_type"] == "category_rank"


def test_payment_method_comparison_node_uses_database_analytics(monkeypatch):
    monkeypatch.setattr(
        graph,
        "get_payment_method_analysis",
        lambda start, end: {
            "payment_methods": [
                {"payment_method": "UPI", "total_spending": 1200, "transaction_count": 3, "percentage": 60},
                {"payment_method": "Credit Card", "total_spending": 800, "transaction_count": 2, "percentage": 40},
            ]
        },
    )
    result = graph.analytics_node({
        "entities": {
            "analytics_type": "payment_method_comparison",
            "payment_methods": ["UPI", "Credit Card"],
            "start_date": "01-12-2026",
            "end_date": "07-12-2026",
            "period_label": "December 2026",
        },
        "messages": [HumanMessage(content="Compare my UPI and Credit Card spending.")],
    })
    assert "UPI" in result["response"]
    assert "Credit Card" in result["response"]
    assert "₹1,200.00" in result["response"]
    assert "₹800.00" in result["response"]
    assert "₹400.00" in result["response"]


def test_monthly_total_comparison_detects_overall_spending_question():
    from datetime import date

    result = graph.detect_monthly_total_comparison_request(
        "Did my spending increase or decrease compared with last month?",
        today=date(2026, 12, 7),
    )
    assert result is not None
    assert result["analytics_type"] == "monthly_total_comparison"
    assert result["current_month"] == "12-2026"
    assert result["previous_month"] == "11-2026"


def test_monthly_total_comparison_reports_total_not_category_change(monkeypatch):
    monkeypatch.setattr(
        graph,
        "compare_monthly_spending",
        lambda current_month, previous_month: {
            "current_total": 12465,
            "previous_total": 10000,
            "spending_difference": 2465,
            "percentage_change": 24.65,
        },
    )
    result = graph.analytics_node({
        "entities": {
            "analytics_type": "monthly_total_comparison",
            "current_month": "12-2026",
            "previous_month": "11-2026",
        },
        "messages": [
            HumanMessage(content="Did my spending increase compared with last month?")
        ],
    })
    assert "increased" in result["response"]
    assert "₹2,465.00" in result["response"]
    assert "₹12,465.00" in result["response"]
    assert "₹10,000.00" in result["response"]

def test_expense_name_search_supports_expenses_for_phrase(monkeypatch):
    monkeypatch.setattr(
        graph,
        "get_categories",
        lambda: [
            {"category_id": 1, "category_name": "Food"},
            {"category_id": 2, "category_name": "Healthcare"},
        ],
    )
    result = graph.detect_transaction_filter_request(
        "Show my expenses for medicines"
    )
    assert result is not None
    assert result["expense_name"] == "medicines"
    assert "category_name" not in result


def test_weekly_spending_pattern_means_week_over_week_not_weekday():
    from datetime import date

    requests = graph.detect_advanced_analytics_requests(
        "Show my weekly spending pattern.",
        today=date(2026, 12, 7),
    )
    assert len(requests) == 1
    assert requests[0]["analytics_type"] == "week_over_week"
    assert requests[0]["weeks"] == 4


def test_month_followup_preserves_previous_category_breakdown():
    from datetime import date

    result = graph.resolve_analytics_period_followup(
        "and last month?",
        "analytics",
        {
            "analytics_type": "category_percentages",
            "start_date": "01-12-2026",
            "end_date": "07-12-2026",
            "period_label": "December 2026",
        },
        today=date(2026, 12, 7),
    )
    assert result is not None
    assert result["analytics_type"] == "category_percentages"
    assert result["start_date"] == "01-11-2026"
    assert result["end_date"] == "30-11-2026"
    assert result["period_label"] == "November 2026"

def test_medicines_expense_search_routes_to_transaction_query(monkeypatch):
    monkeypatch.setattr(graph, "get_categories", lambda: [])
    monkeypatch.setattr(
        graph,
        "get_chat_model",
        lambda: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    result = graph.supervisor_node({
        "messages": [HumanMessage(content="Show my expenses for medicines")]
    })
    assert result["intent"] == "transaction_query"
    assert result["entities"]["expense_name"] == "medicines"



def test_weekly_spending_pattern_does_not_append_monthly_insights():
    from datetime import date
    from chatbot.advanced_analytics import detect_advanced_analytics_requests

    requests = detect_advanced_analytics_requests(
        "Show my weekly spending pattern.",
        today=date(2026, 12, 7),
    )
    assert [item["analytics_type"] for item in requests] == ["week_over_week"]


def test_category_rank_detects_has_the_highest_spending():
    result = graph.detect_category_rank_request(
        "Which category has the highest spending?"
    )
    assert result is not None
    assert result["analytics_type"] == "category_rank"
    assert result["rank"] == 1


def test_category_breakdown_followed_by_last_month_is_two_period_requests(monkeypatch):
    from datetime import date
    monkeypatch.setattr(
        graph,
        "_resolve_analytics_period",
        lambda message, today=None: (
            date(2026, 12, 1), date(2026, 12, 7)
        ) if "this month" in str(message).casefold() else (
            date(2026, 11, 1), date(2026, 11, 30)
        ),
    )
    result = graph._classify_compound_message(
        "Show my category-wise spending for this month followed by and last month?"
    )
    assert result is not None
    requests = result["multi_requests"]
    assert len(requests) == 2
    assert [item["entities"]["analytics_type"] for item in requests] == [
        "category_percentages", "category_percentages"
    ]
    assert requests[0]["entities"]["start_date"] == "01-12-2026"
    assert requests[1]["entities"]["start_date"] == "01-11-2026"
    assert requests[1]["entities"]["end_date"] == "30-11-2026"


def test_compound_remaining_budget_and_highest_spending_category_routes_rank(monkeypatch):
    monkeypatch.setattr(graph, "get_categories", lambda: [])
    monkeypatch.setattr(
        graph,
        "get_chat_model",
        lambda: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    result = graph._classify_compound_message(
        "What is my remaining budget and which category has the highest spending?"
    )
    assert result is not None
    assert len(result["multi_requests"]) == 2
    assert result["multi_requests"][0]["intent"] == "budget_query"
    assert result["multi_requests"][1]["entities"]["analytics_type"] == "category_rank"


def test_weekly_spending_pattern_defaults_to_current_calendar_month():
    from datetime import date

    requests = graph.detect_advanced_analytics_requests(
        "Show my weekly spending pattern.",
        today=date(2026, 12, 7),
    )
    assert len(requests) == 1
    item = requests[0]
    assert item["analytics_type"] == "week_over_week"
    assert item["period_mode"] is True
    assert item["start_date"] == "01-12-2026"
    assert item["end_date"] == "07-12-2026"
    assert item["period_label"] == "December 2026"


def test_weekly_spending_pattern_for_last_month_uses_previous_calendar_month():
    from datetime import date

    requests = graph.detect_advanced_analytics_requests(
        "Show my weekly spending pattern for last month.",
        resolve_period=graph._resolve_analytics_period,
        today=date(2026, 12, 7),
    )
    assert len(requests) == 1
    item = requests[0]
    assert item["period_mode"] is True
    assert item["start_date"] == "01-11-2026"
    assert item["end_date"] == "30-11-2026"
    assert item["period_label"] == "November 2026"


def test_weekly_spending_pattern_for_named_month_and_year():
    from datetime import date

    requests = graph.detect_advanced_analytics_requests(
        "Show my weekly spending pattern for November 2025.",
        resolve_period=graph._resolve_analytics_period,
        today=date(2026, 12, 7),
    )
    assert len(requests) == 1
    item = requests[0]
    assert item["period_mode"] is True
    assert item["start_date"] == "01-11-2025"
    assert item["end_date"] == "30-11-2025"
    assert item["period_label"] == "November 2025"


def test_weekly_spending_pattern_report_groups_only_requested_dates():
    from datetime import date
    from chatbot.advanced_analytics import _week_over_week

    rows = [
        {"date": date(2026, 11, 1), "amount": 100.0, "category": "Food"},
        {"date": date(2026, 11, 2), "amount": 200.0, "category": "Food"},
        {"date": date(2026, 12, 1), "amount": 900.0, "category": "Food"},
    ]
    response = _week_over_week(
        {
            "period_mode": True,
            "start_date": "01-11-2026",
            "end_date": "30-11-2026",
            "period_label": "November 2026",
        },
        date(2026, 12, 7),
        rows,
    )
    assert "Weekly Spending Pattern" in response
    assert "November 2026" in response
    assert "₹100.00" in response
    assert "₹200.00" in response
    assert "₹900.00" not in response
    assert "01 Dec" not in response



def test_weekly_pattern_defaults_to_current_calendar_month():
    from datetime import date
    from chatbot import advanced_analytics

    today = date(2026, 12, 7)
    requests = advanced_analytics.detect_advanced_analytics_requests(
        "Show my weekly spending pattern",
        resolve_period=graph._resolve_analytics_period,
        today=today,
    )
    assert len(requests) == 1
    item = requests[0]
    assert item["analytics_type"] == "week_over_week"
    assert item["period_mode"]
    assert item["start_date"] == "01-12-2026"
    assert item["end_date"] == "07-12-2026"
    assert item["period_label"] == "December 2026"


def test_weekly_pattern_last_month_uses_only_previous_calendar_month():
    from datetime import date
    from chatbot import advanced_analytics

    today = date(2026, 12, 7)
    requests = advanced_analytics.detect_advanced_analytics_requests(
        "Show my weekly spending pattern for last month",
        resolve_period=graph._resolve_analytics_period,
        today=today,
    )
    assert len(requests) == 1
    item = requests[0]
    assert item["analytics_type"] == "week_over_week"
    assert item["start_date"] == "01-11-2026"
    assert item["end_date"] == "30-11-2026"
    assert item["period_label"] == "November 2026"


def test_weekly_pattern_named_month_and_year_is_resolved():
    from datetime import date
    from chatbot import advanced_analytics

    requests = advanced_analytics.detect_advanced_analytics_requests(
        "Show my weekly spending pattern for November 2026",
        resolve_period=graph._resolve_analytics_period,
        today=date(2026, 12, 7),
    )
    assert len(requests) == 1
    assert requests[0]["start_date"] == "01-11-2026"
    assert requests[0]["end_date"] == "30-11-2026"


def test_weekly_pattern_date_range_is_preserved():
    from datetime import date
    from chatbot import advanced_analytics

    requests = advanced_analytics.detect_advanced_analytics_requests(
        "Show my weekly spending pattern from 1 November 2026 to 20 November 2026",
        resolve_period=graph._resolve_analytics_period,
        today=date(2026, 12, 7),
    )
    assert len(requests) == 1
    assert requests[0]["start_date"] == "01-11-2026"
    assert requests[0]["end_date"] == "20-11-2026"


def test_weekly_pattern_response_buckets_are_clipped_to_requested_month():
    from datetime import date
    from chatbot import advanced_analytics

    rows = [
        {"date": date(2026, 10, 31), "amount": 999.0, "category": "Food"},
        {"date": date(2026, 11, 1), "amount": 100.0, "category": "Food"},
        {"date": date(2026, 11, 8), "amount": 200.0, "category": "Food"},
        {"date": date(2026, 11, 30), "amount": 300.0, "category": "Food"},
        {"date": date(2026, 12, 1), "amount": 888.0, "category": "Food"},
    ]
    response = advanced_analytics._week_over_week(
        {
            "period_mode": True,
            "start_date": "01-11-2026",
            "end_date": "30-11-2026",
            "period_label": "November 2026",
        },
        date(2026, 12, 7),
        rows,
    )
    assert "November 2026" in response
    assert "₹999.00" not in response
    assert "₹888.00" not in response
    assert "₹600.00" in response
