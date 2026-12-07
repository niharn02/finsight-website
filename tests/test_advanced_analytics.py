"""Regression tests for Clarry's deterministic advanced analytics."""

from datetime import date

from chatbot import advanced_analytics as aa


TODAY = date(2026, 12, 3)


def test_extended_periods_use_indian_financial_year_and_calendar_quarters():
    assert aa.resolve_extended_period("FY 2025-26", TODAY) == (
        date(2025, 4, 1),
        date(2026, 3, 31),
        "FY 2025-26 (01 Apr 2025 – 31 Mar 2026)",
    )
    quarter = aa.resolve_extended_period("Q3 2026", TODAY)
    assert quarter[:2] == (date(2026, 7, 1), date(2026, 9, 30))


def test_rolling_periods_include_today_and_requested_number_of_days():
    start, end, _ = aa.resolve_extended_period("last 30 days", TODAY)
    assert start == date(2026, 11, 4)
    assert end == TODAY


def test_transaction_lists_for_a_year_are_not_misclassified_as_analytics(monkeypatch):
    monkeypatch.setattr(aa, "get_categories", lambda: [])
    assert aa.detect_advanced_analytics_requests(
        "Show my expenses in 2025", today=TODAY
    ) == []
    assert aa.detect_advanced_analytics_requests(
        "List my transactions for 2025", today=TODAY
    ) == []


def test_year_over_year_insights_produce_one_comparison_request(monkeypatch):
    monkeypatch.setattr(aa, "get_categories", lambda: [])
    found = aa.detect_advanced_analytics_requests(
        "Give me year over year spending insights", today=TODAY
    )
    assert len(found) == 1
    assert found[0]["analytics_type"] == "year_comparison"
    assert found[0]["current_year"] == 2026
    assert found[0]["previous_year"] == 2025


def test_category_followup_preserves_the_previous_period(monkeypatch):
    monkeypatch.setattr(
        aa, "get_categories",
        lambda: [{"category_name": "Food"}, {"category_name": "Transport"}],
    )
    previous = {
        "analytics_type": "spending_insights",
        "start_date": "01-11-2026",
        "end_date": "30-11-2026",
        "period_label": "November 2026",
    }
    result = aa.resolve_advanced_followup(
        "And Food", previous, today=TODAY
    )
    assert result["category_name"] == "Food"
    assert result["start_date"] == "01-11-2026"
    assert result["end_date"] == "30-11-2026"


def test_yearly_summary_uses_real_expense_rows(monkeypatch):
    monkeypatch.setattr(
        aa, "_load_all_expenses",
        lambda: [{
            "date": date(2025, 11, 15),
            "amount": 200.0,
            "category": "Food",
            "payment_method": "UPI",
            "name": "Lunch",
        }],
    )
    response = aa.advanced_analytics_response(
        {
            "analytics_type": "yearly_summary",
            "start_date": "01-01-2025",
            "end_date": "31-12-2025",
            "period_label": "2025",
        },
        today=TODAY,
    )
    assert "₹200.00" in response
    assert "November 2025" in response


def test_historical_week_over_week_is_not_replaced_with_recent_weeks(monkeypatch):
    monkeypatch.setattr(aa, "get_categories", lambda: [])
    assert aa.detect_advanced_analytics_requests(
        "Compare my week over week spending in 2025", today=TODAY
    ) == []


def test_invalid_explicit_date_is_not_silently_defaulted_to_current_month():
    def strict_period_resolver(message, today=None):
        # Mirror the graph resolver's strict explicit-date validation.
        from datetime import datetime
        import re

        match = re.search(r"(\d{1,2})-(\d{1,2})-(\d{4})", message)
        if match:
            day, month, year = map(int, match.groups())
            selected = date(year, month, day)
            return selected, selected
        return date(today.year, today.month, 1), today

    try:
        aa.detect_advanced_analytics_requests(
            "Give me spending insights from 31-02-2026",
            resolve_period=strict_period_resolver,
            today=TODAY,
        )
    except ValueError:
        return
    raise AssertionError("An invalid explicit date must not fall back to this month.")



def test_highest_spending_month_question_routes_to_yearly_summary(monkeypatch):
    monkeypatch.setattr(aa, "get_categories", lambda: [])
    found = aa.detect_advanced_analytics_requests(
        "Which month had the highest expenses?", today=TODAY
    )
    assert len(found) == 1
    assert found[0]["analytics_type"] == "yearly_summary"
    assert found[0]["start_date"] == "01-01-2026"


def test_monthly_percentage_change_routes_to_month_over_month(monkeypatch):
    monkeypatch.setattr(aa, "get_categories", lambda: [])
    found = aa.detect_advanced_analytics_requests(
        "Show the percentage increase or decrease in my monthly spending.",
        today=TODAY,
    )
    assert len(found) == 1
    assert found[0]["analytics_type"] == "month_over_month"


def test_current_week_spending_increase_routes_to_weekly_comparison(monkeypatch):
    monkeypatch.setattr(aa, "get_categories", lambda: [])
    found = aa.detect_advanced_analytics_requests(
        "Did my spending increase this week?", today=TODAY
    )
    assert len(found) == 1
    assert found[0]["analytics_type"] == "week_over_week"


def test_spending_insights_are_grouped_into_overview_and_highlights(monkeypatch):
    monkeypatch.setattr(
        aa, "_load_all_expenses",
        lambda: [{
            "date": date(2026, 12, 1),
            "amount": 100.0,
            "category": "Food",
            "payment_method": "UPI",
            "name": "Lunch",
        }],
    )
    response = aa.advanced_analytics_response(
        {
            "analytics_type": "spending_insights",
            "start_date": "01-12-2026",
            "end_date": "03-12-2026",
            "period_label": "December 2026",
        },
        today=TODAY,
    )
    assert "## At a glance" in response
    assert "## Spending highlights" in response
    assert "## Spending patterns" in response
    assert "•" in response
    assert "**Overview**" not in response



def test_weekly_spending_pattern_routes_to_weekday_analysis(monkeypatch):
    monkeypatch.setattr(aa, "get_categories", lambda: [])
    found = aa.detect_advanced_analytics_requests(
        "Show my weekly spending pattern.", today=TODAY
    )
    assert len(found) == 1
    assert found[0]["analytics_type"] == "weekday_analysis"
    assert found[0]["start_date"] == "05-09-2026"
    assert found[0]["end_date"] == "03-12-2026"

def test_budget_analysis_uses_scannable_category_performance_layout(monkeypatch):
    monkeypatch.setattr(
        aa, "_budget_overview",
        lambda month: {
            "success": True,
            "total_budget": 7000,
            "total_spending": 4500,
            "categories": [
                {"category_name": "Food", "budget_amount": 4000, "total_spending": 2000},
                {"category_name": "Entertainment", "budget_amount": 1000, "total_spending": 1500},
                {"category_name": "Travel", "budget_amount": 2000, "total_spending": 1000},
            ],
        },
    )
    response = aa.advanced_analytics_response(
        {"analytics_type": "budget_analysis", "budget_month": "12-2026"},
        today=date(2026, 12, 7),
    )
    assert "## Budget summary" in response
    assert "## Spending pace" in response
    assert "## Category-wise performance" in response
    assert "## Category summary" in response
    assert "**Entertainment** — **Over budget by ₹500.00**" in response
    assert "50.0%" in response
    assert "**Over budget:** 1" in response
