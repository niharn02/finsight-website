"""
FinSight advanced analytics.

Adds the analytics the original graph did not cover:

  yearly_summary     yearly spending, month by month, with category split
  year_comparison    year over year (like-for-like when the year is ongoing)
  week_over_week     last N weeks with week-over-week change
  month_over_month   last N months with month-over-month change
  weekday_analysis   spending by day of week, weekday vs weekend
  spending_insights  deterministic highlights for a period
  budget_analysis    budget vs actual per category, pace, projection

It also provides resolve_extended_period(), which teaches the existing period
resolver about bare years ("in 2025"), "last 30 days", "last 2 weeks",
quarters ("Q3 2026", "last quarter") and Indian financial years
("this financial year", "FY 2025-26").

Design rules (same as the rest of FinSight):
  - Every number is computed in Python. The LLM never calculates.
  - Output is factual. No recommendations, no advice.
  - This module never imports graph.py (graph.py imports this module).
"""

import calendar
import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from chatbot.scoped_database import get_categories
from chatbot.tools import get_budget_overview_tool, get_expenses_tool

IST = ZoneInfo("Asia/Kolkata")

ADVANCED_ANALYTICS_TYPES = {
    "yearly_summary",
    "year_comparison",
    "week_over_week",
    "month_over_month",
    "weekday_analysis",
    "spending_insights",
    "budget_analysis",
}

_MONTH_RE = (
    r"january|february|march|april|may|june|july|august|september|sept|"
    r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec"
)
_MONTH_NUMBERS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7,
    "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12,
    "december": 12,
}
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
}
_NUMBER_TOKEN = r"\d{1,3}|" + "|".join(_NUMBER_WORDS)

_MUTATION_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:add|edit|delete|remove|update|change|modify|create|set)\b",
    re.IGNORECASE,
)


# --------------------------------------------------
# Small helpers
# --------------------------------------------------

def _today():
    return datetime.now(IST).date()


def _to_int(token, default=None):
    token = str(token).casefold()
    if token.isdigit():
        return int(token)
    return _NUMBER_WORDS.get(token, default)


def _to_float(value):
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _money(value):
    return f"₹{value:,.2f}"


def _dmy(value):
    """Parse a DD-MM-YYYY string."""
    return datetime.strptime(str(value), "%d-%m-%Y").date()


def _fmt(d):
    return d.strftime("%d-%m-%Y")


def _parse_date(value):
    """Parse the date formats the expense tool may return."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    for date_format in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(raw[:10], date_format).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _month_end(year, month):
    return date(year, month, calendar.monthrange(year, month)[1])


def _iter_months(start, end):
    months, year, month = [], start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.append((year, month))
        month += 1
        if month == 13:
            year, month = year + 1, 1
    return months


def _shift_month(year, month, delta):
    index = year * 12 + (month - 1) + delta
    return divmod(index, 12)[0], divmod(index, 12)[1] + 1


def _same_day_in_year(d, year):
    try:
        return d.replace(year=year)
    except ValueError:  # 29 February
        return date(year, d.month, 28)


def _label_range(start, end):
    if start == end:
        return start.strftime("%d %B %Y")
    if start.day == 1 and (start.year, start.month) == (end.year, end.month):
        return start.strftime("%B %Y")
    return f"{start.strftime('%d %b %Y')} – {end.strftime('%d %b %Y')}"


def _plural(count, word):
    return f"{count} {word}" + ("" if count == 1 else "s")


def _range_text(start, end):
    """Like _label_range, but a partial month is shown as an explicit range."""
    if start.day == 1 and end == _month_end(start.year, start.month):
        return start.strftime("%B %Y")
    if start == end:
        return start.strftime("%d %B %Y")
    return f"{start.strftime('%d %b')} – {end.strftime('%d %b %Y')}"


def _is_partial_month(year, month, today):
    return (year, month) == (today.year, today.month) and today != _month_end(year, month)


def _pct_text(new, old):
    """Signed percentage change, or None when the base is zero."""
    if abs(old) < 0.005:
        return None
    return f"{(new - old) / old * 100:+.1f}%"


def _change_phrase(new, old):
    """'higher by ₹X (+Y%)' style wording for a comparison sentence."""
    diff = new - old
    if abs(diff) < 0.005:
        return "unchanged"
    direction = "higher" if diff > 0 else "lower"
    pct = _pct_text(new, old)
    return f"{direction} by {_money(abs(diff))}" + (f" ({pct})" if pct else "")


def _detect_category(text):
    """Return the longest category name found in the text, if any."""
    try:
        categories = get_categories()
    except Exception:
        return None
    matches = []
    for item in categories or []:
        name = str(item.get("category_name") or "").strip()
        if name and re.search(
            r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])",
            text,
            re.IGNORECASE,
        ):
            matches.append(name)
    return max(matches, key=len) if matches else None


# --------------------------------------------------
# Data access (one fetch per answer, all maths in Python)
# --------------------------------------------------

def _load_all_expenses():
    rows = get_expenses_tool.invoke({})
    if not isinstance(rows, list):
        raise TypeError("Expense retrieval returned an invalid result.")
    cleaned = []
    for row in rows:
        row_date = _parse_date(row.get("expense_date"))
        if row_date is None:
            continue
        cleaned.append({
            "date": row_date,
            "amount": _to_float(row.get("amount")),
            "category": str(
                row.get("category_name") or row.get("category") or "Uncategorised"
            ),
            "payment_method": str(row.get("payment_method") or "Unknown"),
            "name": str(row.get("expense_name") or "Unknown"),
        })
    return cleaned


def _slice(rows, start, end, category=None):
    wanted = category.casefold() if category else None
    return [
        row for row in rows
        if start <= row["date"] <= end
        and (wanted is None or row["category"].casefold() == wanted)
    ]


def _total(rows):
    return sum(row["amount"] for row in rows)


def _by_category(rows):
    totals = {}
    for row in rows:
        totals[row["category"]] = totals.get(row["category"], 0.0) + row["amount"]
    return totals


def _by_month(rows):
    totals = {}
    for row in rows:
        key = (row["date"].year, row["date"].month)
        totals[key] = totals.get(key, 0.0) + row["amount"]
    return totals


def _by_day(rows):
    totals = {}
    for row in rows:
        totals[row["date"]] = totals.get(row["date"], 0.0) + row["amount"]
    return totals


# --------------------------------------------------
# Extended period resolver
# --------------------------------------------------

def _year_range(year, today):
    start = date(year, 1, 1)
    end = date(year, 12, 31)
    if year == today.year:
        end = today
    return start, end


def _financial_year(start_year, today):
    start = date(start_year, 4, 1)
    end = date(start_year + 1, 3, 31)
    if start > today:
        return None
    end = min(end, today)
    label = (
        f"FY {start_year}-{str(start_year + 1)[-2:]} "
        f"({start.strftime('%d %b %Y')} – {end.strftime('%d %b %Y')})"
    )
    return start, end, label


def _quarter(year, quarter, today):
    start_month = 3 * (quarter - 1) + 1
    start = date(year, start_month, 1)
    end = min(_month_end(year, start_month + 2), today) if start <= today else _month_end(year, start_month + 2)
    label = f"Q{quarter} {year} ({start.strftime('%b')} – {_month_end(year, start_month + 2).strftime('%b %Y')})"
    return start, end, label


def resolve_extended_period(message, today=None):
    """
    Resolve periods the base resolver does not understand.

    Returns (start, end, label) or None.

    Handles: "last 30 days", "past 2 weeks", "this/last quarter", "Q3 2026",
    "this/last financial year", "FY 2025-26", and bare years such as
    "in 2025" or "2025 spending".
    """
    text = str(message or "").casefold()
    today = today or _today()

    # Rolling days / weeks. "last week" (no number) stays with the base resolver.
    rolling = re.search(
        rf"\b(?:last|past)\s+({_NUMBER_TOKEN})\s+(days?|weeks?)\b", text
    )
    if rolling:
        count = _to_int(rolling.group(1), 1)
        days = count * 7 if rolling.group(2).startswith("week") else count
        days = max(1, min(days, 366))
        start = today - timedelta(days=days - 1)
        label = (
            f"Last {rolling.group(1)} {rolling.group(2)} "
            f"({start.strftime('%d %b')} – {today.strftime('%d %b %Y')})"
        )
        return start, today, label

    # Indian financial year (1 April – 31 March).
    explicit_fy = re.search(
        r"\b(?:fy|financial\s+year|fiscal\s+year)\s*'?(20\d{2})\s*[-/–]\s*(?:20)?\d{2}\b",
        text,
    )
    if explicit_fy:
        return _financial_year(int(explicit_fy.group(1)), today)
    current_fy_start = today.year if today.month >= 4 else today.year - 1
    if re.search(
        r"\b(?:this|current)\s+(?:financial|fiscal)\s+year\b|\b(?:this|current)\s+fy\b",
        text,
    ):
        return _financial_year(current_fy_start, today)
    if re.search(
        r"\b(?:last|previous)\s+(?:financial|fiscal)\s+year\b|\b(?:last|previous)\s+fy\b",
        text,
    ):
        return _financial_year(current_fy_start - 1, today)

    # Calendar quarters.
    current_quarter = (today.month - 1) // 3 + 1
    if re.search(r"\b(?:this|current)\s+quarter\b", text):
        return _quarter(today.year, current_quarter, today)
    if re.search(r"\b(?:last|previous)\s+quarter\b", text):
        year, quarter = today.year, current_quarter - 1
        if quarter == 0:
            year, quarter = year - 1, 4
        return _quarter(year, quarter, today)
    ordinal = {"first": 1, "second": 2, "third": 3, "fourth": 4}
    quarter_match = re.search(r"\bq([1-4])\b(?:[\s,]*(?:of\s+)?(20\d{2}))?", text)
    word_match = re.search(
        r"\b(first|second|third|fourth)\s+quarter(?:\s+of)?(?:\s+(20\d{2}))?", text
    )
    picked = quarter_match or word_match
    if picked:
        quarter = (
            int(picked.group(1)) if quarter_match else ordinal[picked.group(1)]
        )
        year = int(picked.group(2)) if picked.group(2) else today.year
        if not picked.group(2) and date(year, 3 * (quarter - 1) + 1, 1) > today:
            year -= 1
        return _quarter(year, quarter, today)

    # Bare year. Skipped when a month, a numeric date or a money word is present
    # so "amount 2025" or "November 2025" are never read as a year.
    blocked = (
        re.search(rf"\b(?:{_MONTH_RE})\b", text)
        or re.search(r"\d{1,2}[-/]\d{1,2}[-/]\d{4}", text)
        or re.search(
            r"₹|\brs\b|\brupees?\b|\bamount\b|\bworth\b|\bcost(?:ing)?\b|\bpriced?\b",
            text,
        )
    )
    if not blocked:
        year_match = (
            re.search(r"\b(?:in|for|during|throughout|year)\s+(20\d{2})\b", text)
            or re.search(
                r"(?<![-/\d])(20\d{2})\s+(?:spend\w*|expenses?|transactions?|"
                r"summary|analysis|total)\b",
                text,
            )
            or re.search(
                r"\b(?:spending|expenses?|transactions?|summary|analysis)\s+"
                r"(?:of\s+|in\s+|for\s+)?(20\d{2})\b",
                text,
            )
        )
        if year_match:
            year = int(year_match.group(1))
            start, end = _year_range(year, today)
            label = f"{year} (year to date)" if year == today.year else str(year)
            return start, end, label

    return None


def _single_period(text, today, resolve_period):
    """Resolve one period; defaults to the current calendar month."""
    extended = resolve_extended_period(text, today)
    if extended:
        return extended
    start, end = date(today.year, today.month, 1), today
    if resolve_period is not None:
        # Preserve validation errors from the shared resolver. Silently
        # falling back to the current month would answer a different question.
        start, end = resolve_period(text, today=today)
    return start, end, _label_range(start, end)


# --------------------------------------------------
# Detection (deterministic; no LLM call)
# --------------------------------------------------

_YOY_PHRASE_RE = re.compile(r"\byear[\s-]*(?:over|on|to)[\s-]*year\b|\byoy\b")
_COMPARE_WORD_RE = re.compile(
    r"\b(?:compare[ds]?|comparison|versus|vs\.?|against|than|difference|"
    r"changed?|more|less|higher|lower|increase[ds]?|decrease[ds]?|up|down)\b"
)
_WOW_RE = re.compile(
    r"\bweek[\s-]*(?:over|on|to)[\s-]*week\b|\bwow\b"
    r"|\bweekly\s+(?:change|growth|trend|trends|comparison|variation)\b"
    r"|\bweek\s+by\s+week\s+(?:change|comparison|trend)\b"
    r"|\b(?:did|has)\s+my\s+spending\s+(?:increase|decrease|go\s+up|go\s+down)\s+this\s+week\b"
    r"|\b(?:compare|comparison\s+of)\s+(?:my\s+)?(?:last|past)\s+\w+\s+weeks\b"
    r"|\b(?:last|previous)\s+week\s+(?:vs\.?|versus|compared\s+(?:to|with))\s+"
    r"(?:the\s+)?(?:week\s+before|two\s+weeks\s+ago|previous\s+week)\b"
    r"|\bweekly\s+spending(?:\s+patterns?)?\b"
    r"|\bweek[- ]by[- ]week\s+(?:spending|expenses?)\b"
    r"|\bweekly\s+patterns?\s+of\s+(?:my\s+)?spending\b"
    r"|\b(?:compare|comparison|compared|trend)\b.*\b(?:last|past)\s+\w+\s+weeks\b"
)
_MOM_RE = re.compile(
    r"\bmonth[\s-]*(?:over|on|to)[\s-]*month\b|\bmom\b"
    r"|\bmonthly\s+(?:change|growth|variation)\b"
    r"|\b(?:percentage|percent)\s+(?:increase|decrease|change)\b.*\bmonthly\s+spending\b"
    r"|\bmonthly\s+spending\b.*\bpercentage\s+(?:increase|decrease|change)\b"
)
_WEEKDAY_RE = re.compile(
    r"\bday[\s-]*of[\s-]*(?:the[\s-]*)?week\b"
    r"|\bweekdays?\s*(?:vs\.?|versus|and|or|compared\s+(?:to|with))\s*weekends?\b"
    r"|\bweekends?\s*(?:vs\.?|versus|and|or|compared\s+(?:to|with))\s*weekdays?\b"
    r"|\b(?:which|what)\s+days?\b.*\b(?:spend|spent|spending|expenses?)\b"
    r"|\bbusiest(?:\s+spending)?\s+day\b"
    r"|\b(?:most\s+expensive|highest[\s-]spending|biggest[\s-]spending)\s+day\b"
    r"|\b(?:spending|expenses?|spend)\s+(?:by|on)\s+(?:weekday|day)s?\b"
    r"|\bdo\s+i\s+spend\s+more\s+on\s+(?:weekends?|weekdays?)\b"
    r"|\bweekend\s+(?:spending|expenses?)\b"
)
_INSIGHTS_RE = re.compile(
    r"\binsights?\b|\bobservations?\b|\bhighlights?\b"
    r"|\bhow\s+am\s+i\s+doing\b"
    r"|\bhow(?:'s|\s+is|\s+are)\s+my\s+(?:spending|expenses|finances|money)\b"
    r"|\b(?:analy[sz]e|review|assess)\s+my\s+(?:spending|expenses|finances|expenditure)\b"
    r"|\bspending\s+(?:overview|report|snapshot|habits|patterns?|behaviou?r)\b"
    r"|\b(?:any|what)\s+(?:interesting\s+)?(?:trends?|patterns?|changes?)\s+"
    r"(?:in|about)\s+my\s+(?:spending|expenses)\b"
    r"|\bwhat\s+stands?\s+out\b"
    r"|\bsummari[sz]e\s+my\s+(?:finances|financial\s+(?:situation|health))\b"
)
_BUDGET_ANALYSIS_RE = re.compile(
    r"\bbudget\s+(?:analysis|analytics|report|performance|review|overview|"
    r"health|breakdown|insights?)\b"
    r"|\b(?:analy[sz]e|review)\s+my\s+budgets?\b"
    r"|\bbudgets?\s*(?:vs\.?|versus)\s*(?:actual|spending|spend)\b"
    r"|\b(?:actual|spending)\s*(?:vs\.?|versus)\s*budgets?\b"
    r"|\bhow\s+am\s+i\s+(?:doing|tracking)\s+(?:against|with|on)\s+(?:my\s+)?budgets?\b"
    r"|\bam\s+i\s+on\s+track\s+(?:with|for|against)\s+(?:my\s+)?budgets?\b"
    r"|\bbudget\s+tracking\b"
)


def _year_tokens(low, today):
    """Years mentioned, in order, resolved against today."""
    tokens = []
    pattern = (
        r"\b(this|current)\s+year\b|\b(last|previous|prior)\s+year\b"
        r"|\b(?:the\s+)?year\s+before(?:\s+(?:that|last))?\b"
        r"|(?<![-/\d])(20\d{2})(?![-/\d])"
    )
    for match in re.finditer(pattern, low):
        if match.group(1):
            year = today.year
        elif match.group(2):
            year = today.year - 1
            if year in tokens:
                year = min(tokens) - 1
        elif match.group(3):
            year = int(match.group(3))
        else:
            year = (min(tokens) if tokens else today.year - 1) - 1
        tokens.append(year)
    return tokens


def _has_month_word(low):
    return bool(re.search(rf"\b(?:{_MONTH_RE})\b", low))


def _detect_year_comparison(low, text, today, resolve_period):
    if _has_month_word(low):
        return None  # "Nov 2025 vs Nov 2026" is a month comparison
    tokens = _year_tokens(low, today)
    distinct = sorted(set(tokens))
    phrase = _YOY_PHRASE_RE.search(low)
    if phrase:
        if len(distinct) >= 2:
            current, previous = distinct[-1], distinct[-2]
        elif len(distinct) == 1:
            current, previous = distinct[0], distinct[0] - 1
        else:
            current, previous = today.year, today.year - 1
    elif len(distinct) >= 2 and _COMPARE_WORD_RE.search(low):
        current, previous = distinct[-1], distinct[-2]
    else:
        return None
    return {
        "analytics_type": "year_comparison",
        "current_year": current,
        "previous_year": previous,
        "start_date": _fmt(date(current, 1, 1)),
        "end_date": _fmt(_year_range(current, today)[1]),
        "period_label": f"{current} vs {previous}",
    }


def _detect_week_over_week(low, text, today, resolve_period):
    if not _WOW_RE.search(low):
        return None
    if re.search(
        r"\b(?:this year|current year|last year|previous year|"
        r"this quarter|last quarter|financial year|fiscal year|fy)\b",
        low,
    ):
        return None

    # Weekly spending patterns are calendar-period reports, not rolling
    # last-four-weeks comparisons. Omitted periods default to this month.
    if re.search(
        r"\bweekly\s+spending(?:\s+patterns?)?\b"
        r"|\bweekly\s+patterns?\s+of\s+(?:my\s+)?spending\b"
        r"|\bweek[- ]by[- ]week\s+(?:spending|expenses?)\b",
        low,
    ):
        start, end, label = _single_period(text, today, resolve_period)
        return {
            "analytics_type": "week_over_week",
            "weeks": 4,
            "period_mode": True,
            "start_date": _fmt(start),
            "end_date": _fmt(end),
            "period_label": label,
        }

    match = re.search(rf"\b(?:last|past)\s+({_NUMBER_TOKEN})\s+weeks\b", low)
    if match:
        count = max(2, min(_to_int(match.group(1), 4), 26))
        week_start = today - timedelta(days=today.weekday())
        first = week_start - timedelta(days=7 * (count - 1))
        return {
            "analytics_type": "week_over_week",
            "weeks": count,
            "start_date": _fmt(first),
            "end_date": _fmt(today),
            "period_label": f"Last {count} weeks",
            "period_mode": "rolling_weeks",
        }

    # Otherwise resolve the requested month, relative period or exact date range.
    # An omitted period defaults to the current calendar month.
    start, end, label = _single_period(text, today, resolve_period)
    return {
        "analytics_type": "week_over_week",
        "weeks": max(1, ((end - start).days // 7) + 1),
        "start_date": _fmt(start),
        "end_date": _fmt(end),
        "period_label": label,
        "period_mode": "calendar_period",
    }


def _detect_month_over_month(low, text, today, resolve_period):
    if not _MOM_RE.search(low):
        return None
    if re.search(
        r"\b(?:20\d{2}|this year|current year|last year|previous year|"
        r"this quarter|last quarter|financial year|fiscal year|fy)\b",
        low,
    ):
        return None
    count = 6
    match = re.search(rf"\b(?:last|past)\s+({_NUMBER_TOKEN})\s+months\b", low)
    if match:
        count = _to_int(match.group(1), 6)
    count = max(2, min(count, 24))
    year, month = _shift_month(today.year, today.month, -(count - 1))
    return {
        "analytics_type": "month_over_month",
        "months": count,
        "start_date": _fmt(date(year, month, 1)),
        "end_date": _fmt(today),
        "period_label": f"Last {count} months",
    }


def _detect_weekday_analysis(low, text, today, resolve_period):
    if not _WEEKDAY_RE.search(low):
        return None
    start, end, label = _single_period(text, today, resolve_period)
    explicit = re.search(
        rf"\b(?:this|last|past|previous|current)\b|\btoday\b|\byesterday\b|\d|\b(?:{_MONTH_RE})\b",
        low,
    )
    if not explicit and (end - start).days + 1 < 14:
        # Day-of-week patterns need more than a few days of data.
        start = today - timedelta(days=89)
        end = today
        label = f"Last 90 days ({start.strftime('%d %b')} – {end.strftime('%d %b %Y')})"
    return {
        "analytics_type": "weekday_analysis",
        "start_date": _fmt(start),
        "end_date": _fmt(end),
        "period_label": label,
    }


def _detect_spending_insights(low, text, today, resolve_period):
    if (
        not _INSIGHTS_RE.search(low)
        or _WEEKDAY_RE.search(low)
        or _WOW_RE.search(low)
        or _MOM_RE.search(low)
    ):
        return None
    if re.search(r"\bbudgets?\b", low):
        return None  # budget_analysis owns "budget insights"
    start, end, label = _single_period(text, today, resolve_period)
    return {
        "analytics_type": "spending_insights",
        "start_date": _fmt(start),
        "end_date": _fmt(end),
        "period_label": label,
    }


def _detect_budget_analysis(low, text, today, resolve_period):
    if not _BUDGET_ANALYSIS_RE.search(low):
        return None
    start, end, label = _single_period(text, today, resolve_period)
    return {
        "analytics_type": "budget_analysis",
        "budget_month": start.strftime("%m-%Y"),
        "start_date": _fmt(start),
        "end_date": _fmt(end),
        "period_label": start.strftime("%B %Y"),
    }


_LIST_STYLE_RE = re.compile(
    r"\b(?:show|list|find|search|display|get)\b.*"
    r"\b(?:transactions?|purchases?|expenses?)\b"
)
_SUMMARY_WORD_RE = re.compile(
    r"\b(?:summary|summari[sz]e|analysis|analy[sz]e|breakdown|overview|report)\b"
)
_SPEND_WORD_RE = re.compile(
    r"\b(?:spend\w*|spent|expens\w*|outgoings?|costs?|total|how\s+much)\b"
)


def _detect_yearly_summary(low, text, today, resolve_period):
    if re.search(r"\b(?:yearly|annual|annually)\s+budgets?\b", low):
        return None

    keyword = re.search(
        r"\b(?:yearly|annual|annually|year[\s-]?wise|per\s+year|each\s+year)\b", low
    )
    year_reference = re.search(
        r"\b(?:this|current|last|previous)\s+year\b|(?<![-/\d])20\d{2}(?![-/\d])"
        r"|\bytd\b|\byear\s+to\s+date\b",
        low,
    )
    month_by_month = re.search(
        r"\b(?:month[\s-]*by[\s-]*month|each\s+month|monthly\s+breakdown|per\s+month)\b",
        low,
    )

    # "Which month had the highest spending?" needs the specific month and its
    # figures; the dedicated highest-spending-month answer in graph.py gives
    # that, so this broad yearly report must not claim the question.
    if re.search(
        r"\bwhich\s+month\b.*\b(?:highest|most)\b.*\b(?:expenses?|spending)\b"
        r"|\bmonth\b.*\b(?:highest|most)\s+(?:expenses?|spending)\b",
        low,
    ) and not _detect_category(text):
        return None

    triggered = False
    if keyword and (_SPEND_WORD_RE.search(low) or _SUMMARY_WORD_RE.search(low)):
        triggered = True
    elif month_by_month and year_reference:
        triggered = True
    elif (
        year_reference
        and _SUMMARY_WORD_RE.search(low)
        # "spending summary for November 2026" / "budget performance for
        # Oct 2026" name one month: the year is part of that month, not a
        # request for a yearly report.
        and not (_has_month_word(low) and not re.search(r"\byear\b|\bytd\b", low))
    ):
        triggered = True
    elif (
        year_reference
        and _SPEND_WORD_RE.search(low)
        and not _has_month_word(low)
        and not _LIST_STYLE_RE.search(low)
        and re.search(r"(?<![-/\d])20\d{2}(?![-/\d])", low)
    ):
        triggered = True
    if not triggered:
        return None

    tokens = _year_tokens(low, today)
    year = tokens[0] if tokens else today.year
    if re.search(r"\bytd\b|\byear\s+to\s+date\b", low):
        year = today.year
    start, end = _year_range(year, today)
    label = f"{year} (year to date)" if year == today.year else str(year)
    return {
        "analytics_type": "yearly_summary",
        "start_date": _fmt(start),
        "end_date": _fmt(end),
        "period_label": label,
    }


_ORDER_PATTERNS = {
    "yearly_summary": re.compile(r"\b(?:yearly|annual|annually|year[\s-]?wise|ytd|year)\b|(?<![-/\d])20\d{2}(?![-/\d])"),
    "year_comparison": re.compile(r"\byear[\s-]*(?:over|on|to)[\s-]*year\b|\byoy\b|\bcompare\b"),
    "week_over_week": _WOW_RE,
    "month_over_month": _MOM_RE,
    "weekday_analysis": _WEEKDAY_RE,
    "spending_insights": _INSIGHTS_RE,
    "budget_analysis": _BUDGET_ANALYSIS_RE,
    "weekly_summary": re.compile(r"\bweekly\b"),
    "spending_summary": re.compile(r"\bmonthly\b"),
}


def detect_advanced_analytics_requests(message, resolve_period=None, today=None):
    """
    Return a list of entity dicts, one per advanced analytics request found.

    An empty list means the message is not an advanced analytics request.
    More than one entry means the user asked several things at once.
    """
    text = " ".join(str(message or "").split())
    if len(text) < 3 or _MUTATION_RE.match(text):
        return []
    low = text.casefold()
    today = today or _today()

    found = []
    year_comparison = _detect_year_comparison(low, text, today, resolve_period)
    if year_comparison:
        found.append(year_comparison)

    builders = [
        _detect_week_over_week,
        _detect_month_over_month,
        _detect_budget_analysis,
        _detect_weekday_analysis,
        _detect_spending_insights,
    ]
    # A year-over-year "spending insights" request is one comparison request.
    # The comparison handler already supplies factual category and monthly
    # changes; do not append a second, unrelated current-month insights report.
    if year_comparison:
        builders.remove(_detect_spending_insights)
    if not year_comparison and not (
        _WOW_RE.search(low) or _MOM_RE.search(low)
    ):
        builders.append(_detect_yearly_summary)

    for builder in builders:
        item = builder(low, text, today, resolve_period)
        if item:
            found.append(item)

    # "weekly, monthly and yearly spending": answer all three. Weekly and
    # monthly use the existing handlers for the current month.
    if any(item["analytics_type"] == "yearly_summary" for item in found):
        month_start, month_end = date(today.year, today.month, 1), today
        companion = {
            "start_date": _fmt(month_start),
            "end_date": _fmt(month_end),
            "period_label": month_start.strftime("%B %Y"),
        }
        if re.search(r"\bweekly\b", low):
            found.append({"analytics_type": "weekly_summary", **companion})
        if re.search(r"\bmonthly\b", low):
            found.append({"analytics_type": "spending_summary", **companion})

    if found:
        category = _detect_category(text)
        if category:
            for item in found:
                if item["analytics_type"] in ADVANCED_ANALYTICS_TYPES and item["analytics_type"] != "budget_analysis":
                    item["category_name"] = category

        # Answer in the order the user asked.
        def position(item):
            pattern = _ORDER_PATTERNS.get(item["analytics_type"])
            match = pattern.search(low) if pattern else None
            return match.start() if match else len(low)

        found.sort(key=position)
    return found


def detect_advanced_analytics_request(message, resolve_period=None, today=None):
    """Return the first advanced analytics request, or None."""
    found = detect_advanced_analytics_requests(message, resolve_period, today)
    return found[0] if found else None


# --------------------------------------------------
# Follow-ups ("what about last year?", "and Food?", "last 8 weeks")
# --------------------------------------------------

_CATEGORY_CAPABLE = {
    "yearly_summary", "year_comparison", "week_over_week",
    "month_over_month", "weekday_analysis", "spending_insights",
}
_SINGLE_PERIOD_TYPES = {"weekday_analysis", "spending_insights", "budget_analysis"}
_FOLLOWUP_PREFIX = r"(?:(?:and|what about|how about|then|for|in|now)\s+)*(?:the\s+)?"


def resolve_advanced_followup(message, previous_entities, resolve_period=None, today=None):
    """
    Re-run the previous advanced analytics request with one thing changed.

    Returns updated entities, or None when the message is not a follow-up
    for an advanced analytics type.
    """
    previous = dict(previous_entities or {})
    atype = previous.get("analytics_type")
    if atype not in ADVANCED_ANALYTICS_TYPES:
        return None

    text = " ".join(str(message or "").split()).strip()
    low = text.casefold().strip(" ?.!")
    if not low or len(low.split()) > 8 or _MUTATION_RE.match(text):
        return None
    today = today or _today()
    result = dict(previous)

    # Clear the category filter.
    if re.fullmatch(_FOLLOWUP_PREFIX + r"(?:all\s+categories|overall|everything)", low):
        if atype not in _CATEGORY_CAPABLE:
            return None
        result.pop("category_name", None)
        return result

    # Change the number of weeks or months.
    count_match = re.fullmatch(
        _FOLLOWUP_PREFIX + rf"(?:last|past)\s+({_NUMBER_TOKEN})\s+(weeks|months)", low
    )
    if count_match:
        count = _to_int(count_match.group(1))
        if count_match.group(2) == "weeks" and atype == "week_over_week":
            result["weeks"] = max(2, min(count, 26))
            result["period_label"] = f"Last {result['weeks']} weeks"
            return result
        if count_match.group(2) == "months" and atype == "month_over_month":
            result["months"] = max(2, min(count, 24))
            result["period_label"] = f"Last {result['months']} months"
            return result
        return None

    # Change the period.
    period_match = re.fullmatch(
        _FOLLOWUP_PREFIX
        + r"(month before that|month before|two months ago|last month|previous month|"
          r"this month|current month|this week|last week|yesterday|today|"
          r"this year|last year|previous year|"
          rf"(?:{_MONTH_RE})(?:\s+20\d{{2}})?|20\d{{2}})",
        low,
    )
    if period_match:
        phrase = period_match.group(1)
        is_year_phrase = bool(re.fullmatch(r"(?:this|last|previous) year|20\d{2}", phrase))

        if atype in ("yearly_summary", "year_comparison"):
            if not is_year_phrase:
                return None
            if phrase.startswith("this"):
                year = today.year
            elif phrase.startswith(("last", "previous")):
                year = today.year - 1
            else:
                year = int(phrase)
            if atype == "yearly_summary":
                start, end = _year_range(year, today)
                result.update({
                    "start_date": _fmt(start),
                    "end_date": _fmt(end),
                    "period_label": f"{year} (year to date)" if year == today.year else str(year),
                })
            else:
                result.update({
                    "current_year": year,
                    "previous_year": year - 1,
                    "period_label": f"{year} vs {year - 1}",
                })
            return result

        if atype in _SINGLE_PERIOD_TYPES:
            if atype == "budget_analysis" and (is_year_phrase or phrase in ("this week", "last week", "yesterday", "today")):
                return None
            if phrase in ("month before that", "month before"):
                try:
                    reference = _dmy(previous["start_date"])
                except (KeyError, ValueError):
                    return None
                year, month = _shift_month(reference.year, reference.month, -1)
                start, end = date(year, month, 1), _month_end(year, month)
                label = start.strftime("%B %Y")
            elif phrase in ("two months ago",):
                year, month = _shift_month(today.year, today.month, -2)
                start, end = date(year, month, 1), _month_end(year, month)
                label = start.strftime("%B %Y")
            elif re.fullmatch(r"20\d{2}", phrase):
                start, end = _year_range(int(phrase), today)
                label = phrase
            else:
                start, end, label = _single_period(phrase, today, resolve_period)
            result.update({
                "start_date": _fmt(start),
                "end_date": _fmt(end),
                "period_label": label,
            })
            if atype == "budget_analysis":
                result["budget_month"] = start.strftime("%m-%Y")
                result["period_label"] = start.strftime("%B %Y")
            return result
        return None

    # Change the category: "and Food?", "what about Transport", "only Shopping".
    if atype in _CATEGORY_CAPABLE and re.match(
        r"(?:and|what about|how about|for|only|just)\b", low
    ):
        category = _detect_category(text)
        if category:
            result["category_name"] = category
            return result
    return None


# --------------------------------------------------
# Handlers
# --------------------------------------------------

def _title(base, category, label):
    scope = f" — {category}" if category else ""
    return f"**{base}{scope} — {label}**"


def _category_lines(by_category, total, limit=8):
    ranked = sorted(by_category.items(), key=lambda item: item[1], reverse=True)
    lines = []
    for name, amount in ranked[:limit]:
        share = amount / total * 100 if total else 0
        lines.append(f"- **{name}**: {_money(amount)} ({share:.1f}%)")
    rest = sum(amount for _, amount in ranked[limit:])
    if rest > 0.005:
        lines.append(f"- **Other categories**: {_money(rest)} ({rest / total * 100:.1f}%)")
    return lines


def _yearly_summary(entities, today, rows):
    start, end = _dmy(entities["start_date"]), _dmy(entities["end_date"])
    category = entities.get("category_name")
    label = entities.get("period_label") or _label_range(start, end)
    title = _title("Yearly Spending", category, label)

    scoped = _slice(rows, start, end, category)
    if not scoped:
        return f"{title}\n\nNo expenses were recorded during this period."

    total = _total(scoped)
    months = _iter_months(start, end)
    month_totals = _by_month(scoped)
    days = (end - start).days + 1
    completed = [key for key in months if not _is_partial_month(key[0], key[1], today)]
    if completed:
        completed_total = sum(month_totals.get(key, 0.0) for key in completed)
        average_line = (
            f"- **Average per completed month:** {_money(completed_total / len(completed))}"
        )
    else:
        average_line = f"- **Average per month:** {_money(total / len(months))}"

    lines = [
        title, "",
        f"- **Total spending:** {_money(total)}",
        f"- **Transactions:** {len(scoped)}",
        average_line,
        f"- **Average per day:** {_money(total / days)}",
        "", "**Month by month**",
    ]
    previous = None
    for year, month in months:
        amount = month_totals.get((year, month), 0.0)
        partial = _is_partial_month(year, month, today)
        line = (
            f"- **{calendar.month_name[month]} {year}**"
            f"{' (month to date)' if partial else ''}: {_money(amount)}"
        )
        if previous is not None and not partial:
            pct = _pct_text(amount, previous)
            if pct:
                line += f" ({pct} vs previous month)"
        lines.append(line)
        previous = amount

    active = {
        key: month_totals[key] for key in completed
        if month_totals.get(key, 0.0) > 0.005
    }
    if len(active) > 1:
        high = max(active, key=active.get)
        low = min(active, key=active.get)
        lines += [
            "",
            f"- **Highest month:** {calendar.month_name[high[1]]} {high[0]} ({_money(active[high])})",
            f"- **Lowest month with spending:** {calendar.month_name[low[1]]} {low[0]} ({_money(active[low])})",
        ]

    if not category:
        lines += ["", "**Category breakdown**"] + _category_lines(_by_category(scoped), total)
    return "\n".join(lines)


def _year_comparison(entities, today, rows):
    current, previous = int(entities["current_year"]), int(entities["previous_year"])
    category = entities.get("category_name")

    cur_start, cur_full_end = date(current, 1, 1), date(current, 12, 31)
    cur_end = min(cur_full_end, today)
    partial = cur_end < cur_full_end
    prev_start = date(previous, 1, 1)
    prev_end = _same_day_in_year(cur_end, previous) if partial else date(previous, 12, 31)

    label = f"{current} vs {previous}"
    title = _title("Year over Year", category, label)

    cur_rows = _slice(rows, cur_start, cur_end, category)
    prev_rows = _slice(rows, prev_start, prev_end, category)
    if not cur_rows and not prev_rows:
        return f"{title}\n\nNo expenses were recorded in either year."

    cur_total, prev_total = _total(cur_rows), _total(prev_rows)
    cur_name = (
        f"{current} ({cur_start.strftime('%d %b')} – {cur_end.strftime('%d %b')})"
        if partial else str(current)
    )
    prev_name = f"{previous} (same period)" if partial else str(previous)

    lines = [
        title, "",
        f"- **{cur_name}:** {_money(cur_total)} ({_plural(len(cur_rows), 'transaction')})",
        f"- **{prev_name}:** {_money(prev_total)} ({_plural(len(prev_rows), 'transaction')})",
        f"- **Change:** {current} is {_change_phrase(cur_total, prev_total)} than {previous}",
    ]
    if partial:
        full_prev = _total(_slice(rows, prev_start, date(previous, 12, 31), category))
        lines.append(f"- **{previous} full year:** {_money(full_prev)}")

    cur_months, prev_months = _by_month(cur_rows), _by_month(prev_rows)
    month_lines = []
    for _, month in _iter_months(cur_start, cur_end):
        now = cur_months.get((current, month), 0.0)
        before = prev_months.get((previous, month), 0.0)
        if now < 0.005 and before < 0.005:
            continue
        line = f"- **{calendar.month_abbr[month]}**: {_money(now)} vs {_money(before)}"
        pct = _pct_text(now, before)
        if pct:
            line += f" ({pct})"
        month_lines.append(line)
    if month_lines:
        lines += ["", f"**Month by month ({current} vs {previous})**"] + month_lines

    if not category:
        cur_cat, prev_cat = _by_category(cur_rows), _by_category(prev_rows)
        movers = sorted(
            set(cur_cat) | set(prev_cat),
            key=lambda name: abs(cur_cat.get(name, 0) - prev_cat.get(name, 0)),
            reverse=True,
        )[:6]
        if movers:
            lines += ["", "**Biggest category changes**"]
            for name in movers:
                now, before = cur_cat.get(name, 0.0), prev_cat.get(name, 0.0)
                line = f"- **{name}**: {_money(now)} vs {_money(before)}"
                pct = _pct_text(now, before)
                if pct:
                    line += f" ({pct})"
                elif now > 0:
                    line += " (no spending in the earlier year)"
                lines.append(line)
    return "\n".join(lines)


def _week_over_week(entities, today, rows):
    category = entities.get("category_name")

    if entities.get("period_mode") is True or entities.get("period_mode") == "calendar_period":
        start = _dmy(entities["start_date"])
        end = min(_dmy(entities["end_date"]), today)
        label = entities.get("period_label") or _label_range(start, end)
        title = _title("Weekly Spending Pattern", category, label)
        if start > end:
            return f"{title}\n\nNo expenses were recorded in this period."

        weeks = []
        week_start = start - timedelta(days=start.weekday())
        while week_start <= end:
            week_end = week_start + timedelta(days=6)
            bucket_start = max(start, week_start)
            bucket_end = min(end, week_end)
            scoped = _slice(rows, bucket_start, bucket_end, category)
            weeks.append({
                "start": bucket_start,
                "end": bucket_end,
                "total": _total(scoped),
                "count": len(scoped),
            })
            week_start += timedelta(days=7)

        if all(week["count"] == 0 for week in weeks):
            return f"{title}\n\nNo expenses were recorded in this period."

        lines = [title, ""]
        for week in weeks:
            lines.append(
                f"- **{week['start'].strftime('%d %b')} – {week['end'].strftime('%d %b')}**: "
                f"{_money(week['total'])} ({_plural(week['count'], 'transaction')})"
            )
        total = sum(week["total"] for week in weeks)
        transaction_count = sum(week["count"] for week in weeks)
        highest = max(weeks, key=lambda week: week["total"])
        lines += [
            "",
            f"- **Total spending:** {_money(total)}",
            f"- **Transactions:** {transaction_count}",
            f"- **Average per week:** {_money(total / len(weeks))}",
            f"- **Highest-spending week:** {highest['start'].strftime('%d %b')} – "
            f"{highest['end'].strftime('%d %b')} ({_money(highest['total'])})",
        ]
        return "\n".join(lines)

    count = max(2, min(int(entities.get("weeks") or 4), 26))
    title = _title("Week over Week", category, f"Last {count} weeks")

    current_start = today - timedelta(days=today.weekday())
    weeks = []
    for offset in range(count - 1, -1, -1):
        week_start = current_start - timedelta(days=7 * offset)
        week_end = week_start + timedelta(days=6)
        scoped = _slice(rows, week_start, min(week_end, today), category)
        weeks.append({
            "start": week_start, "end": week_end,
            "partial": week_end > today,
            "total": _total(scoped), "count": len(scoped),
        })

    if all(week["count"] == 0 for week in weeks):
        return f"{title}\n\nNo expenses were recorded in this period."

    lines = [title, ""]
    previous_total = None
    for week in weeks:
        line = (
            f"- **{week['start'].strftime('%d %b')} – {week['end'].strftime('%d %b')}**"
            f"{' (week to date)' if week['partial'] else ''}: "
            f"{_money(week['total'])} ({_plural(week['count'], 'transaction')})"
        )
        if previous_total is not None and not week["partial"]:
            pct = _pct_text(week["total"], previous_total)
            if pct:
                line += f" ({pct} vs previous week)"
        lines.append(line)
        previous_total = week["total"]

    # Week to date against the same weekdays of the previous week.
    elapsed = (today - current_start).days
    previous_start = current_start - timedelta(days=7)
    same_days = _total(_slice(rows, previous_start, previous_start + timedelta(days=elapsed), category))
    this_week = weeks[-1]["total"]
    if weeks[-1]["partial"] and len(weeks) >= 2 and (this_week > 0.005 or same_days > 0.005):
        span = f"{calendar.day_abbr[0]}–{calendar.day_abbr[today.weekday()]}" if elapsed else calendar.day_abbr[0]
        lines += [
            "",
            f"- **Like-for-like ({span}):** this week {_money(this_week)} vs "
            f"last week {_money(same_days)}"
            + (f" ({_pct_text(this_week, same_days)})" if _pct_text(this_week, same_days) else ""),
        ]

    completed = [week for week in weeks if not week["partial"]]
    if len(completed) >= 2:
        high = max(completed, key=lambda week: week["total"])
        low = min(completed, key=lambda week: week["total"])
        average = sum(week["total"] for week in completed) / len(completed)
        lines += [
            "",
            f"- **Average per completed week:** {_money(average)}",
            f"- **Highest week:** {high['start'].strftime('%d %b')} – {high['end'].strftime('%d %b')} ({_money(high['total'])})",
            f"- **Lowest week:** {low['start'].strftime('%d %b')} – {low['end'].strftime('%d %b')} ({_money(low['total'])})",
        ]
    return "\n".join(lines)


def _month_over_month(entities, today, rows):
    count = max(2, min(int(entities.get("months") or 6), 24))
    category = entities.get("category_name")
    title = _title("Month over Month", category, f"Last {count} months")

    first_year, first_month = _shift_month(today.year, today.month, -(count - 1))
    start = date(first_year, first_month, 1)
    scoped = _slice(rows, start, today, category)
    if not scoped:
        return f"{title}\n\nNo expenses were recorded in this period."

    totals = _by_month(scoped)
    counts = {}
    for row in scoped:
        key = (row["date"].year, row["date"].month)
        counts[key] = counts.get(key, 0) + 1

    lines = [title, ""]
    previous = None
    for year, month in _iter_months(start, today):
        amount = totals.get((year, month), 0.0)
        is_current = (year, month) == (today.year, today.month)
        line = (
            f"- **{calendar.month_name[month]} {year}**"
            f"{' (month to date)' if is_current and today != _month_end(year, month) else ''}: "
            f"{_money(amount)} ({_plural(counts.get((year, month), 0), 'transaction')})"
        )
        if previous is not None and not (is_current and today != _month_end(year, month)):
            pct = _pct_text(amount, previous)
            if pct:
                line += f" ({pct} vs previous month)"
        lines.append(line)
        previous = amount

    # Month to date against the same number of days last month.
    prev_year, prev_month = _shift_month(today.year, today.month, -1)
    prev_end = date(prev_year, prev_month, min(today.day, calendar.monthrange(prev_year, prev_month)[1]))
    same_days = _total(_slice(rows, date(prev_year, prev_month, 1), prev_end, category))
    this_month = totals.get((today.year, today.month), 0.0)
    if today != _month_end(today.year, today.month) and (this_month > 0.005 or same_days > 0.005):
        pct = _pct_text(this_month, same_days)
        lines += [
            "",
            f"- **Like-for-like (days 1–{today.day}):** {_money(this_month)} vs "
            f"{_money(same_days)} last month" + (f" ({pct})" if pct else ""),
        ]

    completed = {
        key: value for key, value in totals.items()
        if key != (today.year, today.month) or today == _month_end(today.year, today.month)
    }
    if len(completed) >= 2:
        high = max(completed, key=completed.get)
        low = min(completed, key=completed.get)
        lines += [
            "",
            f"- **Average per completed month:** {_money(sum(completed.values()) / len(completed))}",
            f"- **Highest month:** {calendar.month_name[high[1]]} {high[0]} ({_money(completed[high])})",
            f"- **Lowest month:** {calendar.month_name[low[1]]} {low[0]} ({_money(completed[low])})",
        ]
    return "\n".join(lines)


def _weekday_analysis(entities, today, rows):
    start, end = _dmy(entities["start_date"]), _dmy(entities["end_date"])
    category = entities.get("category_name")
    label = entities.get("period_label") or _label_range(start, end)
    title = _title("Spending by Day of Week", category, label)

    effective_end = min(end, today)
    scoped = _slice(rows, start, effective_end, category)
    if not scoped:
        return f"{title}\n\nNo expenses were recorded during this period."

    totals, counts, occurrences = [0.0] * 7, [0] * 7, [0] * 7
    day = start
    while day <= effective_end:
        occurrences[day.weekday()] += 1
        day += timedelta(days=1)
    for row in scoped:
        totals[row["date"].weekday()] += row["amount"]
        counts[row["date"].weekday()] += 1

    grand_total = sum(totals)
    top_total = max(range(7), key=lambda index: totals[index])
    averages = [totals[i] / occurrences[i] if occurrences[i] else 0.0 for i in range(7)]
    top_average = max(range(7), key=lambda index: averages[index])

    lines = [title, ""]
    for index in range(7):
        share = totals[index] / grand_total * 100 if grand_total else 0
        lines.append(
            f"- **{calendar.day_name[index]}**: {_money(totals[index])} "
            f"({share:.1f}%, {_plural(counts[index], 'transaction')}, "
            f"{_money(averages[index])} per {calendar.day_name[index]})"
        )

    weekend_days = occurrences[5] + occurrences[6]
    weekday_days = sum(occurrences[:5])
    weekend_total, weekday_total = totals[5] + totals[6], sum(totals[:5])
    lines += [
        "",
        f"- **Highest total:** {calendar.day_name[top_total]} ({_money(totals[top_total])})",
        f"- **Highest average per day:** {calendar.day_name[top_average]} ({_money(averages[top_average])})",
        "",
        "**Weekdays vs weekends**",
        f"- **Weekdays (Mon–Fri):** {_money(weekday_total)}"
        + (f", {_money(weekday_total / weekday_days)} per day" if weekday_days else ""),
        f"- **Weekends (Sat–Sun):** {_money(weekend_total)}"
        + (f", {_money(weekend_total / weekend_days)} per day" if weekend_days else ""),
    ]

    daily = _by_day(scoped)
    peak = max(daily, key=daily.get)
    lines += ["", f"- **Highest-spending date:** {peak.strftime('%d %b %Y')} ({calendar.day_name[peak.weekday()]}) — {_money(daily[peak])}"]
    if (effective_end - start).days + 1 < 14:
        lines.append("\nThis period is short, so day-of-week patterns may not be representative.")
    return "\n".join(lines)


def _previous_period(start, end):
    """The period immediately comparable to [start, end]."""
    same_month = (start.year, start.month) == (end.year, end.month)
    if start.day == 1 and same_month:
        year, month = _shift_month(start.year, start.month, -1)
        full_end = _month_end(start.year, start.month)
        last_day = calendar.monthrange(year, month)[1]
        prev_end = (
            date(year, month, last_day) if end >= full_end
            else date(year, month, min(end.day, last_day))
        )
        return date(year, month, 1), prev_end
    if start == date(start.year, 1, 1) and end.year == start.year:
        return date(start.year - 1, 1, 1), _same_day_in_year(end, start.year - 1)
    length = (end - start).days + 1
    return start - timedelta(days=length), start - timedelta(days=1)


def _budget_overview(month):
    try:
        overview = get_budget_overview_tool.invoke({"budget_month": month})
    except Exception:
        return None
    if not isinstance(overview, dict) or not overview.get("success"):
        return None
    return overview


def _spending_insights(entities, today, rows):
    start, end = _dmy(entities["start_date"]), _dmy(entities["end_date"])
    category = entities.get("category_name")
    label = entities.get("period_label") or _label_range(start, end)
    title = _title("Spending Insights", category, label)

    effective_end = min(end, today)
    scoped = _slice(rows, start, effective_end, category)
    if not scoped:
        return f"{title}\n\nNo expenses were recorded during this period."

    total = _total(scoped)
    days = (effective_end - start).days + 1
    daily = _by_day(scoped)
    insights = [
        f"You spent **{_money(total)}** across **{_plural(len(scoped), 'transaction')}** "
        f"on **{len(daily)}** of {_plural(days, 'day')} (average {_money(total / days)} per day)."
    ]

    # Comparison with the previous comparable period.
    prev_start, prev_end = _previous_period(start, effective_end)
    prev_rows = _slice(rows, prev_start, prev_end, category)
    prev_total = _total(prev_rows)
    if prev_total > 0.005:
        insights.append(
            f"Spending is **{_change_phrase(total, prev_total)}** than the previous "
            f"comparable period ({_range_text(prev_start, prev_end)}: {_money(prev_total)})."
        )
    else:
        prev_rows = []

    if not category:
        by_category = _by_category(scoped)
        top_name = max(by_category, key=by_category.get)
        insights.append(
            f"**{top_name}** was the largest category at {_money(by_category[top_name])} "
            f"({by_category[top_name] / total * 100:.1f}% of spending)."
        )
        if prev_rows:
            before = _by_category(prev_rows)
            deltas = {
                name: by_category.get(name, 0.0) - before.get(name, 0.0)
                for name in set(by_category) | set(before)
            }
            rise = max(deltas, key=deltas.get)
            fall = min(deltas, key=deltas.get)
            if deltas[rise] > 0.005:
                insights.append(
                    f"Largest increase: **{rise}** (+{_money(deltas[rise])} vs the previous period)."
                )
            if deltas[fall] < -0.005:
                insights.append(
                    f"Largest decrease: **{fall}** (−{_money(abs(deltas[fall]))} vs the previous period)."
                )

    biggest = max(scoped, key=lambda row: row["amount"])
    insights.append(
        f"Biggest single expense: **{biggest['name']}** — {_money(biggest['amount'])} "
        f"on {biggest['date'].strftime('%d %b %Y')} ({biggest['category']})."
    )
    peak_day = max(daily, key=daily.get)
    insights.append(
        f"Highest-spending day: **{peak_day.strftime('%d %b %Y')}** ({calendar.day_name[peak_day.weekday()]}) at {_money(daily[peak_day])}."
    )

    if days >= 14:
        weekday_totals = [0.0] * 7
        for row in scoped:
            weekday_totals[row["date"].weekday()] += row["amount"]
        busiest = max(range(7), key=lambda index: weekday_totals[index])
        insights.append(
            f"**{calendar.day_name[busiest]}** is your highest-spending day of the week "
            f"({_money(weekday_totals[busiest])} in this period)."
        )

    methods = {}
    for row in scoped:
        entry = methods.setdefault(row["payment_method"], [0, 0.0])
        entry[0] += 1
        entry[1] += row["amount"]
    most_used = max(methods, key=lambda name: methods[name][0])
    top_value = max(methods, key=lambda name: methods[name][1])
    method_text = (
        f"**{most_used}** is the most-used payment method ({_plural(methods[most_used][0], 'transaction')}, {_money(methods[most_used][1])})"
    )
    if top_value != most_used:
        method_text += f"; **{top_value}** carries the most value ({_money(methods[top_value][1])})"
    insights.append(method_text + ".")

    names = {}
    for row in scoped:
        names[row["name"].casefold()] = names.get(row["name"].casefold(), [row["name"], 0, 0.0])
        names[row["name"].casefold()][1] += 1
        names[row["name"].casefold()][2] += row["amount"]
    frequent = max(names.values(), key=lambda item: item[1])
    if frequent[1] >= 3:
        insights.append(
            f"Most frequent expense: **{frequent[0]}** ({frequent[1]} times, {_money(frequent[2])} in total)."
        )

    # Budget position for a single calendar month.
    if start.day == 1 and (start.year, start.month) == (effective_end.year, effective_end.month) and not category:
        overview = _budget_overview(start.strftime("%m-%Y"))
        if overview and _to_float(overview.get("total_budget")) > 0:
            budget = _to_float(overview["total_budget"])
            spent = _to_float(overview.get("total_spending"))
            over = [
                item for item in overview.get("categories", [])
                if _to_float(item.get("budget_amount")) > 0
                and _to_float(item.get("total_spending")) > _to_float(item.get("budget_amount")) + 0.005
            ]
            text = f"Budget: **{spent / budget * 100:.1f}%** used ({_money(spent)} of {_money(budget)})"
            text += f"; {len(over)} categor{'y is' if len(over) == 1 else 'ies are'} over budget." if over else "; no category is over budget."
            insights.append(text)

    # Present the already-calculated facts in clear, separate sections.
    # Keep calculations and source data unchanged; this is formatting only.
    overview_lines = insights[:2]
    detail_lines = insights[2:]
    budget_lines = [item for item in detail_lines if item.startswith("Budget:")]
    pattern_lines = [
        item for item in detail_lines
        if item.startswith("Highest-spending day:")
        or "is the most-used payment method" in item
        or item.startswith("Most frequent expense:")
    ]
    highlight_lines = [
        item for item in detail_lines
        if item not in budget_lines and item not in pattern_lines
    ]

    lines = [title, "", "## At a glance"]
    lines.extend(f"• {item}" for item in overview_lines)
    if highlight_lines:
        lines.extend(["", "## Spending highlights"])
        lines.extend(f"• {item}" for item in highlight_lines)
    if pattern_lines:
        lines.extend(["", "## Spending patterns"])
        lines.extend(f"• {item}" for item in pattern_lines)
    if budget_lines:
        lines.extend(["", "## Budget status"])
        lines.extend(f"• {item}" for item in budget_lines)
    return "\n".join(lines)


def _budget_analysis(entities, today, rows):
    month = entities.get("budget_month") or today.strftime("%m-%Y")
    try:
        month_start = datetime.strptime(month, "%m-%Y").date()
    except ValueError:
        return "Please give the budget month in MM-YYYY format, for example 11-2026."
    label = month_start.strftime("%B %Y")
    title = f"**Budget Analysis — {label}**"

    overview = _budget_overview(month)
    if overview is None:
        return f"{title}\n\nI couldn't retrieve the budget details for {label}."

    categories = overview.get("categories", []) or []
    budgeted = [item for item in categories if _to_float(item.get("budget_amount")) > 0]
    if not budgeted:
        return (
            f"{title}\n\nNo category budgets have been set for {label}. "
            "You can create one, for example: \"Set Food budget to 5000\"."
        )

    total_budget = _to_float(overview.get("total_budget")) or sum(
        _to_float(item.get("budget_amount")) for item in budgeted
    )
    total_spent = _to_float(overview.get("total_spending"))
    unbudgeted = [
        item for item in categories
        if _to_float(item.get("budget_amount")) <= 0 and _to_float(item.get("total_spending")) > 0.005
    ]
    unbudgeted_spent = sum(_to_float(item.get("total_spending")) for item in unbudgeted)
    remaining = total_budget - total_spent

    utilisation_total = total_spent / total_budget * 100
    remaining_label = (
        f"**Remaining:** {_money(remaining)}" if remaining >= 0
        else f"**Over budget by:** {_money(abs(remaining))}"
    )
    lines = [
        title, "",
        "## Overall budget",
        f"**{utilisation_total:.1f}% used** — {_money(total_spent)} of {_money(total_budget)}",
        f"{remaining_label}",
        "",
        "## Spending pace",
    ]

    # Pace and projection apply only to the month in progress.
    if (month_start.year, month_start.month) == (today.year, today.month):
        days_in_month = calendar.monthrange(today.year, today.month)[1]
        elapsed = today.day
        projected = total_spent / elapsed * days_in_month
        gap = projected - total_budget
        lines.extend([
            f"- **Month progress:** day {elapsed} of {days_in_month} ({elapsed / days_in_month * 100:.1f}%)",
            f"- **Budget used:** {utilisation_total:.1f}%",
            f"- **Projected month-end spend:** {_money(projected)}",
            f"- **Projection:** {_money(gap)} above budget" if gap > 0.005
            else f"- **Projection:** {_money(abs(gap))} below budget",
        ])
        if remaining > 0 and days_in_month > elapsed:
            lines.append(
                f"- **Safe daily allowance for the remaining {days_in_month - elapsed} days:** "
                f"{_money(remaining / (days_in_month - elapsed))}"
            )
        if elapsed < 7:
            lines.append("_Projection is indicative; fewer than 7 days have elapsed._")
    else:
        lines.append("_Spending pace and month-end projection are shown only for the current month._")

    def over_by(item):
        return _to_float(item.get("total_spending")) - _to_float(item.get("budget_amount"))

    over = sorted([item for item in budgeted if over_by(item) > 0.005], key=over_by, reverse=True)
    within = sorted(
        [item for item in budgeted if over_by(item) <= 0.005],
        key=lambda item: _to_float(item.get("total_spending")) / _to_float(item.get("budget_amount")),
        reverse=True,
    )

    lines += [
        "",
        "## Category-wise performance",
        "| Category | Budget | Spent | Used | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for item in over + within:
        spent = _to_float(item.get("total_spending"))
        allocated = _to_float(item.get("budget_amount"))
        utilisation = spent / allocated * 100
        status = (
            f"Over by {_money(spent - allocated)}"
            if over_by(item) > 0.005
            else f"{_money(allocated - spent)} left"
        )
        lines.append(
            f"| **{item['category_name']}** | {_money(allocated)} | {_money(spent)} "
            f"| **{utilisation:.1f}%** | {status} |"
        )
    for item in sorted(unbudgeted, key=lambda entry: _to_float(entry.get("total_spending")), reverse=True):
        spent = _to_float(item.get("total_spending"))
        lines.append(
            f"| **{item['category_name']}** | — | {_money(spent)} | — | No budget set |"
        )

    if unbudgeted_spent > 0.005:
        lines.extend(["", f"**Spending without a category budget:** {_money(unbudgeted_spent)}"])

    lines.extend([
        "",
        "## Performance summary",
        f"- **Over budget:** {len(over)}",
        f"- **Within budget:** {len(within)}",
        f"- **No budget set:** {len(unbudgeted)}",
    ])
    return "\n".join(lines)


_HANDLERS = {
    "yearly_summary": _yearly_summary,
    "year_comparison": _year_comparison,
    "week_over_week": _week_over_week,
    "month_over_month": _month_over_month,
    "weekday_analysis": _weekday_analysis,
    "spending_insights": _spending_insights,
    "budget_analysis": _budget_analysis,
}

_REQUIRED_KEYS = {
    "yearly_summary": ("start_date", "end_date"),
    "year_comparison": ("current_year", "previous_year"),
    "week_over_week": ("start_date", "end_date"),
    "month_over_month": ("months",),
    "weekday_analysis": ("start_date", "end_date"),
    "spending_insights": ("start_date", "end_date"),
    "budget_analysis": ("budget_month",),
}


def _complete_entities(entities, message, resolve_period, today):
    """Fill in anything missing (for example from an LLM-extracted request)."""
    atype = entities["analytics_type"]
    if all(entities.get(key) not in (None, "") for key in _REQUIRED_KEYS[atype]):
        return entities

    detected = next(
        (
            item for item in detect_advanced_analytics_requests(message, resolve_period, today)
            if item["analytics_type"] == atype
        ),
        None,
    )
    if detected is None:
        year_start, year_end = _year_range(today.year, today)
        defaults = {
            "yearly_summary": {
                "start_date": _fmt(year_start), "end_date": _fmt(year_end),
                "period_label": f"{today.year} (year to date)",
            },
            "year_comparison": {"current_year": today.year, "previous_year": today.year - 1},
            "week_over_week": {
                "start_date": _fmt(date(today.year, today.month, 1)),
                "end_date": _fmt(today),
                "period_label": today.strftime("%B %Y"),
                "period_mode": "calendar_period",
            },
            "month_over_month": {"months": 6},
            "weekday_analysis": {}, "spending_insights": {}, "budget_analysis": {},
        }[atype]
        if atype in ("weekday_analysis", "spending_insights", "budget_analysis"):
            start, end = date(today.year, today.month, 1), today
            defaults = {
                "start_date": _fmt(start), "end_date": _fmt(end),
                "period_label": _label_range(start, end),
                "budget_month": start.strftime("%m-%Y"),
            }
        detected = defaults
    given = {key: value for key, value in entities.items() if value not in (None, "")}
    return {**detected, **given}


def advanced_analytics_response(entities, message="", resolve_period=None, today=None):
    """
    Build the answer for an advanced analytics request.

    Returns the response text, or None when entities["analytics_type"] is not
    an advanced analytics type (so the caller can continue as before).
    """
    entities = dict(entities or {})
    if entities.get("analytics_type") not in ADVANCED_ANALYTICS_TYPES:
        return None
    today = today or _today()
    try:
        entities = _complete_entities(entities, message, resolve_period, today)
        rows = [] if entities["analytics_type"] == "budget_analysis" else _load_all_expenses()
        return _HANDLERS[entities["analytics_type"]](entities, today, rows)
    except Exception as error:
        print(
            "[ADVANCED ANALYTICS ERROR]",
            entities.get("analytics_type"), type(error).__name__, str(error),
            flush=True,
        )
        return "I couldn't complete that analysis right now. Please try again."


# --------------------------------------------------
# Text for graph.py (LLM supervisor prompt and capability reply)
# --------------------------------------------------

ADVANCED_PROMPT_ADDENDUM = """
ADVANCED ANALYTICS TYPES (intent = analytics):

Some requests are normally resolved before you see them. When one reaches you
(for example inside multi_requests), set entities.analytics_type to one of the
values below. Never calculate figures yourself.

- yearly_summary: yearly / annual spending, month by month, for one year.
  Entities: start_date, end_date (DD-MM-YYYY), period_label, optional category_name.
- year_comparison: year over year, "this year vs last year", "2025 vs 2026".
  Entities: current_year, previous_year (integers), optional category_name.
- week_over_week: weekly spending pattern for a requested calendar month or date range.
  Entities: start_date, end_date (DD-MM-YYYY), period_label, optional category_name.
  With no stated period, default to the current calendar month. Explicit "last N weeks"
  requests may use weeks (integer) for a rolling weekly trend.
- month_over_month: last N months with month-over-month change.
  Entities: months (integer, default 6), optional category_name.
- weekday_analysis: spending by day of the week, weekday vs weekend.
  Entities: start_date, end_date, period_label, optional category_name.
- spending_insights: insights, highlights or an overview of spending.
  Entities: start_date, end_date, period_label, optional category_name.
- budget_analysis: budget vs actual, budget performance or pace.
  Entities: budget_month (MM-YYYY).

Rules:
- A single-period request with no stated period defaults to the current month.
- Comparing two months stays a normal monthly comparison (current_month,
  previous_month). Only whole-year comparisons use year_comparison.
- Listing or searching transactions for a year, quarter, financial year or the
  last N days is transaction_query, not analytics.
"""

ADVANCED_CAPABILITY_TEXT = (
    "- **Yearly spending:** Month-by-month totals and category split for a year, "
    "or this year against last year.\n"
    "- **Week and month trends:** Week-over-week and month-over-month changes.\n"
    "- **Day-of-week patterns:** Which days you spend most, and weekdays vs weekends.\n"
    "- **Spending insights:** Factual highlights for any period.\n"
    "- **Budget analysis:** Budget against actual spending by category, pace and "
    "month-end projection.\n"
)
