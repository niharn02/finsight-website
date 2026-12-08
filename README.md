# FinSight

FinSight is a personal expense tracking and budgeting application with an AI assistant named **Clarry**. It combines a conventional financial dashboard with a conversational interface so users can record transactions, manage category budgets, explore spending patterns, and ask questions about their own expense history.

The application is built as a full-stack web app. A Flask backend exposes authenticated APIs, PostgreSQL stores user data, Supabase Auth verifies user identity, and a LangGraph workflow coordinates Clarry's conversational tasks. LangChain tools provide typed interfaces to application operations, while Python performs financial calculations deterministically.

> **Important scope note:** FinSight is an expense organisation and analysis tool. Its analytics describe recorded activity; they are not personalised investment or financial advice.

---

## Contents

- [What FinSight does](#what-finsight-does)
- [Application features](#application-features)
- [Technology stack](#technology-stack)
- [Architecture](#architecture)
- [How Clarry works](#how-clarry-works)
- [Analytics capabilities](#analytics-capabilities)
- [Data model](#data-model)
- [Security and privacy design](#security-and-privacy-design)
- [Repository structure](#repository-structure)
- [Local setup](#local-setup)
- [Environment variables](#environment-variables)
- [Database setup](#database-setup)
- [Run the application](#run-the-application)
- [API overview](#api-overview)
- [Testing](#testing)
- [Deployment notes](#deployment-notes)
- [Known behaviour and limitations](#known-behaviour-and-limitations)
- [Troubleshooting](#troubleshooting)

## What FinSight does

FinSight helps a user answer three everyday questions:

1. **Where is my money going?** Record expenses and inspect totals by date, category, payment method, and transaction.
2. **How am I doing against my budget?** Set monthly category allocations and compare those allocations with actual spending.
3. **Can I ask questions in plain language?** Use Clarry to query expenses, explore analytics, and carry out supported transaction and budget workflows through a conversation.

The web interface provides the standard dashboard and management screens. Clarry is an additional way to interact with the same underlying application data; it is not a separate spreadsheet or an independent source of financial records.

## Application features

### Dashboard

The dashboard presents a consolidated view of spending for a selected date range. The backend dashboard summary is assembled from the user's stored expense records and includes the metrics and breakdowns used by the frontend.

### Expense and transaction management

Users can:

- Add an expense with a name, amount, date, category, payment method, and optional notes.
- View the expense list.
- Search and filter expenses using supported fields such as name, date range, category, and payment method.
- Retrieve an individual expense.
- Edit an existing expense.
- Delete an expense.

Expense dates use **DD-MM-YYYY** in the application-facing interface. Amounts must be valid positive monetary values.

### Categories

Users can retrieve categories for a selected month, create categories, and remove a category from a selected month. A category can be created or activated for the month associated with an expense or budget.

Category names are resolved case-insensitively in the chatbot's category-budget creation workflow to avoid creating duplicate names through simple casing differences.

### Monthly budgets

FinSight supports category-based monthly budgets. Users can:

- View the category allocations for a month.
- Set or update an allocation for a category.
- View actual category spending against the configured budget.
- See remaining budget and utilisation information in the budget summary.
- Create, update, and remove category budget allocations through supported Clarry workflows.

Budget months use **MM-YYYY** in application-facing requests. The overall monthly budget is derived from the sum of category allocations rather than maintained as a separate independent budget value.

### Spending projection

The budget summary endpoint includes a simple month-end projection for the **current month only**.

The projection uses the average daily spending rate:

`projected month-end spending = (spending so far / calendar days elapsed) × days in the month`

The calculation uses India Standard Time (IST). A projection is not returned for historical or future months, and it is withheld when no spending has been recorded in the current month. This is an estimate based on the observed daily average, not a prediction model.

### Clarry — conversational assistant

Clarry accepts natural-language questions and supported commands about the user's own expenses and budgets. Examples of the types of requests supported by the application include:

- “How much did I spend this month?”
- “Show my expenses from last week.”
- “Find my Zepto transactions from last month.”
- “How much did I spend on Food?”
- “Compare my spending between two months.”
- “Show my weekly spending pattern.”
- “What is my category budget status?”
- “Add an expense …”
- “Edit this transaction …”
- “Delete this transaction …”
- “Create a Transport budget …”

The exact fields required depend on the operation. When a transaction cannot be identified unambiguously, the workflow can ask the user to select or clarify the intended record rather than changing an arbitrary transaction.

Write operations are designed around an approval step. For example, the graph's expense-creation function documents that it is called only after explicit user approval. Budget creation, update, and deletion tools are likewise invoked through graph approval workflows.

### Chat sessions and conversation continuity

The chat API accepts a session UUID and returns a session ID with the response. LangGraph checkpoints are stored in PostgreSQL. The backend namespaces the graph thread using the verified user ID and session ID, so a session identifier is not used as a global conversation key.

The server enforces a maximum of **10 user messages per conversation thread**. When the limit has been reached, the next message starts a new thread. The chat-history endpoint reads the visible human and assistant messages from that thread's checkpoint state.

## Technology stack

| Layer | Technology | Responsibility |
|---|---|---|
| Frontend | HTML, CSS, JavaScript | Public website and authenticated single-page dashboard |
| Backend | Python, Flask | HTTP routes, validation, authentication boundary, application logic |
| Conversational orchestration | LangGraph | Stateful graph workflow, routing, approval and follow-up handling |
| LLM integration | LangChain, langchain-groq | Model client, message types, structured model output and tool interfaces |
| Model provider | Groq | Hosts the configured chat model used by Clarry |
| Operational database | PostgreSQL | Expenses, categories, category budgets, profiles and related application data |
| Authentication | Supabase Auth | User sign-in and access-token verification |
| Database driver | psycopg 3 | PostgreSQL connectivity and parameterised SQL |
| Conversation persistence | LangGraph PostgresSaver | Persistent graph checkpoints |
| Deployment | Gunicorn / Render-compatible Flask process | Production WSGI serving |
| Public web assets | `website/` | Landing page, sign-in and other public information pages |

The configured model defaults to `openai/gpt-oss-20b` in `chatbot/config.py`. It can be overridden with `GROQ_MODEL`.

## Architecture

At a high level, the application is organised as follows:

```mermaid
flowchart TD
    U[User browser] --> FE[Frontend: HTML, CSS, JavaScript]
    FE -->|HTTPS + Supabase access token| API[Flask API]
    FE -->|Google OAuth flow| SA[Supabase Auth]
    API --> AUTH[Verify token and access approval]
    AUTH -->|Verified user identity| APP[Application routes]
    APP --> DB[PostgreSQL application data]
    APP --> CG[Clarry chat endpoint]
    CG --> LG[LangGraph workflow]
    LG --> SUP[Supervisor and intent/entity extraction]
    SUP --> ROUTE[Conditional workflow routing]
    ROUTE --> TOOLS[LangChain tools and Python functions]
    TOOLS --> DB
    LG <--> CP[PostgreSQL LangGraph checkpoints]
    LG --> LLM[Groq chat model via LangChain]
    LLM --> LG
    LG --> CG
    CG --> FE
```

### Request lifecycle

For a normal dashboard or transaction request:

1. The browser sends an API request with the Supabase access token.
2. The Flask authentication decorator validates the token with Supabase Auth.
3. The backend checks whether the verified account is approved to use the application.
4. The verified user UUID is placed in the request context.
5. The route calls a user-scoped database function.
6. PostgreSQL returns only records belonging to that user.
7. Flask returns a JSON response to the frontend.

For a Clarry request:

1. The browser sends the message and a session ID to `POST /api/chat`.
2. Flask authenticates the request and constructs a thread ID from the verified user UUID and session UUID.
3. The LangGraph workflow is invoked with the new human message.
4. The supervisor interprets the request and extracts structured intent and entities.
5. The graph routes the request to the appropriate workflow node.
6. The node invokes the relevant LangChain tool or Python function.
7. Application functions retrieve or modify data through the user-scoped database layer.
8. The graph produces a response, and its state is checkpointed in PostgreSQL.
9. Flask applies a final financial-advice safety boundary and returns the response and session metadata.

## How Clarry works

### LangGraph: workflow orchestration

Clarry is implemented as a LangGraph state graph in `chatbot/graph.py`. The shared `FinSightState` carries information used during a conversation, including:

- Message history.
- Detected intent and extracted entities.
- Independent read-only requests detected in one message.
- Conversation context for interpreting follow-up messages.
- Transaction search matches and selected transaction details.
- Pending operations and approval decisions.
- Clarification, safety and conversation status fields.

The graph uses a structured supervisor output model to classify the request and extract relevant information. Conditional routing then directs the request to the relevant workflow.

This is an explicit graph-driven design: graph nodes call the tools and Python functions they need. The model is not simply given unrestricted database access.

### LangChain: model and tool integration

LangChain is used for the Groq chat model integration, message abstractions, structured output and tool definitions.

Examples of functions exposed as LangChain tools in `chatbot/tools.py` include:

- Expense search and retrieval tools.
- Budget overview and category-budget tools.
- Spending summary and average daily spending tools.
- Weekly, category and payment-method analysis tools.
- Top-expense and monthly trend/comparison tools.

Not every helper is decorated as a LangChain tool. For example, transaction selection resolution and the expense-creation helper are ordinary Python functions called by the graph.

### Deterministic operations

The LLM is responsible for interpreting natural language and generating an explanation. It is not the source of truth for stored balances or arithmetic.

For financial operations, the application retrieves records from PostgreSQL and computes totals, percentages, comparisons, and projections in Python. This makes numerical results reproducible and allows the chatbot to explain calculated results without asking the LLM to perform the underlying arithmetic.

### Transaction disambiguation and approvals

Transaction updates and deletions require the intended transaction to be identified. The transaction resolver can use details such as a displayed selection number, transaction ID, date, and amount. It returns distinct outcomes for no match, invalid selection, ambiguity, a verified selection, or a single match that still needs user verification.

Mutation workflows use pending-operation and approval state. The graph is responsible for obtaining the user's confirmation before invoking the corresponding write operation.

### Persistent state

`chatbot/memory.py` configures a pooled PostgreSQL connection and a LangGraph `PostgresSaver`. Checkpoint tables are stored in a dedicated `langgraph` schema. The saver is initialised during application startup.

A checkpoint stores graph state for a thread. It is different from model training: Clarry does not learn new model weights from a conversation.

## Analytics capabilities

FinSight provides standard dashboard analytics and a separate advanced analytics module.

### Standard analytics

The Python analytics layer in `analytics.py` includes functions for:

- Spending summary and transaction totals for a date range.
- Average daily spending.
- Weekly spending grouped into Monday-to-Sunday weeks.
- Category totals, transaction counts and percentage shares.
- Payment-method totals and percentage shares.
- Largest expenses for a selected period.
- Category budget status.
- Monthly spending trends.
- Comparisons between two months, including category-specific comparisons.

The Flask API also exposes dashboard, category, daily, top-expense, payment-method and monthly analytics endpoints.

### Advanced analytics

`chatbot/advanced_analytics.py` adds the following analysis types:

| Analysis | What it reports |
|---|---|
| Yearly summary | Year-level spending, monthly breakdown and category split |
| Year comparison | Comparison between years, using like-for-like periods for an ongoing year |
| Week over week | Spending across recent or requested weeks and changes between weeks |
| Month over month | Monthly totals and changes between months |
| Weekday analysis | Spending by day of week and weekday-versus-weekend patterns |
| Spending insights | Deterministic factual highlights for a selected period |
| Budget analysis | Category budget versus actual spending, pace and projection |

The advanced period resolver also recognises extended date expressions such as a calendar year, last N days or weeks, quarters, and Indian financial years.

### What “spending insights” means

The current spending-insights implementation generates factual observations from recorded transactions. Depending on the selected period and available data, it can report:

- Total spending and transaction count.
- Number of active spending days and average daily spending.
- Change compared with a previous comparable period.
- Largest spending category and its share.
- Largest category increase or decrease.
- Largest individual expense.
- Highest-spending day.
- Busiest weekday for sufficiently long periods.
- Payment-method breakdown.
- Most frequent expense.
- Budget position for a single calendar month, when applicable.

These are calculated observations, not a personalised financial recommendation engine. The advanced analytics module explicitly states that its numbers are computed in Python and that its output is factual rather than advice.

## Data model

The core PostgreSQL application schema contains these main tables:

| Table | Purpose |
|---|---|
| `profiles` | User profile record associated with a Supabase Auth user |
| `categories` | User-owned expense categories |
| `category_periods` | Tracks which categories are active for a given budget month |
| `category_budgets` | Monthly budget allocation for a category |
| `expenses` | Expense transactions recorded by a user |

The schema uses foreign keys to associate records with Supabase Auth users and to ensure category, budget and expense ownership relationships. Amounts are stored using PostgreSQL numeric types rather than floating-point database columns.

The repository also contains schema and migration assets for supporting application features, including signup/access approval and LangGraph checkpoint storage. Review the SQL files and rollout notes before applying them to a new Supabase project; they serve different purposes and should not be treated as interchangeable schema files.

## Security and privacy design

Security is enforced at multiple layers:

- **Supabase token verification:** protected Flask routes require a bearer token that is verified with Supabase Auth.
- **Server-derived identity:** the backend obtains the user UUID from the verified token. Financial endpoints do not trust a browser-supplied user ID.
- **User-scoped database access:** the scoped database adapter injects the verified user identity into database functions that require it.
- **Ownership checks:** database operations validate that referenced categories and records belong to the authenticated user.
- **Parameterised SQL:** PostgreSQL queries use bound parameters rather than constructing SQL from user-provided values.
- **Row Level Security:** the core schema enables RLS and defines ownership policies for core user-owned tables.
- **Access approval:** the authentication layer checks the server-side approval status before protected handlers run. Administrator identities are configured server-side.
- **Chat thread isolation:** the graph thread key is namespaced with the verified user UUID.
- **Secret handling:** API keys, service-role credentials, database URLs and handoff encryption keys are read from environment variables, not intended to be committed to source control.
- **Financial-advice boundary:** Clarry includes request and output checks to prevent personalised financial or investment recommendations from being returned.

The Supabase service-role key is a privileged secret. It must remain on the server and must never be placed in frontend JavaScript or exposed to a browser.

## Repository structure

The main repository layout is:

```text
.
├── app.py                         # Flask application and HTTP API routes
├── auth.py                        # Supabase token verification and route protection
├── auth_handoff.py                # Short-lived frontend/backend auth handoff
├── signup_approval.py             # Access-request and administrator endpoints
├── analytics.py                   # Standard deterministic analytics
├── database_postgres.py           # PostgreSQL data-access implementation
├── database.py                    # Earlier database implementation retained in repo
├── postgres_connection.py         # PostgreSQL connection helpers
├── user_context.py                # Request-scoped authenticated user identity
├── finsight_core_schema.sql       # Core application database schema
├── finsight_schema.sql            # Database schema dump / supporting schema
├── requirements.txt               # Runtime Python dependencies
├── requirements-test.txt          # Test dependency list
├── .env.example                   # Environment variable template
├── chatbot/
│   ├── graph.py                   # LangGraph state, supervisor and workflows
│   ├── tools.py                   # LangChain tools and operation helpers
│   ├── advanced_analytics.py      # Extended deterministic analytics
│   ├── config.py                  # Groq chat model configuration
│   ├── memory.py                  # PostgreSQL LangGraph checkpointer
│   ├── scoped_database.py         # Injects verified user identity into DB calls
│   └── safety.py                  # Financial-advice request/output checks
├── templates/
│   └── index.html                 # Authenticated single-page application
├── website/
│   ├── index.html                 # Public landing page
│   ├── sign_in.html               # Sign-in page
│   ├── create_account.html        # Account entry page
│   ├── supabase-config.js         # Browser-side Supabase client/auth flow
│   ├── terms_of_service.html
│   ├── privacy_policy.html
│   ├── security.html
│   └── images/
├── migrations/
│   ├── signup_approval.sql
│   └── SIGNUP_APPROVAL_ROLLOUT.md
└── tests/
    ├── test_account_deletion.py
    ├── test_advanced_analytics.py
    └── test_chatbot_conversation_regressions.py
```

The authenticated application is a single-page interface served from `templates/index.html`. The public landing and account-related pages are served from `website/`.

## Local setup

### Prerequisites

- Python installed locally.
- A PostgreSQL database accessible to the backend (the project is configured to use Supabase PostgreSQL).
- A Supabase project with Auth configured.
- A Groq API key for Clarry.
- Git.

### 1. Clone the repository

```bash
git clone https://github.com/niharn02/finsight-website.git
cd finsight-website
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For the repository's tests, install the additional test dependencies if required:

```bash
pip install -r requirements-test.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and populate the required values. See [Environment variables](#environment-variables).

### 5. Configure Supabase

Create/configure the Supabase project, enable the authentication provider used by the frontend, and apply the appropriate SQL schema and supporting migrations. The backend expects the core PostgreSQL tables to exist; `database_postgres.py` does not automatically import old SQLite data or create/alter the core tables.

The LangGraph checkpointer also expects a dedicated `langgraph` schema and appropriate database-role permissions. The schema and checkpoint setup must be prepared before the backend starts.

### 6. Start the Flask application

```bash
python app.py
```

The development server starts on port **5000**. Open:

- Public website: `http://127.0.0.1:5000/`
- Authenticated app routes: `http://127.0.0.1:5000/dashboard`

A working Supabase configuration is required to sign in and use protected application APIs. A Groq API key is required for Clarry.

## Environment variables

The checked-in `.env.example` documents the following variables:

| Variable | Required purpose |
|---|---|
| `GROQ_API_KEY` | API key used by LangChain's Groq chat model |
| `GROQ_MODEL` | Optional model override; defaults to `openai/gpt-oss-20b` |
| `SUPABASE_URL` | Supabase project URL |
| `SUPABASE_ANON_KEY` | Public Supabase API key used by the backend for Auth verification and by the browser client configuration |
| `SUPABASE_SERVICE_ROLE_KEY` | Server-only privileged key used for administrative Auth operations such as account deletion |
| `DATABASE_URL` | PostgreSQL connection string used by the backend and LangGraph checkpoint store |
| `FINANCE_ADMIN_USER_IDS` | Comma-separated Supabase user UUIDs authorised for administrator operations |
| `HANDOFF_ENCRYPTION_KEY` | Fernet key used to protect the short-lived sign-in handoff |

Do not commit your real `.env` file or share secret values. Keep the service-role key and database connection string on the server only.

## Database setup

The application-facing database layer is PostgreSQL. The core schema includes the tables described in [Data model](#data-model), with user ownership represented by the Supabase Auth UUID.

Important implementation details:

- Expense dates are accepted as `DD-MM-YYYY` and converted to PostgreSQL dates.
- Budget months are accepted as `MM-YYYY` and represented as the first day of the month in the database.
- Monetary values are validated and represented with `Decimal` before being written.
- Database operations require a verified `user_id`.
- Category and budget rows are associated with the owning user.
- Core tables have RLS enabled in the schema.

The repository contains more than one SQL asset. Inspect each file before applying it. In particular, the core application schema, a full schema dump, signup approval migration, and LangGraph checkpoint schema are not interchangeable. The checkpointer's dedicated schema is selected by `chatbot/memory.py` using its PostgreSQL connection search path.

The active PostgreSQL implementation does not automatically migrate data from the earlier `database.py` implementation. If you are moving an existing installation, plan and verify data migration separately.

## API overview

The Flask backend exposes JSON endpoints. The following is a functional overview of the routes present in the application; all financial and chatbot routes are protected by Supabase authentication unless explicitly noted.

| Area | Endpoint | Purpose |
|---|---|---|
| Health | `GET /api/health` | Public API health check |
| Profile | `GET /api/profile` | Return the verified user's display profile |
| Account | `POST /api/account/delete` | Delete the authenticated user's account through Supabase Auth Admin API |
| Categories | `GET /api/categories?month=MM-YYYY` | Retrieve categories for a month |
| Categories | `POST /api/categories` | Create a category |
| Categories | `DELETE /api/categories/<category_id>` | Remove a category from a selected month |
| Expenses | `GET /api/expenses` | List expenses or search using optional filters |
| Expenses | `GET /api/expenses/<expense_id>` | Retrieve one expense |
| Expenses | `POST /api/expenses` | Add an expense |
| Expenses | `PUT /api/expenses/<expense_id>` | Update an expense |
| Expenses | `DELETE /api/expenses/<expense_id>` | Delete an expense |
| Budget | `GET /api/budgets/categories?month=MM-YYYY` | Retrieve category budget allocations |
| Budget | `PUT /api/budgets/categories` | Create or update a category allocation |
| Budget | `GET /api/budget/summary?month=MM-YYYY` | Retrieve monthly budget, category spending and projection |
| Analytics | `GET /api/analytics/dashboard` | Retrieve dashboard analytics |
| Analytics | `GET /api/analytics/categories` | Retrieve category analytics |
| Analytics | `GET /api/analytics/daily` | Retrieve daily summaries |
| Analytics | `GET /api/analytics/top-expenses` | Retrieve largest expenses |
| Analytics | `GET /api/analytics/payment-methods` | Retrieve payment-method summary |
| Analytics | `GET /api/analytics/monthly` | Retrieve monthly trend |
| Chat | `POST /api/chat` | Invoke Clarry's LangGraph workflow |
| Chat | `GET /api/chat/history?session_id=<uuid>` | Retrieve visible messages for a chat session |
| Access | `GET /api/access/status` | Check account access status |
| Access | `POST /api/access/request` | Submit or refresh an access request |
| Access | `GET /api/access/notifications` | Retrieve access notifications |
| Admin | `GET /api/admin/access-requests` | List access requests for an authorised administrator |
| Admin | `POST /api/admin/access-requests/<user_id>/<action>` | Approve, reject or revoke an access request |

Protected endpoints expect an HTTP header in this form:

```http
Authorization: Bearer <supabase_access_token>
```

Request bodies and query parameters are validated by the route handlers. Refer to `app.py` for the exact request and response fields for an individual endpoint.

## Testing

The repository includes tests covering:

- Account deletion behaviour.
- Advanced analytics calculations and period handling.
- Chatbot conversation and intent regressions.

Run the test suite from the repository root:

```bash
pytest
```

If the test command is unavailable, install the dependencies listed in `requirements-test.txt` and ensure the runtime dependencies are installed as well. Tests that mock application services can run without a live production database; any integration test requiring external services must be configured separately.

## Deployment notes

The application is structured for a hosted Flask deployment:

1. Provision a PostgreSQL database and apply the required schema and supporting migrations.
2. Configure Supabase Auth and the frontend's allowed redirect URLs/origins.
3. Configure all server-side environment variables in the hosting platform.
4. Ensure the PostgreSQL role can access the application schema and the dedicated `langgraph` checkpoint schema.
5. Deploy the Flask application with a production WSGI server such as Gunicorn.
6. Confirm the health endpoint, authentication handoff, protected APIs, and Clarry workflow after deployment.

The repository's Flask entry point is `app.py`, where the application object is named `app`. A typical WSGI target is therefore `app:app`. The local `python app.py` command is for development and should not be used as the production serving process.

The frontend includes Supabase browser configuration and a short-lived authentication handoff between the public frontend and dashboard. Configure the exact production origins and redirect URLs for your own deployment; do not assume local development origins are suitable for production.

## Known behaviour and limitations

- Clarry depends on the configured Groq service. Provider rate limits or outages can temporarily prevent chat responses.
- The chat backend limits a conversation thread to ten user messages before starting a new thread.
- The month-end spending projection is a simple average-rate estimate for the current month only.
- Advanced analytics are descriptive and deterministic; they do not provide personalised financial or investment advice.
- The current spending-insights module reports observations from recorded data. It should not be described as a machine-learning anomaly detector or a personalised recommendation engine.
- Analytics are based on expenses entered into FinSight. Missing, incorrectly categorised, or incorrectly dated transactions affect the resulting analysis.
- The active database layer is PostgreSQL. The presence of `database.py` does not mean the deployed application automatically uses or migrates a local SQLite database.
- The backend requires the PostgreSQL checkpoint schema and permissions before startup because the checkpointer is initialised when the Flask application starts.

## Troubleshooting

### Application fails during startup

Check that `DATABASE_URL` is set and points to a reachable PostgreSQL database. Confirm that the core schema and the dedicated LangGraph checkpoint schema exist and that the configured database role has the required permissions.

### Supabase authentication fails

Verify `SUPABASE_URL`, `SUPABASE_ANON_KEY`, the provider configuration, and the allowed redirect URLs. Protected API requests must include a current Supabase access token.

### User is authenticated but cannot access the app

The backend checks the account's access-approval status before allowing protected requests. Check the access status and ensure the account has been approved by an administrator configured in `FINANCE_ADMIN_USER_IDS`.

### Clarry does not respond

Check `GROQ_API_KEY`, the optional `GROQ_MODEL` value, network connectivity, and Groq provider availability or rate limits. Provider errors are logged on the server while the browser receives a generic user-facing message.

### Chat history cannot be loaded

Check that the PostgreSQL `langgraph` schema exists, the database role has access to it, and the checkpoint tables were created successfully. Chat history is loaded from the LangGraph checkpoint associated with the user-scoped thread ID.

### Analytics do not match expectations

Check the selected date range, transaction dates, category assignments, and payment methods. The application uses `DD-MM-YYYY` for expense dates and `MM-YYYY` for budget months in its API-facing formats.

---

## Contributing

Contributions should preserve the separation between language understanding and financial computation:

- Keep financial calculations deterministic and testable in Python.
- Keep database access scoped to the authenticated user.
- Validate inputs at the API and database boundaries.
- Require explicit confirmation for state-changing chatbot operations.
- Add regression tests when changing intent parsing, period resolution, transaction selection, or analytics behaviour.
- Never commit credentials, access tokens, service-role keys, or production database URLs.

## License

No license file was present in the repository when this README was prepared. Unless a license is added, do not assume that the source is available for unrestricted reuse.
