"""Named lake queries: the only SQL that reads ``equity``/``macro`` (01 §1.1).

The adapter accepts only :class:`NamedQuery` objects, so ad-hoc SQL cannot reach the lake. Each query declares the
relations it reads (the ban list checks them as well as the text) and documents cost and index. The read session has
an empty ``search_path``, so every relation must be schema-qualified.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pyarrow as pa


@dataclass(frozen=True)
class NamedQuery:
    name: str
    sql: str
    sources: tuple[str, ...]
    doc: str = ""
    arrow_types: dict[str, pa.DataType] = field(default_factory=dict)
    """Explicit column types for COPY → Arrow (no inference surprises)."""
    snapshot_exempt: tuple[str, ...] = ()
    """Ban-list names this query may touch in ``LakeMode.SNAPSHOT`` only (05 O5: the vendor-estimate pull).
    BACKTEST mode ignores it and still refuses the query."""


# ── session / health ─────────────────────────────────────────────────────────────────────────────────────────
SESSION_SETTINGS = NamedQuery(
    "session_settings",
    "select current_user, current_setting('is_superuser'), current_setting('default_transaction_read_only'),"
    " current_setting('transaction_read_only'), current_setting('statement_timeout'),"
    " current_setting('application_name'), current_setting('search_path')",
    sources=(),
    doc="Identity and session guards of the read connection. Constant time.",
)

ROLE_ATTRIBUTES = NamedQuery(
    "role_attributes",
    "select rolsuper, rolbypassrls, rolcreaterole, rolcreatedb from pg_catalog.pg_roles where rolname = current_user",
    sources=("pg_catalog.pg_roles",),
    doc="Attributes of the connected role (03 §C1 expects bypassrls and nothing else).",
)

WRITE_GRANTS_ON_LAKE = NamedQuery(
    "write_grants_on_lake",
    """
    select n.nspname || '.' || c.relname
    from pg_catalog.pg_class c join pg_catalog.pg_namespace n on n.oid = c.relnamespace
    where n.nspname in ('equity', 'macro') and c.relkind in ('r', 'p', 'v', 'm')
      and (has_table_privilege(c.oid, 'INSERT') or has_table_privilege(c.oid, 'UPDATE')
           or has_table_privilege(c.oid, 'DELETE') or has_table_privilege(c.oid, 'TRUNCATE'))
    union all
    select n.nspname from pg_catalog.pg_namespace n
    where n.nspname in ('equity', 'macro') and has_schema_privilege(n.oid, 'CREATE')
    order by 1
    """,
    sources=("pg_catalog.pg_class", "pg_catalog.pg_namespace"),
    doc="Any write privilege the current role holds on the lake (must be empty). ~65 relations; < 50 ms.",
)

UNREADABLE_LAKE_TABLES = NamedQuery(
    "unreadable_lake_tables",
    """
    select n.nspname || '.' || c.relname
    from pg_catalog.pg_class c join pg_catalog.pg_namespace n on n.oid = c.relnamespace
    where n.nspname in ('equity', 'macro') and c.relkind in ('r', 'p', 'v', 'm')
      and not has_table_privilege(c.oid, 'SELECT')
    order by 1
    """,
    sources=("pg_catalog.pg_class", "pg_catalog.pg_namespace"),
    doc="Lake relations the role cannot SELECT (must be empty after bootstrap-role).",
)

RO_WRITE_PROBE = NamedQuery(
    "ro_write_probe",
    "create temp table ideation_ro_probe (x int)",
    sources=(),
    doc="Must fail with ReadOnlySqlTransaction on the read path. A temp table is session-local, so it is harmless.",
)

LISTING_HISTORY_COUNT = NamedQuery(
    "listing_history_count",
    "select count(*) from equity.listing_history",
    sources=("equity.listing_history",),
    doc="RLS-bypass proof (03 §B5): > 0 rows only if the role has BYPASSRLS. 16k rows; ~60 ms.",
)

SCHEMA_MIGRATIONS = NamedQuery(
    "schema_migrations",
    "select version, name, checksum from ideation.schema_migration order by version",
    sources=("ideation.schema_migration",),
    doc="Applied migrations (ideation schema, readable by its owner on the read path).",
)

# ── freshness ────────────────────────────────────────────────────────────────────────────────────────────────
BHAV_MAX_DATE = NamedQuery(
    "bhav_max_date",
    "select max(date) from equity.nse_bhav_full",
    sources=("equity.nse_bhav_full",),
    doc="Last bhavcopy session. Index nse_bhav_full_date_idx; < 10 ms.",
)

NSEI_SESSIONS_AFTER = NamedQuery(
    "nsei_sessions_after",
    "select max(date), count(*) filter (where date > %(after)s) from macro.series_daily where code = '^NSEI'",
    sources=("macro.series_daily",),
    doc="Last ^NSEI session and how many ^NSEI sessions bhav is missing. PK (code, date); < 10 ms.",
)

SCRAPE_RUNS_RUNNING = NamedQuery(
    "scrape_runs_running",
    """
    select count(*) filter (where started_at >= now() - make_interval(hours => %(active_hours)s)),
           count(*) filter (where started_at <  now() - make_interval(hours => %(active_hours)s)),
           max(started_at)
    from equity.scrape_run where status = 'running'
    """,
    sources=("equity.scrape_run",),
    doc="Scraper runs still marked running: recent (likely active) vs older (stale rows never closed).",
)

# ── bulk reads (COPY → Arrow) ────────────────────────────────────────────────────────────────────────────────
LISTING_HISTORY = NamedQuery(
    "listing_history",
    "select symbol, isin, series, first_seen, last_seen, is_listed_now from equity.listing_history"
    " order by symbol, series, isin",
    sources=("equity.listing_history",),
    doc="Every NSE (symbol, isin, series) ever seen, 2010+. 16k rows; ~100 ms. isin is '' (not NULL) pre-2011-06.",
    arrow_types={
        "symbol": pa.string(),
        "isin": pa.string(),
        "series": pa.string(),
        "first_seen": pa.date32(),
        "last_seen": pa.date32(),
        "is_listed_now": pa.bool_(),
    },
)


# ── Phase 1 snapshot (01 §1.2, 05 §10.3 P1). Run inside one REPEATABLE READ READ ONLY transaction. ────────────────
# Every query is backtest-safe (ban list) except EARNINGS_VENDOR_FULL, which carries a narrow ``snapshot_exempt``
# honoured only in LakeMode.SNAPSHOT. Rows are re-sorted in Arrow after the pull, so ORDER BY is omitted on the
# large tables (the sort would run inside the transaction).
_D, _S, _F, _I, _B = pa.date32(), pa.string(), pa.float64(), pa.int64(), pa.bool_()

LAKE_STATE = NamedQuery(
    "lake_state",
    """
    select (select max(date) from equity.nse_bhav_full) as max_bhav,
           (select max(date) from macro.series_daily where code = '^NSEI') as max_nsei,
           (select max(updated_at) from equity.financial_fact) as max_fact_ts,
           (select count(*) from equity.financial_fact) as n_fact,
           (select max(as_of) from equity.shares_outstanding) as max_shares,
           (select count(*) from equity.shares_outstanding) as n_shares,
           (select max(event_date) from equity.earnings_event) as max_event,
           (select count(*) from equity.earnings_event) as n_event,
           (select max(fetched_at) from equity.adj_factor) as max_factor_ts,
           (select count(*) from equity.adj_factor) as n_factor,
           (select count(*) from equity.listing_history) as n_listing,
           (select max(loaded_at) from equity.nse_symbol_change) as max_symchg_ts,
           (select count(*) from equity.company) as n_company,
           (select count(*) from equity.shareholding) as n_shp
    """,
    sources=(
        "equity.nse_bhav_full",
        "macro.series_daily",
        "equity.financial_fact",
        "equity.shares_outstanding",
        "equity.earnings_event",
        "equity.adj_factor",
        "equity.listing_history",
        "equity.nse_symbol_change",
        "equity.company",
        "equity.shareholding",
    ),
    doc="Lake fingerprint for the snapshot manifest and run_key. Index-only maxima plus counts; ~1-2 s.",
)

COMPANY = NamedQuery(
    "company",
    "select company_id, nse_symbol, bse_code, isin, name, sector, industry_group, industry, sub_industry,"
    " industry_code, has_consolidated from equity.company",
    sources=("equity.company",),
    doc="Today's company master (2.6k rows). Reference data: current labels, never a survivorship filter.",
    arrow_types={
        "company_id": _I,
        "nse_symbol": _S,
        "bse_code": _S,
        "isin": _S,
        "name": _S,
        "sector": _S,
        "industry_group": _S,
        "industry": _S,
        "sub_industry": _S,
        "industry_code": _S,
        "has_consolidated": _B,
    },
)

METRIC = NamedQuery(
    "metric",
    "select metric_id, section, name, unit, canonical_code, source from equity.metric",
    sources=("equity.metric",),
    doc="Fundamental line-item dictionary (~500 rows).",
    arrow_types={"metric_id": _I, "section": _S, "name": _S, "unit": _S, "canonical_code": _S, "source": _S},
)

SYMBOL_CHANGE = NamedQuery(
    "symbol_change",
    "select old_symbol, new_symbol, effective_date, company_name from equity.nse_symbol_change",
    sources=("equity.nse_symbol_change",),
    doc="NSE symbol changes since 1999 (1.1k rows).",
    arrow_types={"old_symbol": _S, "new_symbol": _S, "effective_date": _D, "company_name": _S},
)

NAME_CHANGE = NamedQuery(
    "name_change",
    "select symbol, old_name, new_name, effective_date from equity.nse_name_change",
    sources=("equity.nse_name_change",),
    doc="NSE name changes (2.1k rows).",
    arrow_types={"symbol": _S, "old_name": _S, "new_name": _S, "effective_date": _D},
)

BHAV = NamedQuery(
    "bhav",
    "select symbol, series, date, open, high, low, close, prev_close, ttl_trd_qnty, turnover_lacs, no_of_trades,"
    " deliv_qty, deliv_per from equity.nse_bhav_full where series in ('EQ', 'BE', 'BZ') and date >= %(since)s",
    sources=("equity.nse_bhav_full",),
    doc="NSE bhavcopy, EQ/BE/BZ only (SME series excluded), raw closes (not CA-adjusted). ~7.3M rows; ~25 s COPY.",
    arrow_types={
        "symbol": _S,
        "series": _S,
        "date": _D,
        "open": _F,
        "high": _F,
        "low": _F,
        "close": _F,
        "prev_close": _F,
        "ttl_trd_qnty": _I,
        "turnover_lacs": _F,
        "no_of_trades": _I,
        "deliv_qty": _I,
        "deliv_per": _F,
    },
)

BHAV_DATES = NamedQuery(
    "bhav_dates",
    "select date, count(*) as n_rows, count(*) filter (where series in ('EQ', 'BE', 'BZ')) as n_eq"
    " from equity.nse_bhav_full where date >= %(since)s group by date",
    sources=("equity.nse_bhav_full",),
    doc="Distinct bhav sessions (all series) for the calendar (02 §2.3). Seq scan, ~3 s.",
    arrow_types={"date": _D, "n_rows": _I, "n_eq": _I},
)

ADJ_FACTOR = NamedQuery(
    "adj_factor",
    "select symbol, ex_date, factor, kind, source from equity.adj_factor",
    sources=("equity.adj_factor",),
    doc="Split/bonus/dividend price factors keyed on today's symbol (26k rows). price_after = factor * before.",
    arrow_types={"symbol": _S, "ex_date": _D, "factor": _F, "kind": _S, "source": _S},
)

CORPORATE_ACTION = NamedQuery(
    "corporate_action",
    "select company_id, action_type, ex_date, value, detail, source from equity.corporate_action",
    sources=("equity.corporate_action",),
    doc="Dividend/split/bonus/rights events (28k rows); rights rows flag labels (02 §3.2).",
    arrow_types={"company_id": _I, "action_type": _S, "ex_date": _D, "value": _F, "detail": _S, "source": _S},
)

SHARES_OUTSTANDING = NamedQuery(
    "shares_outstanding",
    "select company_id, as_of, shares, source from equity.shares_outstanding",
    sources=("equity.shares_outstanding",),
    doc="yfinance shares as-of (raw, not restated). 2M rows; ~5 s.",
    arrow_types={"company_id": _I, "as_of": _D, "shares": _I, "source": _S},
)

FINANCIAL_FACT = NamedQuery(
    "financial_fact",
    "select company_id, basis, metric_id, period_type, period_end, value, updated_at from equity.financial_fact"
    " where period_type in ('A', 'Q', 'H')",
    sources=("equity.financial_fact",),
    doc="Annual/quarterly/half-year facts (8.2M rows; the current-snapshot rolling period type is excluded). ~25 s.",
    arrow_types={
        "company_id": _I,
        "basis": _S,
        "metric_id": _I,
        "period_type": _S,
        "period_end": _D,
        "value": _F,
        "updated_at": pa.timestamp("us", tz="UTC"),
    },
)

SHAREHOLDING = NamedQuery(
    "shareholding",
    "select company_id, frequency, category, period_end, value from equity.shareholding",
    sources=("equity.shareholding",),
    doc="Shareholding pattern by category, Y (2017+) and Q (2023+). 267k rows.",
    arrow_types={"company_id": _I, "frequency": _S, "category": _S, "period_end": _D, "value": _F},
)

EARNINGS_DATES = NamedQuery(
    "earnings_dates",
    "select company_id, event_date, (eps_reported is not null) as has_eps_reported, source from equity.earnings_event",
    sources=("equity.earnings_event",),
    doc="Results-event dates (no estimates; 05 §10.3). 29k rows. Future-dated rows are schedules.",
    arrow_types={"company_id": _I, "event_date": _D, "has_eps_reported": _B, "source": _S},
)

EARNINGS_VENDOR_FULL = NamedQuery(
    "earnings_vendor_full",
    "select company_id, event_date, eps_estimate, eps_reported from equity.earnings_event",
    sources=("equity.earnings_event",),
    doc="Vendor estimate vs reported EPS (05 O5): snapshot-mode only. Consumers: outcomes/analyst.py and "
    "features/events_vendor.py through PitView.earnings_vendor(); available_from = event_date + 1.",
    arrow_types={"company_id": _I, "event_date": _D, "eps_estimate": _F, "eps_reported": _F},
    snapshot_exempt=("eps_estimate",),
)

SERIES_DAILY = NamedQuery(
    "series_daily",
    "select code, date, value from macro.series_daily",
    sources=("macro.series_daily",),
    doc="Daily indices / FX / commodities (142k rows).",
    arrow_types={"code": _S, "date": _D, "value": _F},
)

SERIES_MONTHLY = NamedQuery(
    "series_monthly",
    "select code, period, value, base_year from macro.series_monthly",
    sources=("macro.series_monthly",),
    doc="MoSPI monthly series as revised today (19k rows).",
    arrow_types={"code": _S, "period": _D, "value": _F, "base_year": _S},
)

SERIES_ANNUAL = NamedQuery(
    "series_annual",
    "select code, year, value from macro.series_annual",
    sources=("macro.series_annual",),
    doc="World Bank annual series (1k rows).",
    arrow_types={"code": _S, "year": _I, "value": _F},
)

MACRO_SERIES = NamedQuery(
    "macro_series",
    "select code, name, source, unit, freq, base_year from macro.series",
    sources=("macro.series",),
    doc="Macro series dictionary.",
    arrow_types={"code": _S, "name": _S, "source": _S, "unit": _S, "freq": _S, "base_year": _S},
)

FPI_SECTOR = NamedQuery(
    "fpi_sector",
    "select report_date, sector, measure, route, inr_cr, usd_mn from macro.fpi_sector_fortnightly",
    sources=("macro.fpi_sector_fortnightly",),
    doc="FPI sector flows, fortnightly from 2020-05 (100k rows).",
    arrow_types={"report_date": _D, "sector": _S, "measure": _S, "route": _S, "inr_cr": _F, "usd_mn": _F},
)

ISSUE_SIZE = NamedQuery(
    "issue_size",
    "select symbol, date, series, face_value, issue_size from equity.nse_issue_size",
    sources=("equity.nse_issue_size",),
    doc="Face value and issued shares from 2024-02 (8.8k rows); B2 market-cap face value (03 §C2).",
    arrow_types={"symbol": _S, "date": _D, "series": _S, "face_value": _F, "issue_size": _I},
)

YF_ADJ_CLOSE = NamedQuery(
    "yf_adj_close",
    "select symbol, date, adj_close, volume from equity.historical_prices where date >= %(since)s",
    sources=("equity.historical_prices",),
    doc="yfinance total-return adj_close, ONLY for the T-22 label cross-check (never a valuation price). ~7M rows.",
    arrow_types={"symbol": _S, "date": _D, "adj_close": _F, "volume": _I},
)

DOCUMENTS_CATALOG = NamedQuery(
    "documents_catalog",
    "select company_id, doc_type, period_label, doc_date, source, fetch_source, page_count, char_count, pdf_sha256,"
    " text_path from equity.document where status = 'ok' and doc_type in ('concall_transcript', 'concall_ppt')",
    sources=("equity.document",),
    doc="Extracted concall transcripts and presentations (05 §7.1; ~54k rows, one scan, < 1 s). doc_date is month-"
    "granular. Reads no ban-listed source: no estimates, no snapshots, no status/completeness bookkeeping.",
    arrow_types={
        "company_id": _I,
        "doc_type": _S,
        "period_label": _S,
        "doc_date": _D,
        "source": _S,
        "fetch_source": _S,
        "page_count": _I,
        "char_count": _I,
        "pdf_sha256": _S,
        "text_path": _S,
    },
)

# ── expert ledger (04 §6; live-only consumer, ideation/experts) ────────────────────────────────────────────────
EXPERT_BHAV_CLOSES = NamedQuery(
    "expert_bhav_closes",
    "select symbol, date, close from equity.nse_bhav_full where symbol = any(%(symbols)s)"
    " and series in ('EQ', 'BE', 'BZ') and date >= %(since)s",
    sources=("equity.nse_bhav_full",),
    doc="Raw closes for a handful of symbols since a date (expert forward ledger). Index on (symbol, date); < 50 ms.",
)

EXPERT_BENCH = NamedQuery(
    "expert_bench",
    "select date, value from macro.series_daily where code = %(code)s and date >= %(since)s order by date",
    sources=("macro.series_daily",),
    doc="One index series since a date (expert ledger benchmark). PK (code, date); < 10 ms.",
)

EXPERT_ADJ_FACTOR = NamedQuery(
    "expert_adj_factor",
    "select symbol, ex_date, factor from equity.adj_factor where symbol = any(%(symbols)s) and ex_date >= %(since)s",
    sources=("equity.adj_factor",),
    doc="Split/bonus/dividend factors for a handful of symbols since a date. 26k rows total; < 20 ms.",
)

ANNUAL_CATALOG = NamedQuery(
    "annual_catalog",
    "select company_id, doc_type, period_label, fiscal_year, doc_date, source, fetch_source, page_count, char_count,"
    " pdf_sha256, text_path from equity.document where status = 'ok' and doc_type = 'annual_report'",
    sources=("equity.document",),
    doc="Extracted annual reports (05 §12 item 2, PT3; ~29k rows, one scan, < 1 s). doc_date is NULL, only fiscal_year "
    "is known. Reads no ban-listed source.",
    arrow_types={
        "company_id": _I,
        "doc_type": _S,
        "period_label": _S,
        "fiscal_year": _I,
        "doc_date": _D,
        "source": _S,
        "fetch_source": _S,
        "page_count": _I,
        "char_count": _I,
        "pdf_sha256": _S,
        "text_path": _S,
    },
)

# ── per-ticker research agents (P8; live-only consumers, ideation/agents) ──────────────────────────────────────
# Every query takes an id or symbol array, so one statement serves a single company or a whole sweep batch.
AGENT_DIRECTORY = NamedQuery(
    "agent_directory",
    "select company_id, nse_symbol, bse_code, isin, name, sector, industry_group, industry, sub_industry,"
    " industry_code, website, about, key_points, pros, cons from equity.company where nse_symbol is not null",
    sources=("equity.company",),
    doc="Every company with its labels and profile text (2.6k rows; ~70 ms). Labels go through "
    "classification.repair_classification before use.",
)

AGENT_SYMBOL_CHANGES = NamedQuery(
    "agent_symbol_changes",
    "select old_symbol, new_symbol, effective_date from equity.nse_symbol_change order by effective_date",
    sources=("equity.nse_symbol_change",),
    doc="Old ticker -> new ticker, so a question about ZOMATO finds ETERNAL. ~1k rows.",
)

AGENT_NAME_CHANGES = NamedQuery(
    "agent_name_changes",
    "select symbol, old_name, new_name, effective_date from equity.nse_name_change order by effective_date",
    sources=("equity.nse_name_change",),
    doc="Former company names by ticker, for name resolution.",
)

AGENT_SESSION_ROWS = NamedQuery(
    "agent_session_rows",
    "select date, count(*)::int as n from equity.nse_bhav_full where date >= %(since)s and series in ('EQ', 'BE')"
    " group by date order by date",
    sources=("equity.nse_bhav_full",),
    doc="Shares priced per exchange session, for the freshness checks of the weekly run.",
)

AGENT_LAST_CLOSES = NamedQuery(
    "agent_last_closes",
    "select distinct on (symbol) symbol, date, close::float8 as close from equity.nse_bhav_full"
    " where series in ('EQ', 'BE') and date = (select max(date) from equity.nse_bhav_full)"
    " order by symbol, turnover_lacs desc nulls last",
    sources=("equity.nse_bhav_full",),
    doc="Closing prices of the newest exchange session, for the daily check between weekly runs.",
)

AGENT_PRICE_NOTICES = NamedQuery(
    "agent_price_notices",
    "select n.symbol, n.ex_date, n.purpose, b.open::float8 as open from (select distinct symbol, ex_date, purpose"
    " from equity.nse_corp_action where ex_date >= %(since)s"
    " and purpose ~* 'bonus|spl|sub-?\\s?di|demerg') n"
    " left join lateral (select x.open from equity.nse_bhav_full x where n.purpose ~* 'demerg'"
    " and x.symbol = n.symbol and x.date between n.ex_date and n.ex_date + 14"
    " order by x.date, x.turnover_lacs desc nulls last limit 1) b on true"
    " order by n.ex_date, n.symbol, n.purpose",
    sources=("equity.nse_corp_action", "equity.nse_bhav_full"),
    doc="NSE's bonus, split and demerger notices, with the first opening price after a demerger. ~900 rows.",
)

AGENT_SNAPSHOTS = NamedQuery(
    "agent_snapshots",
    "select distinct on (company_id) company_id, as_of, market_cap_cr::float8, price::float8, high_52w::float8,"
    " low_52w::float8, pe::float8, book_value::float8, dividend_yield_pct::float8, roce_pct::float8, roe_pct::float8"
    " from equity.market_snapshot order by company_id, as_of desc",
    sources=("equity.market_snapshot",),
    doc="Latest screener snapshot of every company (peer groups need them all). ~50 ms.",
)

AGENT_QUOTES = NamedQuery(
    "agent_quotes",
    "select distinct on (symbol) symbol, date, close::float8, prev_close::float8, turnover_lacs::float8,"
    " deliv_per::float8 from equity.nse_bhav_full where symbol = any(%(symbols)s) and series in ('EQ', 'BE', 'BZ')"
    " and date >= %(since)s order by symbol, date desc",
    sources=("equity.nse_bhav_full",),
    doc="Last bhavcopy row per symbol. Index on (symbol, date).",
)

AGENT_METRICS = NamedQuery(
    "agent_metrics",
    """
    select m.metric_id, m.section, p.name as parent, m.name
    from equity.metric m left join equity.metric p on p.metric_id = m.parent_metric_id
    where m.source = 'screener' and m.section in ('profit-loss', 'quarters', 'balance-sheet', 'cash-flow', 'ratios')
    """,
    sources=("equity.metric",),
    doc="Statement line catalogue, used to map canonical names to metric ids.",
)
AGENT_BASIS = NamedQuery(
    "agent_basis",
    """
    select f.company_id, f.basis, f.period_type, max(f.period_end) as last_end,
           count(*) filter (where f.period_type = 'A' and f.period_end > %(a_since)s
                               or f.period_type = 'Q' and f.period_end > %(q_since)s) as n
    from equity.financial_fact f
    where f.metric_id = any(%(profit_ids)s) and f.period_type in ('A', 'Q')
    group by 1, 2, 3
    """,
    sources=("equity.financial_fact",),
    doc="How many recent years and quarters each basis covers, to choose consolidated or standalone per company.",
)
AGENT_FACTS = NamedQuery(
    "agent_facts",
    """
    select f.company_id, f.metric_id, f.period_type, f.period_end, f.value::float8 as value
    from unnest(%(ids)s::int[], %(basis_a)s::text[], %(basis_q)s::text[]) b(company_id, ba, bq)
    join equity.financial_fact f on f.company_id = b.company_id and f.metric_id = any(%(metrics)s)
      and f.value is not null
      and ((f.period_type in ('A', 'H') and f.basis = b.ba and f.period_end >= %(a_since)s)
           or (f.period_type = 'Q' and f.basis = b.bq and f.period_end >= %(q_since)s))
    """,
    sources=("equity.financial_fact",),
    doc="Statement lines on one basis per company. 'H' rows carry interim balance sheets.",
)

AGENT_VALUATION = NamedQuery(
    "agent_valuation",
    "select company_id, basis, obs_date, pe::float8 as pe, pbv::float8 as pb, ev_multiple::float8 as ev"
    " from equity.valuation_history where company_id = any(%(ids)s) and obs_date >= %(since)s"
    " order by company_id, basis, obs_date",
    sources=("equity.valuation_history",),
    doc="Weekly multiples since a date, on both bases (about 260 rows per company and basis for five years).",
)

AGENT_SHAREHOLDING = NamedQuery(
    "agent_shareholding",
    "select company_id, category, period_end, value::float8 from equity.shareholding"
    " where company_id = any(%(ids)s) and frequency = 'Q' and period_end >= %(since)s",
    sources=("equity.shareholding",),
    doc="Quarterly holding pattern by category.",
)

AGENT_ACTIONS = NamedQuery(
    "agent_actions",
    "select distinct on (company_id, action_type, ex_date) company_id, action_type, ex_date, value::float8, detail"
    " from equity.corporate_action where company_id = any(%(ids)s) and ex_date >= %(since)s"
    " order by company_id, action_type, ex_date desc, source",
    sources=("equity.corporate_action",),
    doc="Dividends, splits and bonuses since a date.",
)

AGENT_EVENTS = NamedQuery(
    "agent_events",
    "select company_id, event_date, eps_reported::float8 from equity.earnings_event"
    " where company_id = any(%(ids)s) and event_date >= %(since)s order by event_date",
    sources=("equity.earnings_event",),
    doc="Result dates around today (past ones carry a reported EPS).",
)

AGENT_ANNOUNCEMENTS = NamedQuery(
    "agent_announcements",
    "select company_id, title, period_label, url, source from equity.document_link"
    " where doc_type = 'announcement' and company_id = any(%(ids)s) and period_label >= %(since)s"
    " order by period_label desc",
    sources=("equity.document_link",),
    doc="Exchange announcement headlines; period_label is the ISO announcement date. 30k rows in all.",
)

AGENT_DOCUMENTS = NamedQuery(
    "agent_documents",
    "select company_id, doc_type, period_label, fiscal_year, doc_date, url, text_path, page_count, char_count,"
    " pdf_sha256 from equity.document where status = 'ok' and text_path is not null and company_id = any(%(ids)s)",
    sources=("equity.document",),
    doc="Documents with extracted text on disk.",
)

AGENT_RATINGS = NamedQuery(
    "agent_ratings",
    "select company_id, agency, instrument, rating, outlook, action, date, url from equity.credit_rating"
    " where company_id = any(%(ids)s) and rating is not null order by date desc nulls last",
    sources=("equity.credit_rating",),
    doc="Parsed credit-rating rationales (few companies so far).",
)

AGENT_DEALS = NamedQuery(
    "agent_deals",
    "select symbol, date, client, side, qty, price::float8, kind from equity.bulk_block_deal"
    " where symbol = any(%(symbols)s) and date >= %(since)s order by date desc",
    sources=("equity.bulk_block_deal",),
    doc="Bulk and block deals since a date.",
)

AGENT_NEWS = NamedQuery(
    "agent_news",
    "select company_id, title, seendate, domain, url from equity.news_article"
    " where company_id = any(%(ids)s) order by seendate desc",
    sources=("equity.news_article",),
    doc="News articles (12 rows in the whole lake on 2026-12-29: effectively no feed).",
)

AGENT_GAPS = NamedQuery(
    "agent_gaps",
    "select company_id, dataset, expected, present, explained, open from equity.completeness"
    " where company_id = any(%(ids)s) and open > 0",
    sources=("equity.completeness",),
    doc="Datasets with items still missing, from the scraper's completeness ledger.",
)

AGENT_INDEX = NamedQuery(
    "agent_index",
    "select code, date, value::float8 from macro.series_daily where code = any(%(codes)s) and date >= %(since)s"
    " order by code, date",
    sources=("macro.series_daily",),
    doc="Benchmark index closes since a date.",
)

# The model's own published output (schema ideation), read on the same read-only path.
AGENT_PREDICT_RUN = NamedQuery(
    "agent_predict_run",
    "select run_id, as_of, snap_id, stats from ideation.run where kind = 'predict' and status = 'ok'"
    " order by run_id desc limit 1",
    sources=("ideation.run",),
    doc="The latest finished predict run and its calibration.",
)

AGENT_PREDICTIONS = NamedQuery(
    "agent_predictions",
    "select company_id, horizon, rank_pct::float8, alpha::float8, lo::float8, hi::float8, ood, contrib"
    " from ideation.prediction where run_id = %(run_id)s and company_id = any(%(ids)s)",
    sources=("ideation.prediction",),
    doc="Model rows for some companies in one predict run.",
)

AGENT_IDEAS = NamedQuery(
    "agent_ideas",
    "select company_id, symbol, horizon, side, rank, conviction, exp_ret_lo::float8, exp_ret_mid::float8,"
    " exp_ret_hi::float8, thesis, risks, invalidation, sector_ctx, flags, continuity, as_of, run_id"
    " from ideation.v_latest_ideas order by horizon, side, rank",
    sources=("ideation.v_latest_ideas",),
    doc="The latest long ideas and avoid list, both horizons. < 100 rows.",
)

AGENT_MODEL_EVIDENCE = NamedQuery(
    "agent_model_evidence",
    "select config_json->>'id' as trial, ic_series::text as ic, (config_json->'counted_tests')::text as years,"
    " config_json->'counted_oos'->>'start' as lo, config_json->'counted_oos'->>'end' as hi"
    " from ideation.experiment_trial where config_json->>'id' = any(%(trials)s)",
    sources=("ideation.experiment_trial",),
    doc="Out-of-sample rank correlations of the shipped trials per test date, and which dates count.",
)

AGENT_MODEL_STATUS = NamedQuery(
    "agent_model_status",
    "select status, count(*) from ideation.model group by status",
    sources=("ideation.model",),
    doc="How many trials exist and how many were promoted.",
)

AGENT_ROTATION = NamedQuery(
    "agent_rotation",
    "select group_code, rs_ratio::float8, rs_mom::float8, quadrant, n_members, as_of from ideation.sector_rotation"
    " where group_type = 'industry_group' and as_of = (select max(as_of) from ideation.sector_rotation)"
    " order by rs_ratio desc",
    sources=("ideation.sector_rotation",),
    doc="Latest relative-rotation table by industry group.",
)

AGENT_PORTFOLIOS = NamedQuery(
    "agent_portfolios",
    "select distinct on (p.profile, p.capital_inr) p.portfolio_id, p.as_of, p.profile, p.capital_inr::float8, p.metrics"
    " from ideation.portfolio p join ideation.run r on r.run_id = p.run_id where r.status = 'ok'"
    " order by p.profile, p.capital_inr, p.portfolio_id desc",
    sources=("ideation.portfolio", "ideation.run"),
    doc="Latest model portfolio per capital tier.",
)

AGENT_PORTFOLIO_WEIGHTS = NamedQuery(
    "agent_portfolio_weights",
    "select portfolio_id, symbol, w::float8, action from ideation.portfolio_weight"
    " where portfolio_id = any(%(ids)s) and w > 0 order by portfolio_id, w desc",
    sources=("ideation.portfolio_weight",),
    doc="Weights of some portfolios.",
)

# market section
MARKET_REGIME = NamedQuery(
    "market_regime",
    "select as_of, run_id, metrics::text as metrics, labels::text as labels from ideation.regime_snapshot"
    " where as_of <= %(as_of)s order by as_of desc, run_id desc limit 50",
    sources=("ideation.regime_snapshot",),
    doc="Stored market regime rows up to a date, newest first.",
)

MARKET_ROTATION = NamedQuery(
    "market_rotation",
    "select group_code, rs_ratio::float8, rs_mom::float8, quadrant, n_members, as_of, run_id"
    " from ideation.sector_rotation where group_type = 'industry_group' and as_of ="
    " (select max(as_of) from ideation.sector_rotation where group_type = 'industry_group' and as_of <= %(as_of)s)",
    sources=("ideation.sector_rotation",),
    doc="Relative rotation by industry group at the latest stored date up to a date.",
)

MARKET_FPI_DAILY = NamedQuery(
    "market_fpi_daily",
    "select date, route, net_inr_cr::float8 as net_cr from macro.fpi_flow_daily"
    " where category = 'Equity' and date >= %(since)s and date <= %(as_of)s order by date, route",
    sources=("macro.fpi_flow_daily",),
    doc="Daily foreign equity flows by route; the route 'Sub-total' is the sum of the others.",
)

MARKET_FPI_SECTOR = NamedQuery(
    "market_fpi_sector",
    "select report_date, sector, measure, inr_cr::float8 from macro.fpi_sector_fortnightly"
    " where route = 'Equity' and measure in ('net_curr', 'net_prev') and report_date >= %(since)s"
    " and report_date <= %(as_of)s",
    sources=("macro.fpi_sector_fortnightly",),
    doc="Fortnightly foreign equity flows by sector.",
)

MARKET_MONTHLY = NamedQuery(
    "market_monthly",
    "select code, period, value::float8 from macro.series_monthly where code = any(%(codes)s)"
    " and period >= %(since)s and period <= %(as_of)s order by code, period",
    sources=("macro.series_monthly",),
    doc="Monthly macro series since a date.",
)

MARKET_EARNINGS = NamedQuery(
    "market_earnings",
    "select company_id, event_date from equity.earnings_event where event_date > %(as_of)s",
    sources=("equity.earnings_event",),
    doc="Vendor result dates after a date (estimates).",
)

MARKET_DIVIDENDS = NamedQuery(
    "market_dividends",
    "select company_id, ex_date, value::float8 from equity.corporate_action"
    " where action_type = 'dividend' and ex_date > %(as_of)s and ex_date <= %(until)s",
    sources=("equity.corporate_action",),
    doc="Dividends going ex in a window.",
)

AGENT_FUND_HOLDERS = NamedQuery(
    "agent_fund_holders",
    "select s.company_id, s.period_end, x.name, s.pct::float8 as pct from equity.shareholding_holder s"
    " join equity.holder x using (holder_id)"
    " where s.category = 'dii' and s.frequency = 'Q' and s.period_end >= %(since)s and s.pct > 0",
    sources=("equity.shareholding_holder", "equity.holder"),
    doc="Domestic institutions with 1% or more, by quarter; agents/funds.py tells mutual fund schemes from the rest.",
)

# analyst estimates, insiders, named holders, fund portfolios, futures and options (agents/positioning.py)
AGENT_ESTIMATES = NamedQuery(
    "agent_estimates",
    """
    with newest as (
      select i.company_id, x.d0 from unnest(%(ids)s::int[]) i(company_id) cross join lateral (
        select max(e.as_of) as d0 from equity.analyst_estimate e where e.company_id = i.company_id
          and e.estimate_type = 'eps' and e.field = 'avg' and e.as_of between %(since)s and %(today)s) x
      where x.d0 is not null),
    days as (
      select company_id, d0 as as_of, 0 as ago from newest
      union all
      select n.company_id, x.as_of, t.ago from newest n cross join (values (30), (60)) t(ago) cross join lateral (
        select e.as_of from equity.analyst_estimate e where e.company_id = n.company_id and e.estimate_type = 'eps'
          and e.period = '0y' and e.field = 'avg' and e.as_of between n.d0 - t.ago - 12 and n.d0 - t.ago + 12
        order by abs(e.as_of - (n.d0 - t.ago)) limit 1) x)
    select e.company_id, d.ago, e.as_of, e.estimate_type, e.period, e.field, e.value::float8 as value
    from days d join equity.analyst_estimate e on e.company_id = d.company_id and e.as_of = d.as_of
    where e.estimate_type in ('eps', 'eps_trend', 'eps_revisions', 'recommendation', 'price_target')
      and (d.ago = 0 or e.estimate_type = 'eps') and e.period in ('0y', '+1y', 'current', '0m', '-1m', '-2m', '-3m')
    """,
    sources=("equity.analyst_estimate",),
    doc="Newest analyst snapshot per company up to a day, and the EPS rows of the snapshots nearest 30 and 60 days"
    " before it (within 12 days). Primary-key range reads; about 120 rows per company.",
)

AGENT_INSIDERS = NamedQuery(
    "agent_insiders",
    """
    select i.company_id, i.start_date, i.insider, i.position, i.text, i.shares::float8 as shares,
      i.value::float8 as value, p.close::float8 as close, v.volume::float8 as volume
    from equity.insider_transaction i join equity.company c on c.company_id = i.company_id
    left join lateral (select b.close from equity.nse_bhav_full b where b.symbol = c.nse_symbol
      and b.series in ('EQ', 'BE') and b.date between i.start_date - 10 and i.start_date
      order by b.date desc limit 1) p on true
    left join lateral (select sum(b.ttl_trd_qnty) as volume from equity.nse_bhav_full b where b.symbol = c.nse_symbol
      and b.series in ('EQ', 'BE') and b.date between i.start_date - 7 and i.start_date + 14) v on true
    where i.company_id = any(%(ids)s) and i.start_date between %(since)s and %(until)s
    order by i.company_id, i.start_date desc, i.insider, i.shares
    """,
    sources=("equity.insider_transaction", "equity.company", "equity.nse_bhav_full"),
    doc="Reported insider transactions with the raw NSE close of the day and the volume around it.",
    arrow_types={"insider": pa.string(), "position": pa.string(), "text": pa.string()},
)

AGENT_HOLDERS = NamedQuery(
    "agent_holders",
    "select s.company_id, s.category, s.holder_id, h.name, s.period_end, s.pct::float8 as pct"
    " from equity.shareholding_holder s join equity.holder h on h.holder_id = s.holder_id"
    " where s.company_id = any(%(ids)s) and s.frequency = 'Q' and s.period_end between %(since)s and %(until)s"
    " order by s.company_id, s.period_end, s.holder_id, s.category",
    sources=("equity.shareholding_holder", "equity.holder"),
    doc="Named holders in recent filings (primary key starts with company_id).",
)

AGENT_FUNDS = NamedQuery(
    "agent_funds",
    "select company_id, month, amc, scheme, qty::float8 as qty, market_value::float8 as value"
    " from equity.mf_holding where company_id = any(%(ids)s) and month between %(since)s and %(until)s",
    sources=("equity.mf_holding",),
    doc="Equity positions in the collected fund portfolios (a few hundred company rows in all).",
    arrow_types={"amc": pa.string(), "scheme": pa.string()},
)

AGENT_FUND_HOUSES = NamedQuery(
    "agent_fund_houses",
    "select distinct amc from equity.mf_holding order by 1",
    sources=("equity.mf_holding",),
    doc="Fund houses whose portfolios are collected. Small table.",
)

AGENT_FUTURES = NamedQuery(
    "agent_futures",
    "select symbol, date, instrument, expiry, option_type, oi::float8 as oi, close::float8 as close"
    " from equity.fo_bhav where symbol = any(%(symbols)s) and date between %(since)s and %(until)s"
    " and instrument in ('STF', 'STO') order by symbol, date, instrument, expiry, option_type",
    sources=("equity.fo_bhav",),
    doc="Stock futures, and option totals per expiry, of recent weeks (index symbol, date; ~270 rows per symbol).",
    arrow_types={"option_type": pa.string()},
)

AGENT_SPOT = NamedQuery(
    "agent_spot",
    "select symbol, date, close::float8 as close from equity.nse_bhav_full"
    " where symbol = any(%(symbols)s) and series in ('EQ', 'BE') and date between %(since)s and %(until)s",
    sources=("equity.nse_bhav_full",),
    doc="Raw closes of recent weeks, to set beside futures prices.",
)
