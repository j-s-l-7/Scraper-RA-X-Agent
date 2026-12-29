-- 070: the track record of the weekly recommendations. ideation.recommendation is append-only (what was said and when);
-- ideation.recommendation_mark holds the scores, recomputed from prices and upserted. Idempotent.
create table if not exists ideation.recommendation (
  rec_id      bigint generated always as identity primary key,
  as_of       date not null,
  issued_at   timestamptz not null,           -- the moment the recommendation existed
  horizon     text not null check (horizon in ('1Y', '3M')),
  company_id  int not null,
  symbol      text not null,
  security_id bigint,
  action      text not null check (action in ('NEW', 'HOLD', 'EXIT', 'WATCH', 'REJECT', 'AVOID')),
  side        text not null check (side in ('long', 'avoid')),
  conviction  text,
  weight      real,                           -- target weight in the model book
  reasons     jsonb not null default '[]',    -- list of plain sentences
  levels      jsonb not null default '{}',    -- for example the stop price
  source      text not null check (source in ('weekly', 'seed')),
  run_id      bigint references ideation.run,
  recorded_at timestamptz not null default now(), -- when the row was written; later than issued_at for a backfill
  unique (as_of, horizon, company_id, source)
);

create table if not exists ideation.recommendation_mark (
  rec_id        bigint not null references ideation.recommendation,
  mark_date     date not null,                -- last price session used for this computation
  entry_date    date,
  entry_price   double precision,             -- raw close on the entry date
  exit_date     date,
  ret_pct       double precision,             -- adjusted return since entry (splits, bonuses, dividends)
  bench_ret_pct double precision,
  excess_pct    double precision,
  net_ret_pct   double precision,             -- after the retail round-trip cost; null for avoid calls
  status        text not null check (status in ('pending', 'open', 'closed', 'expired')),
  flags         text[] not null default '{}',
  fixed_age     jsonb not null default '{}',  -- {"21": {ret, bench, excess}, ...}, whether or not exited
  primary key (rec_id, mark_date)
);

create or replace function ideation.recommendation_append_only() returns trigger language plpgsql as $$
begin
  raise exception 'ideation.recommendation is append-only: % refused', tg_op;
end $$;

create or replace trigger recommendation_no_change before update or delete on ideation.recommendation
  for each row execute function ideation.recommendation_append_only();

create or replace trigger recommendation_no_truncate before truncate on ideation.recommendation
  for each statement execute function ideation.recommendation_append_only();
