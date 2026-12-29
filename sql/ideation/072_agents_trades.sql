-- 072: daily decisions, one persistent agent per security with the history of its view, and trades. Idempotent.
alter table ideation.recommendation drop constraint if exists recommendation_source_check;
alter table ideation.recommendation add constraint recommendation_source_check check (source in ('weekly', 'seed', 'daily'));
alter table ideation.recommendation drop constraint if exists recommendation_action_check;
alter table ideation.recommendation add constraint recommendation_action_check
  check (action in ('NEW', 'ADD', 'HOLD', 'TRIM', 'EXIT', 'WATCH', 'REJECT', 'AVOID'));

create table if not exists ideation.agent (
  agent_id    text primary key,               -- 'IND:2287' or 'USA:AAPL'
  tier        text not null check (tier in ('full', 'price')),
  company_id  int,                            -- set for the full tier
  symbol      text not null,
  name        text not null,
  country     text not null,
  stance      text not null,
  reason      text not null default '',
  thesis      jsonb not null default '{}',    -- full tier: verdict, score, for, against, what would break it
  state       jsonb not null default '{}',    -- the figures of the last look
  looked_on   date not null,                  -- every agent, every run
  woke_on     date,                           -- the last time its whole page was rebuilt
  active      boolean not null default true
);
create index if not exists agent_company on ideation.agent (company_id);

-- one row each time an agent's stance or verdict changes, with the reason
create table if not exists ideation.agent_view (
  agent_id  text not null references ideation.agent,
  day       date not null,
  stance    text not null,
  verdict   text,
  reason    text not null default '',
  thesis    jsonb not null default '{}',
  primary key (agent_id, day)
);

create table if not exists ideation.agent_event (
  event_id  bigint generated always as identity primary key,
  agent_id  text not null references ideation.agent,
  day       date not null,
  kind      text not null,
  text      text not null,
  url       text not null default '',
  unique (agent_id, day, kind, text)
);
create index if not exists agent_event_day on ideation.agent_event (day);

-- purchases and sales. book 'model' is the paper book of the daily decisions and is append-only; book 'own' holds what
-- the owner types in, and can be corrected. Positions, cost and profit are always derived from these rows.
create table if not exists ideation.trade (
  trade_id   bigint generated always as identity primary key,
  book       text not null check (book in ('model', 'own')),
  company_id int not null,
  symbol     text not null,
  day        date not null,
  side       text not null check (side in ('buy', 'sell')),
  shares     int not null check (shares > 0),
  price      double precision not null check (price > 0),     -- rupees a share on that day, as traded
  charges    double precision not null check (charges >= 0),  -- taxes, exchange fees, stamp, depository charge
  rec_id     bigint references ideation.recommendation,
  created_at timestamptz not null default now()
);
create unique index if not exists trade_once on ideation.trade (rec_id) where rec_id is not null;
create index if not exists trade_book on ideation.trade (book, company_id, day);

create or replace function ideation.trade_append_only() returns trigger language plpgsql as $$
begin
  if old.book = 'model' then
    raise exception 'the model book is append-only: % refused', tg_op;
  end if;
  return case when tg_op = 'DELETE' then old else new end;
end $$;
create or replace trigger trade_no_change before update or delete on ideation.trade
  for each row execute function ideation.trade_append_only();
