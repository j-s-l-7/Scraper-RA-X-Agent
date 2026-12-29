-- 072: one persistent agent per security, what each noticed, and the owner's own purchases. Idempotent.
alter table ideation.recommendation drop constraint if exists recommendation_source_check;
alter table ideation.recommendation add constraint recommendation_source_check check (source in ('weekly', 'seed', 'daily'));

create table if not exists ideation.agent (
  agent_id    text primary key,               -- 'IND:2287' or 'USA:AAPL'
  tier        text not null check (tier in ('full', 'price')),
  company_id  int,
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

create table if not exists ideation.holding (
  holding_id   bigint generated always as identity primary key,
  company_id   int not null,
  symbol       text not null,
  bought_on    date not null,
  shares       int not null check (shares > 0),
  price        double precision not null check (price > 0),     -- rupees a share, as paid
  charges      double precision,                                -- null: estimated from config/costs.yaml
  sold_on      date,
  sold_price   double precision check (sold_price > 0),
  sold_charges double precision,
  created_at   timestamptz not null default now(),
  check (sold_on is null or (sold_on >= bought_on and sold_price is not null))
);
