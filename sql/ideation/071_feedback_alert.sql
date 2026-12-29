-- 071: feedback on answers, and price or measure alerts the user sets. Idempotent.
create table if not exists ideation.feedback (
  feedback_id bigint generated always as identity primary key,
  created_at  timestamptz not null default now(),
  session_id  text,
  question    text not null,
  rating      smallint not null check (rating in (-1, 1)),
  comment     text not null default ''
);

create table if not exists ideation.alert (
  alert_id   bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  company_id int not null,
  symbol     text not null,
  measure    text not null,                       -- a column of the research table, e.g. close, pe, ret_1m
  above      boolean not null,                    -- true: fires above the level; false: below it
  level      double precision not null,
  note       text not null default '',
  fired_at   timestamptz,                         -- first time it was found true
  fired_with double precision,
  unique (company_id, measure, above, level)
);
