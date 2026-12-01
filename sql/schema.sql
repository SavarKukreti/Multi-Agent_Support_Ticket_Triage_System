-- PostgreSQL schema for the support database.
-- Run as an admin user: psql "$DATABASE_URL" -f sql/schema.sql

CREATE TABLE IF NOT EXISTS customers (
  customer_id TEXT PRIMARY KEY,
  name        TEXT NOT NULL,
  plan        TEXT,
  created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS tickets (
  ticket_id   SERIAL PRIMARY KEY,
  customer_id TEXT NOT NULL REFERENCES customers(customer_id),
  subject     TEXT,
  body        TEXT NOT NULL,
  category    TEXT CHECK (category IN ('billing','technical','account','shipping','other')),
  priority    TEXT CHECK (priority IN ('low','medium','high','urgent')),
  status      TEXT NOT NULL DEFAULT 'open'
              CHECK (status IN ('open','needs_review','resolved','manual_queue')),
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Matches get_ticket_history exactly: filter by customer, newest first, LIMIT 5.
CREATE INDEX IF NOT EXISTS idx_tickets_customer_time ON tickets (customer_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets (status);

-- Replies are written only by send_reply, after a human approved them.
CREATE TABLE IF NOT EXISTS replies (
  reply_id      SERIAL PRIMARY KEY,
  ticket_id     INTEGER NOT NULL REFERENCES tickets(ticket_id),
  body          TEXT NOT NULL,
  cited_article TEXT,
  reviewer_note TEXT,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_replies_ticket ON replies (ticket_id);
