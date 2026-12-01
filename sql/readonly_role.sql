-- Least-privilege role for the LLM-facing tool (get_ticket_history).
-- It can only SELECT, so even a bug or prompt injection cannot change data.
-- Replace the password before running.

DO $$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'triage_reader') THEN
    CREATE ROLE triage_reader LOGIN PASSWORD 'change-me';
  END IF;
END $$;

GRANT CONNECT ON DATABASE support TO triage_reader;
GRANT USAGE ON SCHEMA public TO triage_reader;
GRANT SELECT ON customers, tickets TO triage_reader;
ALTER ROLE triage_reader SET default_transaction_read_only = on;
