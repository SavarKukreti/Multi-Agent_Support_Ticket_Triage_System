# API and webhooks

API keys are created under Settings > Developers. Requests are limited to 600 per minute per key; over the limit you get error 429 and should retry with exponential backoff.

Webhooks retry failed deliveries 5 times over 24 hours. If your endpoint returns 5xx errors, deliveries are retried; after the last retry, events are kept for 7 days and can be replayed from the Developers page.

SAML single sign-on (SSO) is available on the Business plan under Settings > Security > SSO.
