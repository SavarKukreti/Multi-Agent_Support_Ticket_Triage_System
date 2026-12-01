"""Demo customers and past tickets (fictional)."""

CUSTOMERS = [
    ("C101", "Asha Verma", "pro"),
    ("C102", "Rohan Mehta", "basic"),
    ("C103", "Northwind Traders", "business"),
    ("C104", "Meera Iyer", "basic"),
    ("C105", "Blue Lotus Cafe", "business"),
]

# (customer_id, subject, body, category, priority, status, created_at)
HISTORY_TICKETS = [
    ("C101", "Charged twice", "I see two charges for October.", "billing", "high", "resolved", "2026-10-03T09:12:00"),
    ("C101", "Invoice address", "Please put my company name on invoices.", "billing", "low", "resolved", "2026-10-20T14:05:00"),
    ("C101", "Export crash", "App crashes on PDF export.", "technical", "high", "resolved", "2026-11-11T08:40:00"),
    ("C102", "Parcel late", "Tracking stuck for 5 days.", "shipping", "medium", "resolved", "2026-09-28T17:30:00"),
    ("C102", "Parcel late again", "Second order also stuck in transit.", "shipping", "high", "resolved", "2026-11-02T10:10:00"),
    ("C102", "Wrong size", "Received size M instead of L.", "shipping", "medium", "resolved", "2026-11-18T12:00:00"),
    ("C103", "API 500s", "Webhook endpoint returns 500 since this morning.", "technical", "urgent", "resolved", "2026-10-14T06:55:00"),
    ("C103", "Add seats", "We need 10 more seats on our plan.", "billing", "medium", "resolved", "2026-11-05T11:20:00"),
    ("C103", "SSO setup", "How do we enable SAML SSO?", "account", "medium", "resolved", "2026-11-22T15:45:00"),
    ("C104", "Locked out", "Too many attempts, account locked.", "account", "high", "resolved", "2026-10-30T19:00:00"),
    ("C104", "2FA phone lost", "Lost my phone with the authenticator.", "account", "high", "resolved", "2026-11-25T21:15:00"),
    ("C105", "Feature idea", "Would love a dark mode.", "other", "low", "resolved", "2026-10-08T13:00:00"),
    ("C105", "Refund request", "Cancelled within 14 days, want refund.", "billing", "medium", "resolved", "2026-11-09T09:30:00"),
]
