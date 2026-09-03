# Payment Gateway API — Developer FAQ & Documentation

## Getting Started

### How do I get API credentials?
Register for a merchant account through the developer portal. Once approved,
you'll receive a sandbox API key for testing and a separate production key
issued after your integration passes review. Never use production keys in
client-side code — they should only live on your server.

### What environments are available?
Two environments are provided: sandbox (for development and testing, uses
fake money) and production (live transactions). Each has its own base URL
and API key. Always test the full payment flow — including failures and
refunds — in sandbox before switching to production.

## Authentication

### How does authentication work?
Every API request must include an `Authorization: Bearer <API_KEY>` header.
Requests without a valid key return a 401 Unauthorized response. API keys
should be rotated periodically and stored in environment variables, never
committed to source control.

### What is HMAC signature verification used for?
Webhook payloads are signed with HMAC-SHA256 using your webhook secret.
Before trusting a webhook's contents, recompute the signature from the raw
request body and compare it to the `X-Signature` header. This prevents an
attacker from sending forged payment-confirmation events to your server.

## Making a Payment

### What is the basic payment flow?
1. Your server creates a payment intent via `POST /v1/payments`, specifying
   amount, currency, and a reference ID for your own records.
2. The API returns a checkout URL or embeddable widget token.
3. The customer completes payment on the hosted checkout page or widget.
4. The API sends a webhook to your server confirming success or failure.
5. Your server verifies the webhook signature and updates the order status.

### Why use webhooks instead of just checking payment status after redirect?
The customer's browser redirect after payment is not reliable — they might
close the tab, lose connection, or the redirect could be delayed. Webhooks
are the source of truth for whether a payment actually succeeded, since
they're sent directly server-to-server regardless of what the customer's
browser does.

### What currencies and payment methods are supported?
Bank transfer, mobile wallet, and card payments are supported depending on
region. Each payment method has different settlement times: card payments
typically settle in 1-2 business days, while wallet-to-wallet transfers can
settle instantly.

## Refunds & Disputes

### How do I issue a refund?
Send a `POST /v1/payments/{payment_id}/refund` request with either a full
or partial amount. Refunds can only be issued for payments in a "completed"
state, and partial refunds cannot exceed the remaining refundable balance
on that payment.

### What happens if a customer disputes a charge with their bank?
This is called a chargeback. The API sends a `dispute.created` webhook with
a response deadline. You should submit supporting evidence (proof of
delivery, service completion, etc.) before that deadline, since an
unanswered dispute is automatically resolved in the customer's favor.

## Rate Limits & Errors

### What are the API rate limits?
100 requests per minute per API key on production, 20 per minute on
sandbox. Exceeding this returns a 429 Too Many Requests response with a
`Retry-After` header indicating how long to wait.

### What do the common error codes mean?
`400` — malformed request, check required fields.
`401` — invalid or missing API key.
`402` — payment failed (insufficient funds, card declined, etc.).
`404` — the referenced payment ID doesn't exist.
`409` — the payment is not in a state that allows this action (e.g. trying
to refund a payment that already failed).
`429` — rate limit exceeded.

## KYC & Compliance

### What is KYC and why is it required?
Know Your Customer (KYC) verification confirms a merchant's or user's
identity before enabling high-value or high-frequency transactions. This is
a regulatory requirement for payment operators, not an optional feature —
accounts that haven't completed KYC typically have lower transaction limits
until verification is complete.

### How long does merchant verification take?
Standard verification typically takes 2-3 business days once all required
documents (business registration, ID, bank account proof) are submitted.
Incomplete submissions are the most common cause of delay.
