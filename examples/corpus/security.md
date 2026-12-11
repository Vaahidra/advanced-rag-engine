# Security Policy

Security is everyone's job. This policy covers accounts, secrets and data handling.

## Accounts and access

All employees must enable multi-factor authentication with a hardware security key. Access to production follows least privilege and is granted through short-lived credentials requested in the access portal. Access reviews happen every quarter.

## Secrets management

Never commit secrets, API keys or passwords to a repository. Store them in the central secrets vault and inject them at runtime as environment variables. The CI pipeline scans every commit for leaked credentials.

If a secret leaks, rotate it immediately, then report it in the security channel. Service credentials are rotated automatically every 90 days.

## Data classification

Data is classified as public, internal, confidential or restricted. Customer personal data is restricted: it must be encrypted at rest and in transit, and it may only be copied to approved systems.

## Reporting a vulnerability

Report suspected vulnerabilities or phishing emails to the security team through the security channel. Do not try to investigate a phishing link yourself.
