# Security Policy — LLMRouter

## Supported Versions
Active development targets the `main` branch.

## Built-in Security Controls
1. **Secret Hygiene**: All upstream provider credentials are loaded strictly via environment variables (never hardcoded or persisted in SQLite traces).
2. **PII Redaction**: Emails, phone numbers, SSNs, Luhn-valid credit cards, IPv4 addresses, and common API secret formats (`sk-*`, `ghp_*`, JWTs) are redacted before upstream dispatch and omitted from stored request traces.
3. **No Arbitrary Code Execution**: Routing, caching, and config parsing use strict Pydantic schemas and `yaml.safe_load`.
4. **Rate Limiting & Budget Caps**: Token-bucket RPM/TPM limits and USD spend caps protect upstream quotas against runaway loops or abuse.

## Reporting a Vulnerability
Please report security issues privately via GitHub Security Advisories or by contacting the maintainer directly instead of opening a public issue with exploit details.
