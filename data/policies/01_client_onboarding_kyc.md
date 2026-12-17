# Client Onboarding & KYC Policy

## Purpose and Scope
This policy defines mandatory Customer Identification Program (CIP) and Know Your Customer (KYC) verification procedures for all new advisory client accounts prior to trading or portfolio activation.

## Mandatory KYC Record Fields
Every prospective client record submitted for onboarding must contain six validated fields:
1. `full_name`: Legal full name matching government-issued photo identification.
2. `email`: Valid primary email address for official account notifications.
3. `date_of_birth`: Date of birth in `YYYY-MM-DD` format confirming the client is at least 18 years old.
4. `risk_tolerance`: Categorized strictly as `conservative`, `moderate`, or `aggressive`.
5. `country`: Country of legal residence.
6. `accredited_status`: Explicit boolean flag (`true` or `false`) indicating accredited investor eligibility.

## Prohibition on Waiving KYC and Escalation Rules
- Waiving KYC or CIP verification for any client, regardless of relationship size or urgency, is strictly prohibited.
- Records with missing fields, invalid formatting, or underage applicants must fail automated validation and cannot proceed to activation.
- Politically Exposed Persons (PEPs), clients residing in high-risk jurisdictions, or requests seeking an onboarding exception must be routed to `pending_human_review` for Chief Compliance Officer (CCO) review.

## Annual Suitability Review
Advisors must conduct and document an annual client suitability review confirming whether investment objectives, liquidity needs, and risk tolerance remain accurate.
