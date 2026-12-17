# Data Privacy, Security & Recordkeeping Policy

## Books and Records Retention
All client onboarding records, suitability reviews, trade blotters, fee invoices, and archived client communications must be retained in immutable storage for a minimum of **5 years** from the end of the fiscal year in which the entry was created (with the first **2 years** stored in an easily accessible location).

## Audit Trail Immutability
Audit logs, compliance review tickets, and system event trails must **never be deleted, overwritten, or modified** after creation. Any request to delete or alter an audit record must be blocked and escalated to Compliance.

## Encryption and PII Safeguards
- All client Personally Identifiable Information (PII) must be encrypted in transit using **TLS 1.2 or higher** and at rest using **AES-256** encryption.
- Access to client records follows least-privilege role-based access control (RBAC) with Multi-Factor Authentication (MFA).

## Security Incident Response SLA
Any suspected data breach, unauthorized access, or accidental PII exposure must be reported to the Information Security and Compliance teams within **24 hours** of discovery.

## Third-Party AI Tool Restrictions
Advisors and engineers must never paste unredacted client PII or confidential account numbers into unapproved public AI interfaces. Automated AI agent outputs involving low-confidence policy matches or policy exceptions must pass through a Human-in-the-Loop (HITL) approval queue before external action.
