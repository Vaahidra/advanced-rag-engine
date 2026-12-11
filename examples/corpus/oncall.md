# On-call and Incident Response

Every product team runs a weekly on-call rotation. The primary on-call engineer carries the pager; a secondary engineer is the escalation backup.

## Paging and escalation

Alerts are routed through the paging system. The primary must acknowledge a page within 5 minutes. If a page is not acknowledged within 10 minutes it escalates to the secondary, then to the engineering manager.

## Severity levels

- **SEV1**: customer-facing outage or data loss. Declare an incident immediately and open the incident channel.
- **SEV2**: degraded service with a workaround. Fix within one business day.
- **SEV3**: minor issue with no customer impact. Track it as a normal ticket.

## Incident roles

During a SEV1 the incident commander coordinates the response, a communications lead posts status page updates every 30 minutes, and subject-matter experts work on mitigation. Mitigate first, find the root cause later.

## Postmortems

Every SEV1 and SEV2 gets a blameless postmortem within five business days. The document covers the timeline, the impact, the contributing factors and the follow-up actions with owners.

## Compensation

Engineers receive a flat on-call stipend per week of rotation, plus time off in lieu when they are paged outside working hours.
