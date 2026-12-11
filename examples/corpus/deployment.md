# Deployment Guide

Northwind Labs ships the web platform several times a day. This guide explains how a change travels from a merged pull request to production.

## Release pipeline

Every merge to `main` triggers the build pipeline. It runs the unit tests, builds an immutable container image tagged with the commit SHA and pushes it to the internal registry. The image is deployed automatically to the staging cluster.

Promotion to production is a manual step. The release captain clicks "promote" in the deploy dashboard once the staging smoke tests are green.

## Canary releases

Production rollouts start as a canary: the new version receives 5% of traffic for 15 minutes. The canary is promoted to 100% only if the error rate and p95 latency stay within the service level objectives. Otherwise the rollout halts automatically.

## Rollback

To roll back, open the deploy dashboard and redeploy the previous image tag. A rollback takes about two minutes and never requires a new build. Database migrations must be backward compatible for one release so that a rollback is always safe.

## Deploy freeze

There is a deploy freeze from Friday 16:00 to Monday 09:00 and during company holidays. Emergency fixes during a freeze need approval from the on-call engineering manager.
