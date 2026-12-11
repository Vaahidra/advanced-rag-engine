# Code Review Guidelines

Code review keeps quality high and spreads knowledge across the team.

## Opening a pull request

Keep pull requests small: under 400 changed lines is the target. Write a description that explains why the change is needed, how it was tested and how to roll it back. Link the related ticket.

## Reviewing

Every pull request needs one approval from a code owner before it can be merged. Reviewers should respond within one business day. Focus on correctness, readability and tests rather than style; the linter and the formatter enforce style automatically.

Prefix optional suggestions with "nit:" so the author knows they are not blocking.

## Merging

The author merges their own pull request after approval, using squash merge so that `main` keeps a linear history. All CI checks must pass. Never force-push to `main`.

## Feature flags

Large features are merged behind a feature flag and switched on gradually. Remove the flag and the dead code within two sprints after full rollout.
