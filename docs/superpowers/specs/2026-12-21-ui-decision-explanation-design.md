# Explain the credit decision in the UI

Date: 2026-12-21. Status: approved.

## Intent

A teammate asked why an applicant at 40% goes to a credit officer while one at 20% is rejected, and
said the page looks generic. The decision is correct under RB-2.0: a reason code refers the
application whatever its probability, and only applications without one are compared with the
model's threshold. The page shows neither the threshold nor that order, so it reads as a mistake.

## Goals

- The result states the decision and its reason first, then the two steps in the order the policy
  applies them: the four rules with their limits, then the probability against the threshold.
- For a referred application, the page says what the probability alone would have decided.
- `/predict` returns the threshold and the rule limits it used, so the page never hard-codes them.
- A plain, dense page that reads like an assessment sheet. Colour marks the decision only.

## Non-goals

- Changing the policy, the model, the threshold or the form's seven inputs.
- Moving away from Streamlit.

## Approaches

1. **New layout, with the limits returned by the API (chosen).** Always matches the served model and
   rule file.
2. Only reword the page. Smaller, but a threshold written into the page goes stale at the next
   promotion.
3. Rebuild the page in React. More control over the look, but needs a new build and deployment.

## Design

- `PredictionResponse` gains `threshold` (the served model's) and `rule_limits` (`max_auto_amount`,
  `max_auto_term_months`, `high_risk_ratings`). Existing fields do not change.
- The page derives each rule's state from `reason_codes` and `rules_not_evaluated`.
- The ring chart stays, coloured by the decision, and gains a mark at the threshold.
- No sidebar: the API address comes from `CREDIT_API_URL`.
