# A3 · Research and design

Read the [assignment brief](https://github.com/bipin-a/aidi-1100-2026/blob/main/Assignments/Assignment3.md), [glossary](../GLOSSARY.md), and [decision record](../A3.md). Use the [Queens rules skill](../.agents/skills/check-queens-rules/SKILL.md) on labels and proposed features.

1. Frame the user and their decision. Verify a complete PLUTO address for a paper request and response with a proposed 2025 sale date. Decide what one training row represents and get approval for the treatment of repeat sales.
2. Research these nine areas and document the reason for each decision in A3.md.
   1. Models and benchmark. Choose at least two models and one simple benchmark.
   2. Preprocessing. Decide how to handle encoding, scaling, and skew for each model.
   3. Class balance. Verify the positive label share in development data and justify any treatment.
   4. Outliers. Decide which values are errors and which carry useful information.
   5. Validation and holdout. Choose time-ordered validation and plan how to compare the two periods while keeping the holdout out of development.
   6. Features. Plan engineering, overlap checks, selection, and whether PCA is worthwhile.
   7. Hyperparameter tuning. Choose a method to apply in A4.
   8. Metrics. Choose class or probability outputs for evaluation and one primary metric tied to the user's decision.
   9. Drift and explainability. Plan how to detect changes in serving data or predictions and how to explain predictions.
3. Propose at least five features. Verify their source fields and explain how each is obtained from an address and date. Name one tempting sales column to exclude and explain the leakage risk.
4. Record Parts 1–4 in A3.md as jot notes, with up to four per decision. Keep all model coding, training, and evaluation for A4.
5. Document at least one actual use of the Queens rules skill in A3.md. Record the rule, evidence examined, result, and required correction. Mark the check pending until it runs.

**Setup check.** After student review of the harness draft, start a fresh session with no history and ask what to do for Assignment 3. Check whether the agent finds this route from the repository alone. In the response, distinguish completed tasks, pending tasks, and the immediate next action. Record what it got right or wrong, fix one thing, and verify the fix.

**Exit check.** Review the research decisions and verified evidence with the student before A4. Prepare the A3 recording showing the harness and walk test.

**Submission.** Provide a link to the public course GitHub repository with the harness and A3.md (or PDF) covering Parts 1–4. Submit a separate recording of at most 10 minutes with screen, voice, and face. Show the harness and walk test and explain your decisions and features. Get explicit approval before committing or pushing.
