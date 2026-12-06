# Queens real estate classification

Read [A3.md](A3.md) for progress and approved decisions, then open the route for the requested assignment. Use the [glossary](GLOSSARY.md) and the [Queens rules skill](.agents/skills/check-queens-rules/SKILL.md) to check labels, features, date boundaries, and address matching.

| Assignment | Route |
| --- | --- |
| A3 · Research and design | [A3 route](harness/a3-research.md) |
| A4 · Training pipeline and experiments | [A4 route](harness/a4-train.md) |
| A5 · Prediction service | [A5 route](harness/a5-serve.md) |

## Workspace and approval rules

These rules apply throughout A3, A4, and A5.

- Make all changes inside the current AIDI1100-Queens-Project folder only. Do not create, edit, delete, move, rename, or overwrite files outside it.
- Treat every other repository, including the original ICM template, as a read-only reference.
- Do not change computer settings, environment variables, or security settings.
- Ask for explicit student approval before major changes, important project decisions, deleting files, installing packages, or committing or pushing to GitHub.
- Do not bypass security or permission restrictions. If a change outside the workspace is required, stop and inform the student.

## Working through the assignments

- Work as one agent. Complete harness setup and its walk test before implementing the assignments. Work in order and get student review and approval before moving to the next assignment.
- Read the official assignment specification linked in the route before implementation. If requirements conflict or are unclear, ask the student for clarification before acting on the affected work.
- Restate the goal and explain important decisions briefly, in plain language suitable for a student learning the workflow. Record progress in A3.md and approved decisions and reasons in the relevant assignment report.
- Reuse existing context and verified work. Prefer verified Markdown versions of expensive inputs such as PDFs. Avoid unnecessary commits and use meaningful checkpoints when explicitly approved.
- Never invent data, results, references, or verification evidence. Identify reference values, proposals, and observations clearly. Report what was completed, what was verified and how, and what remains pending or failed.
- Keep A3 to research, design, and exploratory checks. Begin model implementation and training in A4.
- Use only inputs available by prediction time. Develop on January–June 2025. Fit preprocessing, feature selection, resampling, and models inside each training fold. Keep July–December 2025 out of model development and score it once after freezing the evaluation choices.
