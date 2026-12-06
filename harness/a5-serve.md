# A5 · Prediction service

Read the [assignment brief](https://github.com/bipin-a/aidi-1100-2026/blob/main/Assignments/Assignment5.md), the [A3 feature design](../A3.md), and the A4 handoff. Before coding, write the spec in A5.md with intent, scope, exclusions, changes from A3, and exact responses for a valid request, unknown address, ambiguous address, and invalid date.

**Proposed scope for student review.** Accept a Queens street address with a house number and street name, including hyphenated house numbers as represented in the lookup data. Specify whether borough and ZIP qualifiers are accepted after checking the imported data. Exclude model retraining, cloud deployment, and user accounts. Confirm the supported formats and exclusions with the student in A5.md before implementation. The brief leaves these choices to the project.

1. Import PLUTO and any other approved inputs into clean storage. Define columns, types, and keys. Validate records before loading, log rejected records with reasons, and demonstrate one bad record. Explain the storage choice and what happens when sources change.
2. Normalize and look up addresses in the imported data. Handle zero, one, or several matches. Use the same feature module, model, and metadata from A4. Apply the [Queens rules skill](../.agents/skills/check-queens-rules/SKILL.md) to address cases and feature parity.
3. Extend the A2 FastAPI app with a Pydantic-validated address and sale date at `/predict`. Return the probability, class, and traceable metadata. Give clear status codes and messages for problem requests. Build and run the service with a Dockerfile and explain how it gets the model and imported data.

**Exit check.** Run automated tests for exact feature parity with the saved A4 example, valid and problem requests, bad-record rejection with a reason, and a repeated import without duplicates. Build and run the Docker image and call the endpoint. Record actual results and review them with the student.

**Report and submission.** Submit a public course GitHub repository link with the code, automated tests, and A5.md (or PDF) for the Part 1 spec in jot notes. Submit a separate recording of at most 8 minutes with screen, voice, and face. Run the import with a bad record, start the container, call the endpoint with a good and a problem address, and run the tests. Get explicit approval before committing or pushing.
