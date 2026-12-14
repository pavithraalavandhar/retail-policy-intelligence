# Prompting Techniques — Retail Policy Intelligence and Decision Support System

## 1. Prompting techniques used

| Component | Prompting techniques used |
|---|---|
| Intent Classification | Role-Based, Few-Shot, Constraint-Based, Structured Output |
| Retrieval and Answer Generation | Role-Based, Grounded, Constraint-Based, Citation-Based, Structured Output |
| SQL Generation | Role-Based, Schema-Grounded, Constraint-Based |
| Quality Evaluation | Role-Based, Evidence-Based Evaluation, Criteria-Based, Structured Output |
| Compliance Validation | Role-Based, Evidence Checking, Constraint-Based, Structured Output |
| Reflection | Role-Based, Failure Analysis, Reflection and Replanning, Constraint-Based, Structured Output |
| Risk Assessment | Role-Based, Criteria-Based, Constraint-Based, Structured Output |
| Escalation Manager | Role-Based, Grounded, Constraint-Based, Structured Output |
| Response Composer | No LLM prompting — deterministic response composition and citation processing |

## 2. Why these techniques are used

| Prompting technique | Purpose in the project |
|---|---|
| Role-Based | Assigns a specific responsibility to each agent. |
| Few-Shot | Provides example questions and expected classifications to guide the LLM. |
| Constraint-Based | Defines what the agent can and cannot do. |
| Grounded | Restricts answers to retrieved policy evidence and database records. |
| Structured Output | Returns predefined fields using Pydantic models. |
| Evidence Checking | Verifies whether conclusions are supported by available evidence. |
| Criteria-Based | Provides explicit criteria for quality evaluation and risk assessment. |
| Citation-Based | Requires source references for factual claims. |
| Schema-Grounded | Generates SQL based on the available database schema. |
| Reflection and Replanning | Analyzes previous failures and generates a revised retrieval plan. |
