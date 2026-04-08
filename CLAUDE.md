# Project Instructions

## Skills

- **PDF Paper Analysis**: When the user shares a research paper link (arXiv, PDF URL, or local PDF path) or asks to analyze a paper, read `.claude/pdf-paper-analysis.md` for the full prompt template and spawn a general-purpose subagent to do the analysis. This keeps the paper content out of the main context.
- **Experiment Audit**: During the audit step of the experiment loop, read `.claude/experiment-audit.md` for the full prompt template and spawn a general-purpose subagent to independently verify experiment correctness, check for cheating, and assess alignment with research goals. The auditor must run in a separate context from the experimenter.
