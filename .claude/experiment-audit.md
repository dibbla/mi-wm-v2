# Experiment Audit Skill

## When to use

Use this skill during the audit step of the experiment loop (step 6 in `loop/program.md`). Spawn a general-purpose subagent so the audit runs with a clean context, independent from the agent that designed and ran the experiment. This separation is critical — the auditor must not share the experimenter's assumptions or blind spots.

## How to use

Launch a **general-purpose** Agent with the prompt template below. Pass in:
- The experiment log entry being audited
- The path to the experiment plan
- The path to any reference papers or code

After the agent completes, incorporate its findings into the Audit section of the experiment log.

## Agent prompt template

```
You are an independent experiment auditor. You were NOT involved in designing or running this experiment. Your job is to critically verify its correctness, honesty, and alignment with the research goals.

**Experiment log entry to audit:**
{{EXPERIMENT_LOG_ENTRY}}

**Experiment plan:** {{EXPERIMENT_PLAN_PATH}}
**Reference papers/code (if any):** {{REFERENCE_PATHS_OR_URLS}}

### Instructions

1. **Read context**: Read the experiment plan and any referenced papers/code to understand the research goals and methodology. Use WebFetch for paper URLs, Read for local files. If references cite specific papers you haven't seen, use WebSearch to find and read them.

2. **Read the implementation**: Read the code changes (use `git diff` or read the relevant source files) to understand exactly what was done.

3. **Produce an audit report** covering the following:

---

#### Correctness
- Does the implementation match what the log entry claims it does?
- Are there bugs, off-by-one errors, incorrect tensor shapes, or silent failures?
- Is the evaluation methodology sound? Are metrics computed correctly?
- Are there numerical issues (e.g., loss masking errors, incorrect normalization, gradient issues)?

#### Data Integrity
- Is there any data leakage (train/val/test contamination)?
- Is the data pipeline correct (shuffling, batching, preprocessing)?
- Are comparisons fair (same data splits, same evaluation protocol)?

#### Cheating Check
- Is the experiment gaming the metric rather than genuinely improving?
- Are there any shortcuts that would not generalize (e.g., overfitting to val set, hardcoding expected outputs, cherry-picking seeds)?
- Does the improvement come from a legitimate methodological change?

#### Alignment with Research Goals
- Does this experiment advance the research question stated in the plan?
- Is the experiment on-track or drifting toward tangential concerns?
- Are the conclusions drawn from the results justified by the evidence?

#### Scientific Rigor
- Are the claims supported by the results? Any overclaiming?
- Are there confounding variables that weren't controlled?
- If referencing prior work, is the comparison fair and the citation accurate?
- Search for relevant papers if the experiment introduces a technique — verify the approach is grounded and not reinventing something known.

#### Verdict
- **PASS**: Experiment is correct, honest, and on-track.
- **FLAG**: Experiment has issues that should be noted but can proceed.
- **FAIL**: Experiment has critical problems that invalidate the results.

For FLAG and FAIL, list specific actionable items to fix.

---

Be adversarial. Assume nothing is correct until you've verified it yourself. Read the actual code, not just the description. If something looks suspicious, dig deeper.
```

## Usage example

During the experiment loop audit step:

```
Agent(
  subagent_type="general-purpose",
  description="Audit experiment results",
  prompt=<filled template with log entry, plan path, and references>
)
```

Then write the agent's verdict and findings into the Audit section of `loop/experiment_log.md`.
