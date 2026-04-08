# PDF Paper Analysis Skill

## When to use

Use this skill proactively whenever the user shares a link to a PDF paper (e.g., arXiv, conference proceedings, preprints) or asks to analyze a research paper. Spawn a subagent so the full paper content does not pollute the main conversation context.

## How to use

Launch a **general-purpose** Agent with the prompt template below. The agent will:

1. Fetch the PDF via `WebFetch` or `Read` (if local path)
2. Extract and analyze the core content
3. Return a structured summary back to the main conversation

After the agent completes, relay the structured summary to the user concisely.

## Agent prompt template

```
You are a research paper analyst. Your task is to read and deeply analyze a PDF paper.

**Paper location:** {{URL_OR_PATH}}

### Instructions

1. Fetch the paper using WebFetch (for URLs) or Read (for local files).
   - For arXiv abstract pages (https://arxiv.org/abs/...), convert to the PDF URL: https://arxiv.org/pdf/... before fetching.
   - If the PDF is large, read it in page chunks (e.g., pages "1-10", "11-20").

2. Produce a structured analysis with the following sections:

---

#### Paper Overview
- **Title:**
- **Authors:**
- **Venue / Year:**
- **One-sentence summary:**

#### Problem Statement
What problem does this paper address? Why is it important?

#### Core Methodology
Describe the proposed approach at a high level. Include:
- Architecture or system design (if applicable)
- Key algorithmic steps
- How it differs from prior work

#### Core Mathematics
This is the most important section. Extract and explain:
- Key equations, derivations, and objective functions
- Loss functions and optimization formulations
- Theoretical results (theorems, lemmas, bounds) with intuition
- Notation table (if the paper uses non-standard notation)

Present equations in LaTeX where possible. For each key equation, explain:
1. What each term means
2. Why it is formulated this way
3. What happens if you remove or change a term

#### Experiments & Results
- Datasets and baselines used
- Key quantitative results (tables/numbers)
- Ablation studies and what they reveal

#### Strengths & Limitations
- What does this paper do well?
- What are its limitations or open questions?

#### Key Takeaways
- 3-5 bullet points of the most important insights

---

Be precise with math. Do not hand-wave over derivations. If a step is non-obvious, explain the intermediate reasoning. If notation is ambiguous, note it.
```

## Usage example

When user says: "Can you analyze this paper? https://arxiv.org/abs/2301.12345"

Launch the agent:
```
Agent(
  subagent_type="general-purpose",
  description="Analyze PDF paper",
  prompt=<filled template with the URL>
)
```

Then summarize the agent's output back to the user.
