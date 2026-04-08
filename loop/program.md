# Program

## Access and Resource

For set up the experiment environment and resources:
1. You should always use/create the independent conda environment `mi_wm_v2`. If there is special needs for a new environment, you should name the new conda environment as `mi_wm_v2*`, hwere * mean different postfix
2. You can access all GPUs in this machine, try to maximize the efficiency by using GPUs in parallel for different tasks
3. For experiments with an expected GPU hour, you are always allowed for MORE GPU usage

In terms of saving/writing artifacts, all artfacts and checkpoints should be well organized in different subfolders in `loop`.

For references, you can refer to `reference/` for code and papers.

## Experiment Loop

### Logs of the Experiment
All experiment logs have to be store in `loop/experiment_log.md`, in the following format

```markdown
## Title
[Descriptions of the this part of the experiment]

### Implementation
Git tag: [Git commit tag]

[Changes of implementations for this part of the experiment]

### Results
[Description of the result, presented very cleanly]

### Audit
[Audit this part of the experiment using a separate independent agent, make sure the experiment is no cheating, and is on track to answer the research question]

### Mini Conclusion
[Conlude the findings in this experiments (including findings and implementation findings) briefly]
```

### Git Workflow

Each experiment runs on a dedicated branch. Before the loop begins, create or checkout the experiment branch (e.g. `experiment/<tag>`). The branch advances only on success.

- **Before each run**: commit all code changes with a short message describing the experiment idea. This gives you a clean revert point.
- **On success** (results are meaningful and on-track): keep the commit, the branch advances.
- **On failure** (results are broken, inconclusive, or the idea adds complexity without justifying it): `git reset --hard` to the previous good commit. The branch stays where it was.
- **On crash**: use your judgment. If it's a trivial fix (typo, missing import, shape mismatch), fix and re-run without reverting. If the idea is fundamentally broken (OOM on a reasonable size, numerical instability that can't be patched, fundamentally off-track), revert, log it, and move on.

This means the branch tip always represents the best-known working state. You can iterate freely knowing you can always get back.

### How to run the loop
You should follow the loop of the experiment:
1. Review the experiment log in `loop/experiment_log.md`, and the experiment plan `loop/experiment_plan.md`. Find the immediate next step for this experiment step. Extract a sub-experiment component if the single experiment is too complicated or require massive implementation change.
    Notice that this is a very critical step! You always scope a small enough section or subsection or even subsubsection for implementation and test. You should confirm with the human about the plan.
2. Implement the relevant code, prepare the relevant data, and make sure compute resources are ready.
3. Git commit the changes before running.
4. Run the experiment with logging, and fix any relevant implementation error.
5. If the run is excessive long (over 10 hours), abort it as critical and flag it to be investigate in the experiment log.
6. Summarize the experiment results in `loop/experiment_log.md` and invoke the audit agent to audit for the correctness, cheating and off-the-track issue.
7. Based on audit and results, decide: **keep** the commit (branch advances) or **revert** (`git reset --hard` to previous good commit).
8. Proceed with next step. Compact your conversation once the current experiment section is well logged and finished. This reduce context pollution.