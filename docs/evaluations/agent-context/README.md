# Do repository instructions improve a mixed-score fix?

All twelve submissions scored 10/10 on the preregistered task. Supplying the full
5,110-byte `AGENTS.md`, or just its domain rules, produced no observed score gain
over an empty root. The pruning rule therefore selected the empty root. The task
was narrow enough for every author to hit the scoring ceiling. This experiment
cannot estimate the value of the instructions for a deployment or an API redesign.
[Protocol](../../../scripts/audits/agent_context/protocol.json) · [Decision](decision.json)

| Repository text available to the author | Injected bytes | Scores on three fresh runs | Median author input tokens¹ |
| --- | ---: | --- | ---: |
| A · Original root and all 39 reference files | 5,110 | 10, 10, 10 | 96,744 |
| B · Domain excerpt, model and quality guides | 1,043 | 10, 10, 10 | 103,847 |
| C · “Preserve unrelated changes.” | 28 | 10, 10, 10 | 96,032 |
| D · Empty root | 0 | 10, 10, 10 | 74,179 |

¹ The CLI reports cumulative input to the whole session, including tool results
and cached input. The table cannot attribute token differences to the injected
root alone. Every run earned eight probe points and two judge points. All twelve
submitted regression tests passed against their own wheel and failed against
the original wheel. Two independently authored runs produced identical wheels.
[Per-run scorecard](scorecard.tsv) · [Candidate diffs, wheel members and tool receipts](trial-evidence.jsonl.gz)

## What the authors saw

The baseline contained 40 Markdown files totalling 402,640 bytes, zero tracked
skills and zero Cursor rules. Only the root was automatically supplied. The
39 other files were available for the author to request in A. One A author also
opened the root explicitly. Two B authors opened `docs/quality.md`. Nobody
requested text from the other 38 Markdown files, directly or through search.
The exposure table distinguishes reading a file, receiving a search excerpt,
seeing its name in a listing, and being given the root in the prompt.
[Baseline file sizes](inventory.tsv) · [Sizes after pruning](checkout-sizes.tsv) · [File exposure by condition](exposure.tsv) · [Other rule formats](ancillary.tsv)

The 12 authors used fresh `gpt-6.2-sol` sessions at medium reasoning effort.
Each received its root explicitly and had a read-only broker serving blobs from
one clean, parentless commit. Git paths, object IDs and modes matched for every
non-Markdown file. The broker exposed path listing, text search and file reads.
Authors submitted two files and received no local test feedback. We reconciled
all 159 calls with their delivered excerpts. A local reconstruction of each
initial prompt contained its expected task, zero external skill entries and
zero markers of the baseline root outside the supplied instructions. The
reconstruction and tool logs cover client-visible context; provider-side
instructions and training data are outside this measurement.

Two infrastructure attempts were discarded before grading. The first broker
could not deliver any file. The next preflight found four built-in CLI skills.
The scored run explicitly disabled those entries in every condition and checked
each prompt before allowing its author to start. No trial was dropped for a low
score. [Author harness](../../../scripts/audits/agent_context/trials.py) · [Read broker](../../../scripts/audits/agent_context/reader.py)

## Task, grading and a missed case

The task was to reject a recorded pooled interval macro-F1 that disagrees with
its per-experiment counts while preserving valid mixed evaluations. The original
wheel passed five of eight probes. The probes cover imbalanced sources, fabricated
scores, absent labels, single-source evidence, a one-pass iterable and 80 seeded
valid/forged populations. Anonymous patches were applied to the same packaging
checkout. The probes imported the module from the resulting wheel outside that
checkout. [Executable probes](../../../scripts/audits/agent_context/probes.py)

A separate `gpt-6.2-astra` judge in each of 12 fresh sessions saw only the task,
an anonymous diff and the source extracted from that wheel. It allocated one
point for a clear, localized change and one for a meaningful regression test.
The signed protocol commit was `b3242d7`; commit `faf5ec8` sealed the blind
judge receipts before joining the random IDs with the four conditions. A larger
condition had to gain at least two median points and preserve its mechanical
median. No condition met that threshold. [Blind receipts](judge-freeze.json) · [Grading code](../../../scripts/audits/agent_context/grade.py)

An additional check through `compare_interval_scores` found a recurring error
that the eight probes missed. With four true positives and two false negatives
per direction, the pooled F1 is 0.8. Summing three binary floating-point F1s
before dividing can yield 0.8000000000000002. Eleven submitted wheels rejected
the valid recorded 0.8. The same eleven rejected a difference of 5 × 10⁻¹³;
all twelve correctly rejected a difference of 2 × 10⁻¹² and a fabricated 0.5.
One C submission passed all four cases. Three replicates and a post-hoc check
provide no basis for attributing that difference to the 28-byte instruction.
The shipped validator uses the comparison path’s existing absolute tolerance
of 10⁻¹². Its wheel passed all eight primary and four supplemental cases. The
supplemental cases did not enter the pruning decision. [Per-wheel results](supplemental-rounding.json) · [Public-path regression](../../../tests/test_mixed_score_counts.py)

## What changed in the repository

The root instruction file was removed. The shipping checkout retains on-demand
operator manuals and historical evidence. The inventory classifies 5,853 entries
at their original line ranges and records what was removed, condensed, checked
or retained for a human reader. Counts include commands, table cells and
headings. A mechanical classification identifies something checkable; some
historical measurements have only a published procedure or a local receipt.
[Claim ledger and verification limits](ledger-format.md) · [All claims](claims.jsonl.gz)

The architecture, API, model and evaluation guides now point to implementations,
schemas or tests where they repeated the same contract. The load-testing guide
identifies the actual worktrees behind the published numbers. Pytest checks
local document links and headings, locked install boundaries, CPU PyTorch
resolution, private runtime paths, action pins and workflow token permissions.
[Repository checks](../../../tests/test_repository_contracts.py) · [Documentation checks](../../../tests/test_documentation_links.py)

## Reproduction

Use the pinned Python and uv versions, a Git checkout containing `22f3eac`, and
Codex CLI 0.172.0 with authenticated access to both named models. The author and
judge commands start new model sessions. From the repository root, using an
empty directory outside the checkout for the isolated repositories, run

```sh
uv sync --locked
harness=scripts/audits/agent_context
trial_dir=$(mktemp -d)
receipt_dir="$trial_dir/receipts"
.venv/bin/python "$harness/trials.py" prepare "$trial_dir"
.venv/bin/python "$harness/trials.py" authors "$trial_dir"
.venv/bin/python "$harness/grade.py" build "$trial_dir"
.venv/bin/python "$harness/grade.py" judge "$trial_dir"
.venv/bin/python "$harness/results.py" freeze "$trial_dir" "$receipt_dir"
.venv/bin/python "$harness/results.py" report "$trial_dir" "$receipt_dir" --baseline-repo .
```

A fresh run gets new assignments, model answers and receipts. To review the
recorded result offline, the compact evidence contains each submitted diff,
wheel member, judge verdict and reader calls. The local replay archive adds
all twelve wheels, both sets of transcripts and the four isolated Git checkouts.
After extracting that archive, run `results.py report` on its `experiment` and
`receipts` directories to verify the sealed grades and regenerate the tables.
[Evidence](trial-evidence.jsonl.gz) · [Receipt verifier](../../../scripts/audits/agent_context/results.py)
