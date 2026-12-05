# Reading the context audit ledger

The baseline is Git revision `22f3eacf1de1c69439c1b18e93ad14c308784e73`.
Its 40 Markdown files contain 402,640 bytes. The root `AGENTS.md` supplied
automatic repository instructions. The README and 38 guides were available
for readers to open. The inventory gives each file's Git blob ID, byte size,
line count, audience and claim counts. [Baseline inventory](inventory.tsv)

The ledger contains 5,853 entries. An entry classified as `restates` points
back to a declaration, procedure or source of record. A `mechanical` claim can
be checked against behavior, a test or a recorded measurement. A `judgment`
requires interpretation, such as deciding whether evidence from a synthetic
population supports deployment. The totals are 1,235 restatements, 4,241
mechanical entries and 377 judgments. [Claim ledger](claims.jsonl.gz)

Each line of the decompressed file is one JSON object. Use `file`, `start` and
`end` to locate the claim in the baseline. Both line numbers are inclusive.
`audience` records how the document was available. `action` records its
editorial treatment. Root instructions refer to the ablation selection rule. `evidence` lists code, tests, procedures or historical
artifacts. `notes` carries the detailed disposition and available table
context, test names, replacements, or verification results.

The root contributes 91 substantive instructions and statements. The 16
general guides contribute 2,319 records and the 23 scientific guides
contribute 3,443. Related conditions and lists can share a record, and
separate claims can share a source line. The science inventory indexes
headings and column labels individually. The other inventories keep these
as context. Use the rows to inspect claims. Counts across documents reflect
these different units of analysis.

For example, print the root judgments from the repository root with Python.

```sh
python3 - <<'PY'
import gzip
import json

with gzip.open("docs/evaluations/agent-context/claims.jsonl.gz", "rt", encoding="utf-8") as file:
    for line in file:
        row = json.loads(line)
        if row["file"] == "AGENTS.md" and row["class"] == "judgment":
            print(row["id"], row["start"], row["end"], row["claim"])
PY
```

The archive is UTF-8 JSON Lines with a final newline, sorted by baseline path
and starting line. Gzip uses level 9 and a zero timestamp. With the project's
pinned Python, `gzip.compress(gzip.decompress(data), compresslevel=9, mtime=0)`
reproduces the archive bytes.

A verification locator can point to an existing test without recording a new
test execution. For 136 scientific table cells, `notes.verified_receipt`
records the artifact, JSON Pointer, stored value and rounded display value.
Seven `notes.verified_manifest` entries record SHA-256 checks on original
bundle manifests. Historical references under `var/` and `release/` require
local study assets. Some earlier label comparisons and the adaptive forest
timing report have a publication or measurement procedure without a separately
located raw receipt. The audit did not rerun every benchmark.

The ancillary inventory covers licensing, tooling and deployment configuration,
CI, proof sources, schemas and the test tree. Byte counts use the same revision.
It also records the search for repository-local skill manifests and Cursor
rules. Legal text and executable contracts have their own audiences.
[Ancillary inventory](ancillary.tsv)
