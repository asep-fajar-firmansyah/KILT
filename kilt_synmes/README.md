# M3GQA/SynMeS to KILT exporter

This package retrieves candidate triples from M3GQA/SynMES split records. It
reads only the selected split files and does not load `new_graphs.jsonl` into
memory.

Provided `reasoning_path` and source `edges` triples are mapped to topic entities
and retained as initial evidence. The retriever then adds direct graph edges,
followed
by shortest paths of up to `--max-hops` edges that connect those seed entities
and overlap the question context. Candidate triples are drawn from the source
record, its optional `reasoning_path` or `original_reasoning_path`, and the
matching full KG. Duplicate edges are removed within each topic's candidates;
a direct edge shared by topic entities can appear once for each relevant topic
with the same source provenance. `--max-evidence` limits the
combined initial and retrieved triples per topic entity. With $n$ topic entities,
the total candidate budget is $n \times \text{max-evidence}$. Since the source
is a structured graph rather than Wikipedia, provenance uses `source_id`,
`source_type`, and `triple_index` instead of `wikipedia_id`.

Initial reasoning and source triples are assigned to one topic entity using the
following lexicographic score: direct topic touch, relation-question token
overlap, and negative BFS distance from the topic to
the triple. Each topic retains its top `--max-evidence` initial triples; graph
retrieval fills any remaining capacity for that topic independently, including
direct edges already assigned to another topic.

## Entity summary viewer

From the repository root, start the read-only viewer:

```bash
python3 -m kilt_synmes.viewer
```

Open http://127.0.0.1:8765. The viewer lists JSONL datasets from
`predictions/synmes/annotation-pools`, `annotation-pools-2`, and
`annotation-pools-3`. Select a folder and dataset, search by record ID,
entity, or summary content, and navigate records. Each annotator's
`output[].summary_by_entity` is shown as selected triples grouped by entity.
Choose a model by its full name from the annotation metadata to load datasets
from its corresponding annotation-pool folder. Questions, combined answers,
provenance, candidate indices, and search metadata are not displayed or returned
by the viewer API.

Use `--port 8766` if the default port is occupied, or
`--data-dir /path/to/predictions/synmes` to choose a different data root.
The server binds to localhost by default and requires no additional packages.

### Annotation evaluation

Click **Evaluate record** in the record toolbar to score only the selected record
against its same-named M3GQA test file. Changing records refreshes the evaluation.
The viewer evaluates the first annotator output, matching the displayed summaries.
The record matches by question text only, with NFC and whitespace normalization;
graph IDs are ignored. Ambiguous gold questions produce an error instead of an
arbitrary match. A missing question is reported as having no matching ground truth.

Selected triples are combined across entity groups and deduplicated. Matching
requires the complete directed triple, with NFC and whitespace normalization but
no lowercasing, alias expansion, or inverse-relation equivalence. The panel shows
the current record's edge recall and answer-presence metrics, plus expandable
missing/extra triples.
Click **Evaluate all records** below the dataset selector to open a popup and
evaluate every record in the selected model's dataset, regardless of the search
filter. The popup shows mean per-record edge recall, any gold answer present,
gold answer coverage, and all gold answers present, with the record count used
for each metric. Unmatched and failed records are listed and excluded from the
averages; missing/empty gold answers are excluded from answer metrics. An empty
denominator displays N/A. Evaluation uses the current saved annotations and
does not run an LLM or modify files.
For empty gold, recall is 1 and precision/F1 are 0 for a nonempty selection.

This measures reference-edge agreement, not factual correctness or independent
retrieval: the current candidate pipeline includes gold source edges. Answer
accuracy is not computed because annotation summaries are not final QA answers.
Answer presence is measured separately using the gold `answer` field, not
`answer_entities`: any gold answer present, fraction of gold answers present,
and all gold answers present. Single answers and lists are supported; duplicate
answers are removed. Answers must match a complete triple head or tail after
NFC and whitespace normalization. Relations, substrings, case folding, and aliases
are not used. Numeric answers use their string representation for literal matching.
Missing/empty answers score N/A. Current-record details list found/missing answers
and triples containing them. Presence does not establish
reasoning sufficiency; computed answers may be derivable without appearing literally.
The operation is read-only and does not call an LLM or change annotation files.
Use `--gold-dir /path/to/gold` when starting the viewer to override the default
`datasets/M3GQA/test` directory.

The evaluator is also available from the command line:

```bash
python3 -m kilt_synmes.evaluate \
  --annotations predictions/synmes/annotation-pools/multihop_setting.jsonl \
  --gold datasets/M3GQA/test/multihop_setting.jsonl \
  --index 0
```

### Dataset viewer service

On another Linux server with systemd and Python 3.10+, copy the repository
including the viewer files and the three annotation-pool folders. From the
repository root, deploy only the read-only viewer:

```bash
sudo bash scripts/deploy_viewer.sh
```

The script installs `kilt-viewer.service`, starts it, and enables it at boot.
It does not run retrieval, annotation, or any models. It uses the repository's
`.venv/bin/python` if available, otherwise the server's `python3`. Recreate any
virtual environment on the server rather than copying it from another machine.
The service runs as the user invoking sudo; that user needs read access to the
repository and datasets. When deploying directly as root, set `SERVICE_USER`
to the desired existing user.

For remote browser access:

```bash
sudo VIEWER_HOST=0.0.0.0 VIEWER_PORT=8765 bash scripts/deploy_viewer.sh
```

Open `http://SERVER_IP:8765`. Restrict firewall access to trusted networks:
the viewer has no built-in authentication or HTTPS. For public access, use an
authenticated HTTPS reverse proxy with the default localhost binding.

```bash
sudo systemctl start kilt-viewer
sudo systemctl restart kilt-viewer
sudo systemctl stop kilt-viewer
sudo systemctl status kilt-viewer
sudo journalctl -u kilt-viewer -f
```

Re-run the script to change the configuration. Supported environment overrides
are `VIEWER_HOST`, `VIEWER_PORT`, `SERVICE_USER`, and `PYTHON_BIN` (an absolute
interpreter path). To stop and disable automatic startup:

```bash
sudo systemctl disable --now kilt-viewer
```

## Candidate triple retrieval

```mermaid
flowchart TD
  split[M3GQA record\ntopic entities, question, source edges] --> graphLookup[Stream full graph JSONL\nlookup matching graph_id]
  split --> reasoning[Original reasoning path]
  graphLookup --> candidates[Candidate triples\nKG, source edges, reasoning path]
  reasoning --> candidates
  split --> queryTerms[Extract question terms]

  reasoning --> seeds[Reasoning-path entities]
  split --> seeds
  candidates --> initial[Assign initial triples by\ntouch, overlap, BFS distance]
  initial --> direct[For each seed, retain direct triples]
  seeds --> direct
  queryTerms --> rank[Rank direct triples\nsource preference, shorter relation,\noriginal order]
  direct --> rank
  rank --> budget[Apply shared per-topic budget\nto direct and path retrieval]
  candidates --> paths[Question-relevant shortest paths\nbetween seed entities]
  paths --> dedupe[De-duplicate triples per topic]
  budget --> dedupe
  dedupe --> cap[Cap added retrieval\nat topics x max-evidence]
  cap --> retrieval[Candidate-triple retrieval record\ntriples, provenance, metadata]
```

The rank first enforces direct seed-entity membership; all remaining rank
signals order direct candidates using question-token overlap, source priority,
and penalties for metadata and generic relations. Direct and multi-hop additions share
the `--max-evidence` budget for each retrieval seed. Multi-hop expansion uses
bounded breadth-first search to fill unused seed capacity with shortest paths
that connect another seed or reach question-matching graph context. A path is
retained only when it contains a seed connection or a triple with lexical
overlap with the question; `--max-hops` defaults to `3`. Initial triple
assignment is answer-blind and uses only topic-touch, question overlap, and BFS
distance.

The default ranking weights are heuristic and can be tuned on development data:
`--question-match-weight 4`, `--source-priority-weight 1`,
`--noise-penalty -4`, and `--generic-relation-penalty -2`.

Use `unlimited` for `--max-evidence` to remove that limit. This is useful for
inspection, but can create large and noisy retrieval records. The per-seed
budget applies to both direct and multi-hop triples; source and reasoning-path
triples are always preserved.

## Input contract

Each split JSONL record requires `graph_id`, `question`, `topic_entities`, and
`edges`. An edge is a three-item `[head, relation, tail]` array. To supply the
original reasoning path, use either `reasoning_path` or
`original_reasoning_path`, with the same triple-array format.

For efficient direct lookup, provide `--graph-dir` for graph files stored as
`<graph-dir>/<split>/<graph_id>.json`. Each graph file must identify the graph
through `id` or `graph_id`, and store triples in `subgraph`, `graph`, or
`edges`. The exporter opens only the files whose IDs appear in the selected
split records. `--graph-path` remains available for a JSONL graph file, which
the exporter must stream to find matching IDs.

Candidate triples are de-duplicated per topic in this order: reasoning path,
source edges, then added full-KG retrieval. A direct edge may also be retrieved
for another topic it touches. Source and reasoning-path triples are retained
within their initial per-topic budget; source priority, shorter relations, and
source order rank direct retrieval additions.

## Output contract

Each record contains `id`, `question`, `candidate_triples`, structured-graph
`provenance`, and `meta`. The record-level metadata reports the available
source counts plus `source_evidence_count`, `retrieved_evidence_count`,
`max_evidence_per_topic`, and `max_retrieved_evidence`.

From the KILT repository root:

```bash
python3 -m kilt_synmes.pipeline \
  --data-dir /path/to/M3GQA/data \
  --split test \
  --max-evidence 15 \
  --max-hops 3 \
  --limit 1 \
  --graph-dir /path/to/M3GQA/data/graphs \
  --output predictions/synmes/retrieval
```

To remove the per-topic retrieval cap:

```bash
python3 -m kilt_synmes.pipeline \
  --data-dir /path/to/M3GQA/data \
  --split test \
  --max-evidence unlimited \
  --graph-dir /path/to/M3GQA/data/graphs \
  --output predictions/synmes/retrieval-unlimited
```

## Annotation stage (LLM in the loop)

`kilt_synmes.annotate` turns candidate-triple retrieval records into multi-entity
summaries. It follows the [ToT4ES](https://github.com/dice-group/ToT4ES) strategy:
each annotator runs a task-decomposed Tree-of-Thought beam search where thought
generation is split into three separate prompts — **relatedness**,
**informativeness**, and **coverage** — and partial summaries are scored by an
LLM value function that votes on the same three criteria. Coverage is adapted to
the multi-entity setting: it rewards triples that describe a topic entity not yet
represented in the summary.

Running `--annotators 3` produces three independent summaries per record, one per
LLM annotator, plus `annotator_agreement` (mean pairwise Jaccard over the selected
triples).

```bash
python3 -m kilt_synmes.annotate \
  --input predictions/synmes/retrieval/aggregation_setting.jsonl \
  --output predictions/synmes/annotation \
  --annotators 3 \
  --model ollama:qwen3 \
  --max-summary-len 5
```

Backends are selected through `--model` (or `--annotator-model`, repeated once per
annotator to mix models):

- `heuristic` — no LLM; thoughts and state scores come from the training-free R/I/C
  scorer. Deterministic, so all annotators agree; useful for tests and dry runs.
- `ollama:<model>` — local Ollama server, configured with `--ollama-url`.
- `hf:<model-id>` or a bare Hugging Face model id — `transformers` text generation.

Search hyper-parameters mirror the ToT4ES runner: `--max-summary-len` (search
depth), `--n-candidates-per-task`, `--n-evals` (evaluation votes),
`--breadth-limit`, `--prune-keep-multiplier`, `--thought-temperature`, and
`--eval-temperature`. The value function weights default to
`--w-relatedness 0.4`, `--w-informativeness 0.4`, `--w-coverage 0.2` and are
normalized to sum to one. Whenever a backend returns an unparsable index or
evaluation payload, the heuristic scorer is used as fallback so a run never stalls.

`--budget-scope` decides what `--max-summary-len` caps:

- `per-entity` (default) — a hard cap of `--max-summary-len` triples for each topic
  entity, so `5` with three entities yields a balanced summary of up to 15 triples.
  An entity is dropped from the candidate list once it reaches its quota, so the
  cap cannot be violated regardless of how the LLM scores a triple.
- `total` — `--max-summary-len` caps the whole summary; balance across entities is
  then only encouraged by the soft coverage objective and can come out uneven.

Per-annotator `meta.triples_per_seed_entity` reports the realized distribution; an
entity can end below its quota when retrieval found fewer distinct candidates for
it. `meta.shortfall_by_seed_entity` records how many triples each short entity
is missing, including entities with no candidates; the viewer also displays the
shortfall. No triples are invented or repeated within an entity to fill a quota.

Existing retrieval and annotation files are not changed automatically. To apply
this to existing results, rerun retrieval with the full graph and a
`--max-evidence` of at least the intended summary length, then rerun annotation
against the new retrieval file using a new output location or `--overwrite`.
A viewer rerun against an old retrieval file
cannot recover candidates that were not saved in that file.

Annotation automatically resumes existing output by skipping completed record
IDs, including repeated IDs by occurrence. The input and annotation settings
should be unchanged: existing records are not updated or checked for matching
models, annotator counts, or search parameters. Use a new output location for
different settings, or pass `--overwrite` to intentionally discard existing
output. `--resume` remains available but is no longer required. A truncated
final output line is removed on resume; malformed complete lines stop the run
without changing the output.

## Running annotators on several GPUs

Annotators run sequentially by default. To keep more than one GPU busy, start one
Ollama server per GPU, give each annotator its own endpoint, and raise
`--max-workers`:

```bash
CUDA_VISIBLE_DEVICES=0 OLLAMA_HOST=127.0.0.1:11434 ollama serve &
CUDA_VISIBLE_DEVICES=1 OLLAMA_HOST=127.0.0.1:11435 ollama serve &

python3 -m kilt_synmes.annotate \
  --input predictions/synmes/retrieval/multihop_setting.jsonl \
  --output predictions/synmes/annotation \
  --annotator-model ollama:qwen3-coder:30b --annotator-url http://127.0.0.1:11434 \
  --annotator-model ollama:gemma3:27b      --annotator-url http://127.0.0.1:11435 \
  --max-workers 2 \
  --ollama-option num_ctx=8192
```

Annotators are dispatched to a thread pool, so the summaries keep their annotator
order regardless of which finishes first. Nested progress bars are suppressed when
`--max-workers` exceeds one. `--ollama-option` forwards generation options such as
`num_ctx` or `top_p`; lowering `num_ctx` frees the KV cache, which lets several
large models stay resident instead of being evicted between annotators.

### Using a vLLM server

Start vLLM with the desired model and context length, then use its
OpenAI-compatible `/v1` endpoint:

```bash
python3 -m kilt_synmes.annotate \
  --input predictions/synmes/retrieval/multihop_setting.jsonl \
  --output predictions/synmes/annotation-pools-vllm \
  --annotator-model vllm:meta-llama/Llama-3.3-70B-Instruct \
  --annotator-url http://127.0.0.1:8011/v1 \
  --annotators 3 --max-workers 3
```

The model ID must match the name served by vLLM. One `--annotator-model`
creates one annotator unless `--annotators 3` is also specified. Set the
context length on the server (for example `vllm serve ... --max-model-len 8192`);
`--ollama-option` does not apply to vLLM. `--vllm-url` sets the default for
vLLM annotators, while `--annotator-url` overrides the URL per annotator.
If the server uses `--api-key`, set `VLLM_API_KEY` in the annotation process.
Keep the server endpoint private or use HTTPS and appropriate access controls.

The answer-repair script also supports vLLM. Set its endpoint with
`--vllm-url`, separately from `--ollama-url`:

```bash
python3 scripts/rerun_missing_answers.py \
  --annotations predictions/synmes/annotation-pools-vllm/multihop_setting.jsonl \
  --retrieval predictions/synmes/retrieval/multihop_setting.jsonl \
  --gold datasets/M3GQA/test/multihop_setting.jsonl \
  --model vllm:meta-llama/Llama-3.3-70B-Instruct \
  --vllm-url http://127.0.0.1:8011/v1
```

Each output record follows the KILT shape: `id`, `input` (the question), one
`output` entry per annotator (`answer` summary text, `provenance` of the selected
triples, and `meta` with the selected indices, value, per-entity coverage, and the
search trace), plus record-level `meta`.

Within an annotator entry, the selected triples are grouped per topic entity:
`summary_by_entity` holds one block per entity with its own `answer`,
`candidate_indices`, and `triples`, and `answer` plus `provenance` follow the same
grouped order. `meta.selection_order` keeps the order in which the search picked
the triples.

## Synthetic benchmark export

`kilt_synmes.benchmark` flattens annotation records into a nested benchmark keyed
by record id, then topic entity, then triples:

```bash
python3 -m kilt_synmes.benchmark \
  --input predictions/synmes/annotation \
  --output predictions/synmes/synthetic_benchmark \
  --print-tree
```

```
synthetic_benchmark
└──m3gqa-32220
   ├──"In the Ring: The Trials of a Washington Lawyer"
   │  └─triples
   │    ├──Washington, D.C. | book.book_subject.works | In the Ring: ...
   │    └──In the Ring: ... | book.written_work.subjects | Law
   ├──"Lawyer"
   │  └─triples
   │    └──Lawyer | people.profession.part_of_professional_field | Law
```

A record with several annotators exports the first one unless `--annotator
annotator-2` picks another. `--include-question` adds a `question` key next to the
entity keys, and `--indent` controls JSON formatting. A directory input writes one
`<name>.json` per input file, which keeps record ids from different settings apart.

## HTML visualization

Render any retrieval record as a self-contained HTML knowledge graph:

```bash
python3 -m kilt_synmes.visualize \
  --input predictions/synmes/retrieval/aggregation_setting.jsonl \
  --record-index 0 \
  --output predictions/synmes/retrieval/aggregation_setting.html
```
