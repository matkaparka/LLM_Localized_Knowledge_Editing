# Replaying the retrieval and memory evaluation

This archive contains **derived records** for two separate sets of streams. It supports an offline audit of answer scoring, model and threshold selection, the paired test and the follow-up checks. It does not distribute question texts, reference strings, generated answers, checkpoints or a live inference service. The historical scores come from existing model runs. The fresh streams have their own generated responses. Keep the two sets separate when interpreting the results.

## Quick start

Extract the archive. Run these commands inside the extracted directory with standard Python 3.12 or newer. All dependencies are in the standard library. The main command requires neither a network connection nor a GPU.

```sh
python -B reproduce.py
python -B test_replay.py
```

The first command verifies local SHA-256 checksums, reconstructs the two development selections, checks the retained screens and scoring fingerprints, and compares twenty-one CSV tables byte for byte. On success it prints the difference in gaps and the exact two-sided test. Use `python -B reproduce.py --output fresh_tables` to write the CSVs to a new directory. Leave Python optimization off so that the fold checks are enabled. The small test suite includes the FP32 boundary, the different historical and fresh tie rules, gate replay, the sign distribution, lookup identity and fold integrity.

## Samples

| Data | Role | Updates | Old questions |
|---|---|---:|---:|
| Historical D0 to D7 | Development | 8,409 complete triples | 6,488 |
| Historical C0 to C7 | Test | 7,925 complete triples | 15,415 |
| Fresh D0 and D1 | Development | 480 edits | 643 |
| Fresh T0 to T5 | Test | 1,440 edits | 2,141 |

Old questions enter the damage denominator only if the baseline answered them correctly. Historical D0 and fresh D0 are different streams. The engineering check P0 does not enter this archive or any estimates. The two fresh development streams and six test streams each use six batches of 40 new subjects and 1,000 background probes. Each starts with 2,000 old-question candidates. Every fresh edit is evaluated in five forms. The repeated forms of an edit do not increase the number of independent streams.

## Source check and reuse boundaries

The upstream data are [WikiBigEdit](https://huggingface.co/datasets/lukasthede/WikiBigEdit/tree/8ddfff0ada5496ce1f0a4989b7a49dd0546be010), described in [Understanding the Limits of Lifelong Knowledge Editing in LLMs](https://arxiv.org/abs/2503.05683). The data card of the pinned release identifies the [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0). Each upstream resource, including model weights and any underlying third-party content, retains its applicable terms. This archive contains digests, indices and derived outcomes, with the four pairs of study templates listed in `data/design.json`. A digest permits equality checks against a candidate string. It should not be taken as a guarantee that a short answer cannot be guessed.

To verify the input references, obtain the eight public `wiki_big_edit_*.json` files at the exact revision in `data/design.json`. Keep their names unchanged in one local directory. The optional command reads those files, validates their hashes and prints counts without writing their text.

```sh
python -B verify_sources.py /path/to/WikiBigEdit
```

A UID has three colon-separated parts. They are the original zero-based file number in sorted filename order, the zero-based row index, and the first 12 hexadecimal characters of the SHA-1 digest of the original row serialized with Python `json.dumps(row, sort_keys=True, ensure_ascii=False)` in UTF-8. The script cross-checks 39,368 distinct UIDs. For historical old queries it checks whether the matching question exists in the source. Such a match does not establish a unique donor row. Historical question digests use the first 32 hex characters of SHA-256. Fresh question digests use the full SHA-256. Question digests use the literal UTF-8 text with no case folding.

Fresh edit forms follow the order `upd`, `reph`, `neutral`, `contextual`, `pers`. The first, second and fifth use the original update, rephrase and personas fields. The two controlled forms prepend one member of the stored prefix pair and the common tail directly to the same rephrase. The original zero-based source periods retained for fresh edits were 0, 2, 3, 5, 6 and 7. Subjects had to be explicit. The new sample shares its source and many relation types with the development material. It cannot assess performance on unmentioned subjects, unrestricted traffic or much larger indexes.

## Data dictionary

- `data/design.json` identifies the source, versioned models, selection summaries, templates and stream roles. The hashes of original execution files and local protocols are provenance records. Those files are not required for offline replay. These hashes do not establish external preregistration.
- `data/fresh.json.gz` contains one JSON object keyed by stream. The edits are ordered by their zero-based lookup index. Each stores its UID, period, prefix-pair number, five query digests and the digest of its normalized target. The old panel candidates, probes and demonstration fingerprints document the input roles. There are two demonstrations per stream. The screens retain every baseline answer digest, including misses. The `thresholds` array follows edit order and gives the original per-key thresholds. The strict variant imposes a 0.94 minimum.
- In each fresh row, the engine fields are binary correctness flags. The script checks those flags by comparing the engine answer hash with the designated target hash. The baseline is `base`, the residual editor is `kt`, and the strict memory is `strict`. Their stored trigger indicators end in `_fire`. MPNet and BGE are `mp` and `bge`. Each has the ungated answer, first retrieved index, similarity and own-hit flag. A rejected query reuses the baseline. Inactive memory answers and shared retrieved contexts are checked for equality at the normalized-answer level.
- `data/routing.json.gz` contains separate old-question screens and paired retrieval responses for the two templates on T0 through T5. The generator always receives the full prefixed question. Only the search input changes. For each old candidate the prefix-pair index is its zero-based position modulo four. Each prefixed old panel uses its own baseline. The two panels overlap and must not be pooled.
- `data/history.json.gz` stores historical query-level correctness arrays, indices of each edit form and old question, the pre-existing sensitivity flags, cosine scores, top-three indices, target positions and anchor counts. The arrays preserve query order. At each threshold the archived count and own-hit arrays came from the call at the specified retrieval depth. Boundary ties can give different indices for a separate top-three call. The script permits an own-hit disagreement only at a tied boundary. Non-target document identities cannot all be recovered from the historical outcome logs. The replay checks 70,913 queries against the original counts and 425,478 correctness entries at the higher anchor thresholds. These are replays, not new generations.
- `manifest.json` records the SHA-256 digests of the distributed files apart from itself.

Answer digests are SHA-256 hashes of normalized UTF-8 strings. The normalizer applies Unicode NFKC and case folding, collapses consecutive whitespace to single spaces and removes the specified surrounding punctuation. See `verify_sources.answer` for the exact character set. This permits verification against original targets and recomputation of exact-match status. It cannot support alternate scoring rules, semantic adjudication or generation from model weights.

## Reconstructed decisions

For the historical analysis, the top one or two records are admitted at or above a cosine threshold ranging from 0.700 to 0.800 in increments of 0.002. The recorded baseline, one-document and two-document scores supply the answers according to the number admitted. Under a 2% mean damage cap the selector maximizes ordinary rephrase accuracy and breaks ties by lower damage, smaller retrieval depth and lower threshold. The historical setting 0.800 and the resulting 0.754 setting are both transferred without retuning. The April exclusion is a sensitivity check on previously flagged cases. It cannot establish an error rate in the source data.

For fresh selection, each retriever uses the highest-ranked record, with thresholds 0.500 to 1.000 in increments of 0.002 plus 1.010 for abstention. Both similarities and cutoffs are evaluated as FP32. The two memories are compared separately. The selector maximizes mean ordinary score under the same development damage cap, breaking ties by lower damage and then higher threshold within a retriever. MPNet and the original memory take priority in residual ties across systems within their respective families. The historical and fresh selection rules are distinct.

For the primary test, the retrieval advantage over memory on ordinary rephrases is subtracted from the corresponding advantage on the contextual form. The program uses exact rational arithmetic to evaluate all 64 sign assignments of the six paired stream contrasts, including ties. The null calculation assumes sign exchangeability. The matched neutral prefix, other retrieval settings, persona questions, template-removal checks and local calibration are descriptive. The two controlled prefixes are equal in token length for the generator. Other tokenizers may segment them differently.

The secondary calibration replay partitions each stream's old questions into five folds using a fixed SHA-256 order. The original local index is used for fresh old queries and the historical query position for historical ones. The thresholds rise from 0.754 in increments of 0.002 to satisfy a 2% or 1% calibration target on the other four folds. Each old answer contributes once to held-out damage. New scores average five fitted cutoffs without using new labels to fit them. The two fixed comparators are 0.800 and 0.754. This procedure requires a local panel of validated old answers. No guarantee follows from the realized overrun counts.

## Checkpoint sensitivity

A descriptive follow-up used [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) after the first generator's outcomes were known. The six test streams, edit targets, query templates and retrieval settings were reused. The generator always saw the full prefixed question and two demonstrations in plain Q/A format. It used greedy decoding without a chat template, a 24-token cap and first-line scoring. The change affects training and tokenization as well as size. It provides no new independent streams and does not repeat the memory comparison or change the primary test.

`data/generator.json.gz` contains all 26,880 paired search inputs to the additional checkpoint, including both prefixes on 1,440 edits and 12,000 older candidates. Each row stores the question digest, baseline answer digest and retrieved indices and similarities for both encoders and both search inputs. The keys of `answers` are zero-based record indices. Their values are normalized answer digests for distinct records admitted by at least one policy. Each such context was generated once per request, with no conditioned generation on baseline-incorrect old candidates. An absent key must never supply an admitted response. The offline checks verify these conditions and recompute the old denominator per checkpoint, prefix and stream. The file `data/design.json` identifies the new model and records the input provenance and number of distinct conditioned responses.

The MPNet grid crosses full or body search with 0.800 or 0.754. Each policy is compared with full search at 0.800. An additional row with `reference_mode=body` isolates lowering the cutoff after removing the template. BGE at 0.790 uses its own full search as the reference. Repairs and regressions are within-question changes in correctness. A positive `delta_damaged` means more old errors. The same columns are recomputed from the original checkpoint's records on its own old panels. Do not compare absolute error counts as if the two checkpoints had the same denominator.

Agreement checks cover all original edits and the original checkpoint's screened old requests, whether or not the additional checkpoint answered them correctly. They compare the two retrieval runs before scoring generation. The rows marked `total` pool these counts and use the largest absolute FP32 similarity difference. The tolerance count uses an absolute difference greater than 0.00001. Reported damage and accuracy in the policy tables remain equal-stream means.

An additional descriptive check holds the old questions fixed across checkpoints. For each stream and prefix it takes the intersection of questions answered correctly by both generators without retrieval. The same search settings are applied to this common panel, and the table counts failures unique to each generator, failures shared by both, and changes in the first-ranked record or gate. The paired damage difference uses 7B minus 0.6B and is averaged across streams. This conditional comparison leaves out questions initially answered incorrectly by either generator. It cannot establish an isolated effect of model size or replace each checkpoint's own damage denominator.

### Additional short-answer check

This check was added during the plain Q/A run, after 1,927 of the first stream's 4,480 no-record responses used all 24 positions. It keeps every original response. Under the contextual prefix only, the same 7B checkpoint used its native chat template and a system instruction requesting the shortest correct answer. The full plain Q/A prompt became the user message. The exact instruction and checkpoint revision are in the design file. The template and instruction changed together. The query, top-ranked records, FP32 scores, fixed gates, decoding limit and scoring rule remained unchanged. Reapplying the no-record screen defines a separate old panel for this condition. No comparison against memory, retuning or significance test is involved.

The short data file contains all 13,440 baseline records and the digests of the required additional answers. Both 7B data files store baseline token counts in base_n and retrieval-conditioned lengths by record index in n_gen. A 24th token may be a newline or end-of-sequence marker. The reported count is a length diagnostic and does not identify truncated answers. Every exact-match count includes the eligible long and short outputs. The count_exact_at_24 column counts outputs satisfying both criteria.

In the generation table, base includes every initial request, even older candidates later excluded from damage scoring. Conditional counts each generated retrieved context once for a request, even when several policies would use it. Rows for all requests combine edits and older candidates. The policy table instead counts the actual response used by each policy, with all edits and only baseline-correct old questions. Do not sum these overlapping policy counts. The pct_at_24 field averages percentages over streams with at least one response, with n_defined_streams recording that number. The pct_at_24_pooled field divides total counts. Empty groups have blank percentages.

## Tables

All rates are percentages unless the field is a probability or a fraction. Differences are in percentage points. `milli` denotes the threshold multiplied by 1,000. Rows marked `equal_stream` average rates across streams after computing them separately. Counts are summed. Dividing those summed counts can give a different rate.

| Files in tables | Contents |
|---|---|
| fresh_grid.csv | Two retrievers and two memory settings, development scores and selected rows |
| fresh_performance.csv, fresh_errors.csv | Per-stream rates, counts and decompositions by question form |
| fresh_gaps.csv | Retrieval minus memory and paired changes in the gaps. Only the primary comparison carries a p value |
| routing.csv, routing_panels.csv | Template-removal evaluations and overlapping old-panel counts |
| generator_grid.csv | Full and body search on both checkpoints. Includes paired changes against each reference and after template removal |
| generator_routing.csv, generator_panels.csv | Additional checkpoint results per stream, error decomposition and separate old-panel counts |
| generator_agreement.csv | Cross-run agreement on top-one identity, gate decisions and cosine similarity |
| generator_shared.csv | Old questions initially correct under both checkpoints, by stream and prefix. Damage differences use 7B minus 0.6B |
| short_grid.csv, short_routing.csv | Additional contextual chat sensitivity with its own no-record screen and the same retrieval scores |
| generator_lengths.csv | Counts and exact matches for 7B no-record and unique conditioned responses at each prompt format, including counts at 24 tokens |
| generator_policy_lengths.csv | Length and exact-match summaries under each replayed policy. These are overlapping subsets of already generated responses |
| historical_grid.csv, historical_checks.csv | Historical selection candidates, query counts, replay counts and ties |
| historical_performance.csv, historical_gaps.csv | Historical streams and score differences, with flagged-case sensitivity |
| calibration.csv, calibration_folds.csv | Old-answer checks, withheld failures, fitted thresholds and new-item accuracy |

The `all_three` endpoint requires joint success on the update, ordinary and persona forms. The `controlled` endpoint requires ordinary, neutral and contextual success. The 10% and 50% mixtures are hypothetical one-request mixtures of ordinary and persona questions. The reported crossing fractions do not enforce a common realized damage rate and are not estimates of deployed query frequencies.
