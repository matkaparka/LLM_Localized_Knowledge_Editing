# Reconstructing the 16 WikiBigEdit streams

The files here describe sampling and input reconstruction. They contain row references, exclusion flags, digests and code. They omit original prompts, answers, model weights and generated text. The references are deliberately reversible against the public source. A local reconstruction contains the source text. Keep that output separate from a derived-results archive.

## Source and credit

Use [WikiBigEdit at revision 8ddfff0ada5496ce1f0a4989b7a49dd0546be010](https://huggingface.co/datasets/lukasthede/WikiBigEdit/tree/8ddfff0ada5496ce1f0a4989b7a49dd0546be010). The [dataset card](https://huggingface.co/datasets/lukasthede/WikiBigEdit) identifies [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Upstream materials and underlying third-party content retain their applicable terms. The grouping, matching, filtering and role assignments are specific to this study. Please cite the upstream work when using the benchmark.

Lukas Thede, Karsten Roth, Matthias Bethge, Zeynep Akata and Thomas Hartvigsen (2025). [WikiBigEdit: Understanding the Limits of Lifelong Knowledge Editing in LLMs](https://proceedings.mlr.press/v267/thede25a.html). Proceedings of the 42nd International Conference on Machine Learning, PMLR 267, 59326–59354.

## Offline reconstruction

Obtain the eight original `wiki_big_edit_*.json` files from the pinned revision in one directory, keeping the filenames and bytes intact. The filenames and expected SHA-256 digests appear in `manifest.json`. Run the commands from this directory. The ordinary path needs only Python 3.10+ with its standard library. The reference run used CPython 3.12.14 and zlib 1.3.2.

```sh
python -B rebuild.py --self-test
python -B rebuild.py /path/to/WikiBigEdit
python -B rebuild.py /path/to/WikiBigEdit --out /path/to/bank
```

The self-test checks metadata, flags, unique source locators and a donor digest, without reading the dataset. The second command verifies the source hashes and row references, reconstructs all streams in memory and checks two hashes for each stream. The third also writes verified files and checks the written bytes. It refuses to overwrite any different file of the same name. Files in the destination consist of the original manifest, four development streams D0–D3 and twelve evaluation streams T0–T11. No model runs or network requests occur.

The expected SHA-256 of `manifest.json` is `b0209e26d413173e22fde91d05f12fc44ee69ccdbf1a43e3301266ccd289dcf0`. The canonical payload is sorted compact UTF-8 JSON. The writer uses level 6 DEFLATE and a fixed gzip header. In case of a compressor mismatch, use the reference zlib version. The script checks the uncompressed digests in `checks.json` independently of compression. Hashes identify files and do not establish the time of selection.

## Optional full selection replay

To verify how the candidate rows turn into the ordered streams, obtain just [tokenizer.json for Qwen3-0.6B-Base at revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/tokenizer.json). The original length screen used the `tokenizers` package version 0.23.3 with special tokens disabled. It uses no language model. The script checks the tokenizer digest before replaying the full selection in `resample.py`.

```sh
python -m pip install tokenizers==0.23.3
python -B rebuild.py /path/to/WikiBigEdit --resample /path/to/tokenizer.json
```

This path starts from the eight original files and the fixed history mask. It repeats exclusion, length and quality checks, pair matching, assignment and ordering. It compares all regenerated role references and competitor indices with the frozen mapping. The history mask is an input recording earlier use. The package does not rerun the earlier studies.

## Data lineage and matching

1. Each entry in `selection.json.gz` points into a dated source array. UIDs consist of the zero-based file number in ascending filename order, the zero-based row number in the original array and a 12-digit hexadecimal SHA-1 prefix over the sorted-key original JSON record. The full files are verified separately with SHA-256. Non-string and blank values are treated as missing. The update answer uses `ans` with `object` as fallback. Of 502,382 raw records, 491,344 contain a subject ID, relation ID, update and answer.
2. The compressed file `history.bin.gz` contains one byte per usable source row in file order. Bit 0 marks previous update or calibration subjects. Bits 1–4 mark matches of update, rephrase, persona or locality question to any earlier question. The earlier pools include development, pilot, evaluation, demonstration, locality and calibration roles. Normalization uses NFKC, case folding, collapsed whitespace and trimming outer punctuation. Of 449,475 earlier normalized strings, 445,587 appear in these source fields. The remaining 3,888 match no source question. Discard all rows of any flagged subject and all rows with a matching normalized subject name. This leaves 52,449 rows. Flags omit prior stream assignments and model outcomes.
3. Index records must have a unique subject–relation key in the full usable source, a normalized subject name of at least six characters in the update question and a normalized answer of at least three characters absent from that subject name. The QA screen rejects empty fields, leading or trailing whitespace, embedded prompt delimiters, out-of-range lengths and normalized answers occurring in the question. Update and answer caps are 48 and 16 tokens. Of 50,616 eligible index records, 43,016 also have two distinct usable source probes containing the subject, each at most 80 tokens.
4. Each stream starts with 100 targets. Pair 25 with a record sharing the subject ID and normalized name but changing the relation. Pair 75 with a different subject under the same relation, sharing a nonnumeric non-stopword subject token of at least three characters. Among available candidates choose maximal Jaccard similarity of these token sets. Every matched pair has different normalized answers. The deterministic hash of the fixed seed and role identifiers controls assignment and ties. Each designated competitor occupies a unique zero-based position from 100 through 1,199 in the concatenated target and distractor list. The other 1,000 index records are background. The pairing rule creates opportunities for confusion. It makes no assumption about the actual top-ranked record.
5. Two short source examples and 1,000 source locality candidates complete each stream. Reject locality strings with conflicting normalized answers, strings mentioning any complete index or example subject name as contiguous tokens, and questions or answers beyond 64 or 16 tokens. The examples have caps of 22 and 6 tokens. A locality candidate enters a model's evaluated panel only after the corresponding baseline answer is correct. That step is downstream of reconstruction.

Across the 16 streams there are 35,232 distinct source rows, 34,832 distinct source subject IDs and normalized names, and 38,432 distinct normalized question texts. The only repeated source subjects are the 400 intended within-stream pairings. Source subjects belong to the rows that donate locality questions. They may differ from the entities actually mentioned in those questions. The checks do not establish disjoint aliases, topics, answer strings or semantic equivalence. Persona wording may change intent. The static indices draw from all eight dated windows, so the evaluation does not establish temporal generalization.
