# Reconstructing the update retrieval and answer generation experiments

This companion covers the six fresh test streams, the two known preambles, full and body search, and the fixed-cutoff comparison for two Qwen checkpoints. It contains a portable extraction of the question formatting, dense search, answer generation and scoring code. The S2 replay is the route to reproducing the reported numbers without inference. This companion instead permits a new generation run from independently obtained public inputs.

## Offline checks

Use Python 3.12. The tests and input verification require only the standard library. Run these commands from this directory.

```sh
python -B -m unittest -v test_experiment
python -B experiment.py --data ../data --source WikiBigEdit
```

The `../data` directory contains `design.json` and `fresh.json.gz` from the accompanying reproduction archive. Replace `WikiBigEdit` with a directory containing the eight original `wiki_big_edit_*.json` files from [WikiBigEdit, revision 8ddfff0ada54](https://huggingface.co/datasets/lukasthede/WikiBigEdit/tree/8ddfff0ada5496ce1f0a4989b7a49dd0546be010). Preserve filenames and file bytes. The supplied data remain subject to their upstream terms.

The second command checks the release hashes, reconstructs rows by source identifier, resolves the two demonstrations per stream by question and normalized answer fingerprints, and verifies question and answer digests. Ambiguous demonstration matches cause an error. Each stream should contain 240 updates and 4,480 requests across two preambles, including 2,000 old candidates per preamble. Neither command loads a model. All source texts remain in memory.

## Optional generation

Provide local model directories including their original tokenizers and configurations. The study used these revisions.

| Argument | Model | Revision |
| --- | --- | --- |
| `--weights` for `0.6b` | [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` |
| `--weights` for `7b` | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | `a09a35458c702b33eeacc393d103063234e8bc28` |
| `--mpnet` | [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) | `e8c3b32edf5434bc2275fc9bab85f82640a19130` |
| `--bge` | [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` |

The recorded environment used PyTorch 2.14.0 with CUDA 13.0, Transformers 5.20.2 and Tokenizers 0.23.3. Use a compatible CUDA device with bfloat16 support. The original runs used an RTX 4090. The adapter loads existing files locally. Verify checkpoint provenance before use. It does not fetch weights or verify local checkpoint digests.

```sh
python -B experiment.py --data ../data --source WikiBigEdit --run 0.6b --weights qwen-small --mpnet mpnet --bge bge --out results-small
python -B experiment.py --data ../data --source WikiBigEdit --run 7b --weights qwen-instruct --mpnet mpnet --bge bge --out results-large
```

Use a new output directory each time. Add `--stream T0` for a single stream. The second command uses the same retrieved records and scores for the completion and contextual chat runs. A single-stream mean describes that stream only.

## Prompt and response contract

The example below uses placeholders. Each line break represents one LF. There is one space after each field marker that has content. The prompt ends immediately after the last colon. If the search policy abstains, the stored question and answer lines are omitted.

```text
Q: {demonstration 1 question}
A: {demonstration 1 answer}
Q: {demonstration 2 question}
A: {demonstration 2 answer}
Q: {stored update question}
A: {stored answer}
Q: {full request including preamble}
A:
```

Both completion runs use this string directly. The additional 7B chat condition covers contextual requests only. The checkpoint chat template receives the full string as its user message and the following system message, with a generation prompt enabled.

> Answer the final question with only the shortest correct answer, such as a name, date, number or phrase. Do not explain or repeat the question.

The chat condition changes both the message envelope and the instruction. It was added after inspecting the length of early completion answers. The study kept every response, including empty answers. Fixed-width left-padded batches of 64 use greedy decoding. A token containing LF, the tokenizer end token or a length of 24 ends generation. Reaching 24 can include a stop at position 24. We score the first line after NFKC normalization, case folding, whitespace normalization and trimming outer punctuation.

## Scope and output

- Full search embeds the complete question. Body search omits just the known prefix defined in `design.json`. In both cases the generator receives the full request. MPNet uses masked mean pooling and BGE uses the first token. Both use unit vectors, exact FP32 comparisons and the top record only. Gates use greater than or equal to 0.800 or 0.754 for MPNet and 0.790 for BGE.
- Each checkpoint and response format screens old candidates separately with no stored record. Only baseline-correct old questions contribute to damage. Every edit contributes to accuracy. The 7B adapter generates each distinct admitted record once per eligible question. The 0.6B adapter also generates the ungated top-record responses. Index order follows S2.
- Each compressed JSON result contains per-policy counts and per-request indices, scores, baseline correctness and length, and conditional correctness and length keyed by record index. It excludes raw prompts and answer strings. `rates.json` averages within-stream percentages with equal stream weights. These new files have their own schema and do not replace S2.
- The extraction recomputes search and generation, including contexts reused from earlier runs in the original 0.6B workflow. It shares the 7B query batching scheme across checkpoints. Floating-point scores, near ties, batch composition and generated responses can differ. This companion was checked offline against the input bank and synthetic cases. The packaged GPU adapter was not separately rerun to establish numerical equivalence.
- This scope excludes the historical search grid, residual-memory fitting, stream selection, development tuning and the primary statistical test. Refer to S1 and the S2 replay for those analyses. No model weights or source tables are redistributed here.
