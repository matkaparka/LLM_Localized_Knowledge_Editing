"""Local-only model adapter. The fixed-shape greedy loop and MPNet pooling
are adapted from the experiment implementation. No weights are included.
"""
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


def load(directory, decoder=False):
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    cls = AutoModelForCausalLM if decoder else AutoModel
    model = cls.from_pretrained(directory, local_files_only=True,
                                dtype=torch.bfloat16 if decoder else torch.float32)
    return model.eval().to("cuda"), tokenizer


@torch.inference_mode()
def search(directory, key, records, queries):
    model, tok = load(directory)
    mp = MeanPoolEncoder(model, tok, "cuda")

    def encode(texts):
        if key == "mp":
            return mp.encode(texts)
        parts = []
        for i in range(0, len(texts), 64):
            x = tok(texts[i:i+64], padding=True, truncation=True, max_length=512,
                    return_tensors="pt").to("cuda")
            h = model(**x).last_hidden_state[:, 0].float()
            parts.append(F.normalize(h, dim=1))
        return torch.cat(parts)

    bank = encode([q for q, _ in records])
    result = {}
    for column, side in (("question", "full"), ("body", "body")):
        texts = list(dict.fromkeys(r[column] for r in queries))
        scores = encode(texts) @ bank.T
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite similarities")
        vals, indices = scores.max(dim=1)
        lookup = dict(zip(texts, zip(indices.tolist(), vals.tolist())))
        result[key + "_" + side] = [lookup[r[column]] for r in queries]
    return result


class Generator:
    def __init__(self, directory, large):
        model, tok = load(directory, decoder=True)
        vocab = model.get_output_embeddings().weight.shape[0]
        stop = torch.zeros(vocab, dtype=torch.bool)
        for i in range(min(len(tok), vocab)):
            try:
                stop[i] = "\n" in tok.decode([i], skip_special_tokens=False) or i == tok.eos_token_id
            except Exception:
                continue
        if not stop[tok.eos_token_id] or not stop[tok.encode("\n", add_special_tokens=False)[0]]:
            raise ValueError("Unexpected stopping vocabulary")
        self.wm = SimpleNamespace(model=model, tok=tok, stop=stop, device="cuda",
                                  pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        self.dummy = tok.encode("Q: ?\nA:", add_special_tokens=False)
        self.widths = (96, 128, 192, 256, 384) + ((512,) if large else ())
        self.max_new = 24

    @torch.inference_mode()
    def __call__(self, prompts, instruction=None):
        if not prompts:
            return []
        wm = self.wm
        if instruction:
            chats = [[dict(role="system", content=instruction),
                      dict(role="user", content=p)] for p in prompts]
            prompts = wm.tok.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
        ids = wm.tok(prompts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        output = [None] * len(ids)
        for start in range(0, len(ids), 1024):
            buckets = {}
            for index in range(start, min(start + 1024, len(ids))):
                width = next((w for w in self.widths if w >= len(ids[index])), None)
                if not width:
                    raise ValueError("Prompt exceeds the largest fixed width")
                buckets.setdefault(width, []).append(index)
            for width, group in sorted(buckets.items()):
                for i in range(0, len(group), 64):
                    selected = group[i:i+64]
                    rows = [ids[k] for k in selected] + [self.dummy] * (64 - len(selected))
                    x = torch.full((64, width), wm.pad, dtype=torch.long)
                    mask = torch.zeros_like(x)
                    for j, row in enumerate(rows):
                        x[j, -len(row):] = torch.tensor(row)
                        mask[j, -len(row):] = 1
                    answers = self._greedy(x.to("cuda"), mask.to("cuda"), len(selected))
                    for k, g in zip(selected, answers, strict=True):
                        text = wm.tok.decode(g, skip_special_tokens=True).split("\n", 1)[0].strip()
                        output[k] = text, len(g)
        return output

    def _greedy(self, x, mask, n_real):
        wm = self.wm
        n = x.shape[0]
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        out = wm.model(input_ids=x, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
        cache, logits, last = out.past_key_values, out.logits[:, -1].float(), pos[:, -1]
        gen = [[] for _ in range(n_real)]
        done = torch.zeros(n, dtype=torch.bool)
        done[n_real:] = True
        for step in range(self.max_new):
            nxt = torch.log_softmax(logits, -1).argmax(-1)
            nxt_cpu = nxt.cpu()
            for i in range(n_real):
                if not done[i]:
                    gen[i].append(int(nxt_cpu[i]))
            done |= wm.stop[nxt_cpu]
            if bool(done.all()) or step + 1 == self.max_new:
                break
            mask = torch.cat([mask, torch.ones((n, 1), dtype=mask.dtype, device=mask.device)], 1)
            last = last + 1
            out = wm.model(input_ids=nxt[:, None], attention_mask=mask, position_ids=last[:, None],
                           past_key_values=cache, use_cache=True)
            cache, logits = out.past_key_values, out.logits[:, -1].float()
        return gen


class MeanPoolEncoder:
    def __init__(self, model, tok, device, max_len: int = 384, batch: int = 64):
        self.model, self.tok, self.device, self.max_len, self.batch = model, tok, device, int(max_len), int(batch)
        self.model.eval()
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    def _ids(self, text: str) -> list[int]:
        try:
            ids = self.tok.encode(text, add_special_tokens=True, truncation=True, max_length=self.max_len)
        except TypeError:          # minimal test tokenizers
            ids = self.tok.encode(text)[:self.max_len]
        return ids

    @torch.no_grad()
    def encode(self, texts: list[str]) -> torch.Tensor:
        outs = []
        for s in range(0, len(texts), self.batch):
            ids = [self._ids(t) for t in texts[s:s + self.batch]]
            width = max(map(len, ids))
            x = torch.full((len(ids), width), self.pad, dtype=torch.long)
            mask = torch.zeros((len(ids), width), dtype=torch.long)
            for i, sq in enumerate(ids):
                x[i, :len(sq)] = torch.tensor(sq, dtype=torch.long)
                mask[i, :len(sq)] = 1
            x, mask = x.to(self.device), mask.to(self.device)
            h = self.model(input_ids=x, attention_mask=mask).last_hidden_state.float()
            m = mask.unsqueeze(-1).float()
            emb = (h * m).sum(1) / m.sum(1).clamp_min(1e-9)
            outs.append(F.normalize(emb, dim=-1))
        if not outs:
            return torch.empty((0, 0), device=self.device)
        return torch.cat(outs, 0)
