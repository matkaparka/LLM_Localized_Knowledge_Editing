from __future__ import annotations
import torch,unicodedata
from dataclasses import dataclass
from torch.nn import functional as F
_STRIP = ' \t\n.,;:!?"\'`“”‘’()[]'
def norm(text) -> str:
    """Matching key: NFKC, casefold, collapsed spaces, outer punctuation and quotes removed."""
    if text is None:
        return ''
    t = unicodedata.normalize('NFKC', str(text)).casefold()
    return ' '.join(t.split()).strip(_STRIP)
def shots_text(shots) -> str:
    """Format demonstrations prepended to every generated answer (evaluation, readouts, self-labels), so that
    answer format and knowledge are not confounded. They come from rows no stream or pool uses."""
    return ''.join(f'Q: {q.strip()}\nA: {a.strip()}\n' for q, a in shots)
def fmt_prompt(question: str, context: str = '') -> str:
    return f'{context}Q: {question.strip()}\nA:'
def context_with(shots: str, records: list[tuple[str, str]], picked: list[int]) -> str:
    """Format shots, then the picked records with the most similar last."""
    return shots + ''.join(f'Q: {records[i][0].strip()}\nA: {records[i][1].strip()}\n' for i in reversed(picked))

@dataclass
class GenOut:
    text: str
    n_gen: int
    fired: tuple            # sorted (entry, region) pairs; region 0 context, 1 question, 2 decode


class FixedShapeGen:
    """Greedy generation in fixed-shape batches. `loggers` are objects with a `log` attribute (list or None) and a
    `_fwd` counter, e.g. the KT LoggedEditor and the GRACE hook; their records are parsed per row."""

    def __init__(self, wm, widths=(96, 128, 192, 256, 384), batch: int = 64, max_new: int = 24,
                 dummy: str = 'Q: ?\nA:'):
        self.wm, self.widths, self.batch, self.max_new = wm, tuple(sorted(widths)), int(batch), int(max_new)
        self.dummy = wm.tok.encode(dummy, add_special_tokens=False)
        if len(self.dummy) > self.widths[0]:
            raise ValueError('dummy prompt longer than the smallest width')
        self.loggers: list = []

    def width(self, n: int) -> int:
        for w in self.widths:
            if n <= w:
                return w
        raise ValueError(f'prompt of {n} tokens exceeds the largest width {self.widths[-1]}')

    @torch.no_grad()
    def generate(self, prompts: list[list[int]], nctx: list[int] | None = None) -> list[GenOut]:
        """prompts: token ids per item; nctx: context tokens per item (for the firing regions)."""
        nctx = nctx or [0] * len(prompts)
        out: list[GenOut | None] = [None] * len(prompts)
        by_w: dict[int, list[int]] = {}
        for i, ids in enumerate(prompts):
            by_w.setdefault(self.width(len(ids)), []).append(i)
        for w in sorted(by_w):
            idx = by_w[w]
            for s in range(0, len(idx), self.batch):
                part = idx[s:s + self.batch]
                res = self._batch([prompts[i] for i in part], w, [nctx[i] for i in part])
                for i, r in zip(part, res):
                    out[i] = r
        return out

    def _batch(self, seqs, width, nctx):
        wm = self.wm
        n_real = len(seqs)
        rows = list(seqs) + [self.dummy] * (self.batch - n_real)
        x = torch.full((self.batch, width), wm.pad, dtype=torch.long)
        mask = torch.zeros((self.batch, width), dtype=torch.long)
        for r, s in enumerate(rows):
            x[r, width - len(s):] = torch.tensor(s, dtype=torch.long)
            mask[r, width - len(s):] = 1
        x, mask = x.to(wm.device), mask.to(wm.device)
        for lg in self.loggers:
            lg.log, lg._fwd = [], 0
        try:
            gen = self._greedy(x, mask, n_real)
        finally:
            logs = []
            for lg in self.loggers:
                logs.append(lg.log)
                lg.log = None
        lens = [len(s) for s in seqs]
        gl = [len(g) for g in gen]
        fired = [set() for _ in seqs]
        for log in logs:
            for r, pair in relevant(log or [], width, lens, nctx, gl):
                fired[r].add(pair)
        return [GenOut(wm.tok.decode(g, skip_special_tokens=True).split('\n', 1)[0].strip(), len(g),
                       tuple(sorted(f))) for g, f in zip(gen, fired)]

    def _greedy(self, x, mask, n_real):
        wm = self.wm
        n = x.shape[0]
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        out = wm.model(input_ids=x, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
        wm.costs['forward'] += 1
        wm.costs['prompt_tokens'] += float(mask[:n_real].sum())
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
            wm.costs['forward'] += 1
            cache, logits = out.past_key_values, out.logits[:, -1].float()
        wm.costs['generated_tokens'] += sum(map(len, gen))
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


