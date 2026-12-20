"""The recursive SoC filter.

A causal transformer encodes 10 s tokens of (V, C-rate, T). Each token attends to itself
and the 59 before it (10 minutes), with ALiBi-style distance penalties instead of position
embeddings, so the same model runs on a 40-minute training window or a 4-hour file.
A small head then corrects coulomb counting one token at a time:

    SoC_k = SoC_{k-1} - sum(I dt) / Q_nom + delta_max * tanh(g(h_k, SoC, V residual, dOCV/dSoC))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

TOKEN_S = 10
HISTORY_TOKENS = 60


def ocv_lookup(soc, table):
    """OCV and dOCV/dSoC at soc (B,) from (B, 101) tables on a uniform grid; linear, extrapolating past the ends."""
    n = table.shape[1] - 1
    x = soc * n
    i = x.detach().floor().clamp(0, n - 1).long()[:, None]
    lo, hi = table.gather(1, i)[:, 0], table.gather(1, i + 1)[:, 0]
    return lo + (hi - lo) * (x - i[:, 0]), (hi - lo) * n


class Block(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x, bias):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x))


class Encoder(nn.Module):
    def __init__(self, d_model=128, n_layers=4, n_heads=4):
        super().__init__()
        self.embed = nn.Linear(3 * TOKEN_S, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        # one distance penalty per head, from steep (recent tokens) to nearly flat
        self.register_buffer("slopes", 2.0 ** (-8.0 * torch.arange(1, n_heads + 1) / n_heads))

    def forward(self, x):
        """x: (B, seconds, 3) normalized inputs, seconds a multiple of 10. Returns (B, tokens, d_model)."""
        B, S, _ = x.shape
        tokens = x.reshape(B, S // TOKEN_S, 3 * TOKEN_S)
        L = tokens.shape[1]
        pos = torch.arange(L, device=x.device)
        dist = (pos[:, None] - pos[None, :]).float()
        allowed = (dist >= 0) & (dist < HISTORY_TOKENS)
        bias = torch.where(allowed, -self.slopes[:, None, None] * dist, float("-inf"))[None]
        h = self.embed(tokens)
        for block in self.blocks:
            h = block(h, bias)
        return self.ln(h)


class TokenMeans(nn.Module):
    """Ablation encoder: just each token's mean (V, C-rate, T). With head_kind "linear" the
    filter is a learned linear observer, a gain on the OCV residual plus a resistance term."""
    def forward(self, x):
        B, S, _ = x.shape
        return x.reshape(B, S // TOKEN_S, TOKEN_S, 3).mean(2)


class RawTokens(nn.Module):
    """Ablation encoder: none. The head sees each token's 30 raw values, so any memory of
    the current history has to live in the GRU head."""
    def forward(self, x):
        B, S, _ = x.shape
        return x.reshape(B, S // TOKEN_S, 3 * TOKEN_S)


class GRUEncoder(nn.Module):
    """Ablation encoder: a causal GRU of about the transformer's size in place of attention.
    Unlike the transformer it isn't limited to 10 minutes of history."""
    def __init__(self, d_model=256, n_layers=2):
        super().__init__()
        self.embed = nn.Linear(3 * TOKEN_S, d_model)
        self.gru = nn.GRU(d_model, d_model, n_layers, batch_first=True)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x):
        B, S, _ = x.shape
        # the ROCm build for gfx1032 can't compile MIOpen's RNN kernels; use torch's own GRU
        with torch.backends.cudnn.flags(enabled=False):
            return self.ln(self.gru(self.embed(x.reshape(B, S // TOKEN_S, 3 * TOKEN_S)))[0])


class SocFilter(nn.Module):
    def __init__(self, encoder, d_model=128, delta_max_per_s=0.0005, head_kind="mlp", circuit_features=True,
                 feedback=True, eps_max=0.25):
        """head_kind "mlp" sees one token at a time. "gru" carries a hidden state across tokens,
        like KalmanNet's learned gain, so it can tell a residual that has been biased for
        minutes (a wrong circuit model) from a real SoC error. With circuit_features off, the
        residual is measured voltage minus OCV, with no fitted resistances: the encoder has to
        learn the overpotential from the current history itself.

        Ablations: head_kind "linear" maps the features straight to the correction (no hidden
        layer). feedback=False is the open-loop "absolute" head from the plan: coulomb counting
        from soc0 plus eps_max * tanh(g), where g sees the residual at the coulomb-counted SoC,
        so the correction never feeds back into the state."""
        super().__init__()
        self.encoder = encoder
        self.head_kind = head_kind
        self.circuit_features = circuit_features
        self.feedback, self.eps_max = feedback, eps_max
        if head_kind == "gru":
            self.cell = nn.GRUCell(d_model + 3, 64)
        elif head_kind == "mlp":
            self.mlp = nn.Sequential(nn.Linear(d_model + 3, 64), nn.GELU())
        self.out = nn.Linear(d_model + 3 if head_kind == "linear" else 64, 1)
        nn.init.zeros_(self.out.weight)  # start as plain coulomb counting
        nn.init.zeros_(self.out.bias)
        self.delta_max = delta_max_per_s * TOKEN_S

    def forward(self, batch, start_token):
        """Run the filter from start_token to the end of the window.

        batch["soc0"] is the estimate at the end of the second before start_token. Returns the
        per-second SoC estimate from start_token on, and per token the correction, the
        voltage residual after the correction and the OCV slope there (for the losses).
        """
        h = self.encoder(batch["x"])
        B, L, _ = h.shape
        dsoc = batch["dsoc"].view(B, L, TOKEN_S)  # coulomb-count decrement in each second
        vpart = batch["vpart"] if self.circuit_features else batch["vtok"]
        table = batch["ocv"]
        soc = batch["soc0"]
        socs, deltas, resid, slopes = [], [], [], []
        hid = h.new_zeros(B, 64)
        offset = soc.new_zeros(B)  # open loop only: the current correction to coulomb counting
        for k in range(start_token, L):
            within = soc[:, None] - dsoc[:, k].cumsum(1)
            soc_pre = within[:, -1]
            ocv, slope = ocv_lookup(soc_pre, table)
            feats = torch.cat([h[:, k], soc_pre[:, None], ((vpart[:, k] - ocv) / 0.05)[:, None], slope[:, None]], 1)
            if self.head_kind == "linear":
                g = self.out(feats)[:, 0]
            else:
                hid = self.cell(feats, hid) if self.head_kind == "gru" else self.mlp(feats)
                g = self.out(hid)[:, 0]
            if self.feedback:
                delta = self.delta_max * torch.tanh(g)
                soc = soc_pre + delta
                est = soc
                socs.append(torch.cat([within[:, :-1], est[:, None]], 1))  # the correction lands on the token's last second
            else:  # soc stays the pure coulomb count; the estimate is soc + offset
                new_offset = self.eps_max * torch.tanh(g)
                delta = new_offset - offset
                socs.append(torch.cat([within[:, :-1] + offset[:, None], (soc_pre + new_offset)[:, None]], 1))
                offset, soc = new_offset, soc_pre
                est = soc + offset
            ocv_post, slope_post = ocv_lookup(est, table)
            deltas.append(delta)
            resid.append(vpart[:, k] - ocv_post)
            slopes.append(slope_post)
        return {"soc": torch.cat(socs, 1), "delta": torch.stack(deltas, 1),
                "v_resid": torch.stack(resid, 1), "slope": torch.stack(slopes, 1)}
