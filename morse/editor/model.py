"""Inference-only Transformer SMILES VAE used by the released editor checkpoints."""
import math
import pandas as pd
import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader



class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):  # x: (batch, seq, d_model)
        return x + self.pe[:, : x.size(1)]


class TransformerSmilesVAE(nn.Module):
    def __init__(self, vocab_size, hidden_size, latent_size, sos_idx, eos_idx, pad_idx,
                 num_layers=3, dropout=0.1, device=None, filepath_config=None,
                 nhead=4, dim_feedforward=None, max_len=128, n_mem=4,
                 use_projection=False, projection_size=128,
                 logvar_min=-6.0, logvar_max=6.0, mean_clamp=None):
        super().__init__()
        self.logvar_min = logvar_min
        self.logvar_max = logvar_max
        self.mean_clamp = mean_clamp
        # raw assignments (any of these may be None when reconstructing from a config file)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size          # == d_model
        self.latent_size = latent_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.max_len = max_len
        self.n_mem = n_mem
        self.use_projection = use_projection
        self.projection_size = projection_size
        self.device = torch.device("cpu") if device is None else device

        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        self.pad_idx = pad_idx

        if filepath_config is not None:
            self.load_config(filepath_config)   # fills vocab/hidden/latent/layers/nhead/dim_ff/... from disk

        # derived defaults (safe now that load_config, if any, has run)
        if self.dim_feedforward is None:
            self.dim_feedforward = 4 * self.hidden_size

        d = self.hidden_size
        # --- shared embedding + positions ---
        self.embedding = nn.Embedding(self.vocab_size, d, padding_idx=self.pad_idx)
        self.pos_enc = SinusoidalPositionalEncoding(d, max_len=max(self.max_len, 512))
        self.emb_scale = math.sqrt(d)
        self.emb_dropout = nn.Dropout(self.dropout)

        # --- encoder ---
        enc_layer = nn.TransformerEncoderLayer(d, self.nhead, self.dim_feedforward,
                                               dropout=self.dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, self.num_layers)
        # attention pooling over encoder states (learned query)
        self.pool_query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool_attn = nn.MultiheadAttention(d, self.nhead, dropout=self.dropout, batch_first=True)
        self.hidden2mean = nn.Linear(d, self.latent_size)
        self.hidden2logvar = nn.Linear(d, self.latent_size)

        # --- decoder ---
        self.z_to_mem = nn.Linear(self.latent_size, self.n_mem * d)   # latent memory tokens
        self.z_film = nn.Linear(self.latent_size, d)                  # additive per-position conditioning
        dec_layer = nn.TransformerDecoderLayer(d, self.nhead, self.dim_feedforward,
                                               dropout=self.dropout, activation="gelu",
                                               batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, self.num_layers)
        self.output2vocab = nn.Linear(d, self.vocab_size)
        self.output2vocab.weight = self.embedding.weight  # weight tying

        # --- optional contrastive projection head (OFF for E1) ---
        if self.use_projection:
            self.projection = nn.Sequential(
                nn.Linear(self.latent_size, 256), nn.ReLU(),
                nn.Linear(256, self.projection_size))

        self.to(self.device)

    # ------------------------------------------------------------------ #
    # Core encode / decode
    # ------------------------------------------------------------------ #
    def _pad_mask(self, tokens):
        return tokens == self.pad_idx  # (batch, seq) True where padded

    def encode(self, tokens):
        """tokens: (batch, seq) -> mean, logvar (batch, latent)."""
        pad_mask = self._pad_mask(tokens)
        x = self.emb_dropout(self.pos_enc(self.embedding(tokens) * self.emb_scale))
        h = self.encoder(x, src_key_padding_mask=pad_mask)      # (b, seq, d)
        q = self.pool_query.expand(tokens.size(0), -1, -1)          # (b, 1, d)
        pooled, _ = self.pool_attn(q, h, h, key_padding_mask=pad_mask)  # (b, 1, d)
        pooled = pooled.squeeze(1)                                  # (b, d)
        mean = self.hidden2mean(pooled)
        if self.mean_clamp is not None:                             # hard backstop vs runaway
            mean = mean.clamp(-self.mean_clamp, self.mean_clamp)
        # Clamp logvar so exp(0.5*logvar) in sampling / exp(logvar) in the Frechet & KL
        # terms cannot overflow. Without this, a pure-reconstruction stage (no KL, no
        # contractive to constrain the latent) lets logvar drift until exp() -> inf ->
        # NaN under bf16. std stays in [exp(-3), exp(3)] = [0.05, 20].
        logvar = self.hidden2logvar(pooled).clamp(self.logvar_min, self.logvar_max)
        return mean, logvar

    def sampling(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mean


    # ------------------------------------------------------------------ #
    # Generation (mirrors SmilesAutoencoder.predict / molecular_transform)
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def predict(self, smiles, length=None, max_seqlen=128, greedy=False, num_beams=1):
        """smiles: (batch, seq) source tokens -> generated token ids. `num_beams=1`
        (default): (batch, max_seqlen). `num_beams>1`: (batch * num_beams, max_seqlen)
        — see `decode_from_z`'s docstring, this just forwards its return shape.

        Autoregressive decoding conditioned on z ~ N(mean_src, sigma_src): encode
        source, sample z, then grow the target one token at a time (no KV cache;
        the whole prefix is re-fed each step). The returned rows start with sos and
        stop at eos; reference dataset.decode() strips sos/eos and ignores anything
        after the first eos.
        """
        self.eval()
        smiles = smiles.to(self.device)
        mean, logvar = self.encode(smiles)
        z = self.sampling(mean, logvar)
        return self.decode_from_z(z, max_seqlen=max_seqlen, greedy=greedy,
                                  num_beams=num_beams).cpu().numpy()

    def decode_from_z(self, z, max_seqlen=128, greedy=False, num_beams=1):
        """Autoregressively decode token ids conditioned on a GIVEN latent z (batch, latent).
        Used by predict(). Honors whatever LoRA adapters are currently active on the
        decoder and latent-conditioning layers.

        `num_beams=1` (default) is byte-for-byte the original COMA-comparable path
        (greedy argmax or multinomial sampling, see module docstring) — untouched, so
        every published benchmark result stays reproducible. Returns a (batch,
        max_seqlen) tensor in this case.

        `num_beams>1` is an opt-in beam-search mode:
        search WITHIN each row's own `z`, returning ALL `num_beams` hypotheses per row
        — a (batch * num_beams, max_seqlen) tensor, row i's beams at
        `[i*num_beams : (i+1)*num_beams]` — not collapsed to one winner, see
        `_decode_from_z_beam`'s docstring for why. This replaces rather than composes
        with `molecular_transform`'s K-tiling (independent z-sampling): a caller
        wanting beam-search diversity passes one `z` per source (not K), see
        `molecular_transform`'s docstring."""
        if num_beams <= 1:
            b = z.size(0)
            mem = self.z_to_mem(z).view(b, self.n_mem, self.hidden_size)
            film = self.z_film(z).unsqueeze(1)
            generated = torch.full((b, 1), self.sos_idx, dtype=torch.long, device=self.device)
            finished = torch.zeros(b, dtype=torch.bool, device=self.device)
            for _ in range(max_seqlen - 1):
                x = self.embedding(generated) * self.emb_scale + film
                x = self.pos_enc(x)
                causal = nn.Transformer.generate_square_subsequent_mask(generated.size(1), device=self.device)
                out = self.decoder(x, mem, tgt_mask=causal)
                logits = self.output2vocab(out[:, -1])  # (b, vocab)
                if greedy:
                    nxt = logits.argmax(-1, keepdim=True)
                else:
                    nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
                generated = torch.cat([generated, nxt], dim=1)
                finished = finished | (nxt.squeeze(1) == self.eos_idx)
                if finished.all():
                    break

            outs = torch.full((b, max_seqlen), self.pad_idx, dtype=torch.long, device=self.device)
            L = min(generated.size(1), max_seqlen)
            outs[:, :L] = generated[:, :L]
            return outs

        return self._decode_from_z_beam(z, max_seqlen=max_seqlen, num_beams=num_beams)

    def _decode_from_z_beam(self, z, max_seqlen=128, num_beams=2):
        """Beam search, `num_beams` hypotheses per row of `z`, no KV-cache (the whole
        growing prefix is re-fed through the decoder every step, same as the
        `num_beams=1` path — see that method's docstring; this is why beam search here
        costs a genuine `num_beams`x, not the near-free multiplier it would be with a
        cache). Standard beam-search mechanics, adapted to this decoder's shape:

        - Every row is expanded into `num_beams` hypothesis slots up front
          (`repeat_interleave`); only the first slot starts at cumulative log-prob 0,
          the rest at -inf, so step 1 can only pick from ONE real starting point (the
          usual trick to stop beam search fanning out num_beams^2 ways on the first
          token).
        - A finished (eos-hit) beam is force-extended with a single 0-log-prob `pad`
          token each further step instead of competing on real vocab tokens — its
          cumulative log-prob freezes and its token sequence stops changing, but it
          still occupies a slot so it can win against beams that haven't finished yet.

        Returns a (b * num_beams, max_seqlen) tensor: ALL `num_beams` surviving
        hypotheses per input row, grouped consecutively (row i's beams are
        `[i*num_beams : (i+1)*num_beams]`) — not collapsed to a single winner. This is
        deliberate, not just "not implemented yet": collapsing internally by log-prob
        would pick each row's winner by sequence likelihood, but `step_env`'s candidate
        ranking (see agent.py) is supposed to pick by the actual multi-objective
        `reward_fn` — log-prob and reward are only loosely
        correlated, so discarding the other `num_beams-1` hypotheses before reward ever
        saw them would waste the exact compute beam search pays for (no KV-cache means
        every extra beam is a genuine additional decode pass, not a cheap one). Leaving
        the collapse to the caller lets `molecular_transform` return exactly these
        `num_beams` rows per source as its candidate pool (in place of K, not on top of
        it — see its docstring), so the reward-based ranking downstream sees every
        hypothesis, not just the log-prob-preferred one."""
        b = z.size(0)
        mem = self.z_to_mem(z).view(b, self.n_mem, self.hidden_size)
        film = self.z_film(z).unsqueeze(1)
        mem_beam = mem.repeat_interleave(num_beams, dim=0)
        film_beam = film.repeat_interleave(num_beams, dim=0)

        B = b * num_beams
        generated = torch.full((B, 1), self.sos_idx, dtype=torch.long, device=self.device)
        finished = torch.zeros(B, dtype=torch.bool, device=self.device)
        beam_logp = torch.full((B,), float("-inf"), device=self.device)
        beam_logp[0::num_beams] = 0.0

        for _ in range(max_seqlen - 1):
            x = self.embedding(generated) * self.emb_scale + film_beam
            x = self.pos_enc(x)
            causal = nn.Transformer.generate_square_subsequent_mask(generated.size(1), device=self.device)
            out = self.decoder(x, mem_beam, tgt_mask=causal)
            logits = self.output2vocab(out[:, -1])          # (B, vocab)
            vocab_size = logits.size(-1)
            step_logp = torch.log_softmax(logits, dim=-1)
            step_logp[finished] = float("-inf")
            step_logp[finished, self.pad_idx] = 0.0

            cand_logp = (beam_logp.unsqueeze(1) + step_logp).view(b, num_beams * vocab_size)
            top_logp, top_idx = cand_logp.topk(num_beams, dim=-1)      # (b, num_beams) each
            parent_beam = top_idx // vocab_size
            token_idx = top_idx % vocab_size

            reorder = (torch.arange(b, device=self.device).unsqueeze(1) * num_beams
                      + parent_beam).view(-1)                          # (B,) indices into old B rows
            generated = generated[reorder]
            finished = finished[reorder]
            nxt = token_idx.view(-1, 1)
            generated = torch.cat([generated, nxt], dim=1)
            finished = finished | (nxt.squeeze(1) == self.eos_idx)
            beam_logp = top_logp.view(-1)

            if finished.all():
                break

        outs = torch.full((B, max_seqlen), self.pad_idx, dtype=torch.long, device=self.device)
        L = min(generated.size(1), max_seqlen)
        outs[:, :L] = generated[:, :L]
        return outs

    def molecular_transform(self, dataset, K=20, use_tqdm=True, greedy=False,
                            batch_sources=32, num_beams=1):
        """Translate every source. `num_beams=1` (default, unchanged): each source is
        tiled K times and the whole (batch_sources * K) block is decoded in parallel
        (K independent z-samples, the original multinomial-sampling diversity
        mechanism) — output rows grouped by source with exactly K consecutive rows
        each, as evaluate_metric expects.

        `num_beams>1`: `K` is unused — beam search replaces independent z-sampling as
        the diversity mechanism instead of stacking with it. Independently sampled z's diverge in
        which *direction* they edit toward, so K's per-z sampling diversity and
        num_beams' per-z decoding-path diversity aren't the same axis composed
        together here — this call picks one). One z per source, its beam search's
        `num_beams` hypotheses (see `decode_from_z`'s docstring on why they aren't
        collapsed to one) become that source's candidates — num_beams consecutive
        rows per source. Only `optimize()`'s reward-based ranking consumes this so
        far, evaluate_metric is never called with num_beams>1."""
        loader = DataLoader(dataset, batch_size=batch_sources, shuffle=False, drop_last=False)
        if use_tqdm:
            loader = tqdm.tqdm(loader, total=(len(dataset) + batch_sources - 1) // batch_sources)
        generated = []
        for batch in loader:
            srcs = list(batch["smiles_s"])
            tok = dataset.encode(srcs, batch["length_s"].max()).to(self.device)   # (B, seq)
            if num_beams <= 1:
                tok_in = tok.repeat_interleave(K, dim=0)                          # (B*K, seq), grouped
                per_src = K
            else:
                tok_in = tok                                                      # (B, seq); beam search supplies the diversity
                per_src = num_beams
            seqs = self.predict(tok_in, greedy=greedy, num_beams=num_beams)      # (B*per_src, max_seqlen)
            smis = dataset.decode(seqs)                                           # list len B*per_src
            for i, src in enumerate(srcs):
                src_clean = src[1:-1]  # strip sos/eos chars
                for j in range(per_src):
                    generated.append((src_clean, smis[i * per_src + j]))
        return pd.DataFrame.from_records(generated)

    # ------------------------------------------------------------------ #
    def load_model(self, path):
        self.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))

    def load_config(self, path):
        params = dict(l.rstrip().split(",") for l in open(path))
        self.vocab_size = int(params["VOCAB_SIZE"])
        self.hidden_size = int(params["HIDDEN_SIZE"])
        self.latent_size = int(params["LATENT_SIZE"])
        self.num_layers = int(params["NUM_LAYERS"])
        self.dropout = float(params["DROPOUT"])
        self.nhead = int(params["NHEAD"])
        self.dim_feedforward = int(params["DIM_FEEDFORWARD"])
        self.max_len = int(params["MAX_LEN"])
        self.n_mem = int(params["N_MEM"])
        self.sos_idx = int(params["SOS_IDX"])
        self.eos_idx = int(params["EOS_IDX"])
        self.pad_idx = int(params["PAD_IDX"])
        # optional (v2 projection head); absent in older configs -> defaults preserve v1 behavior
        self.use_projection = params.get("USE_PROJECTION", "False").strip() == "True"
        self.projection_size = int(params.get("PROJECTION_SIZE", self.projection_size))
