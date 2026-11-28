"""Second-pass token attention interface; does not schedule token extraction."""
from __future__ import annotations

from .heads import HeadConfig, QueryAttention


class TokenAttentionProbe(QueryAttention):
    """Accept batched [B,T,N_tokens,D]; use 1--4 learned queries.

    ``return_attention=True`` yields [B,T,N_tokens] for one query and
    [B,Q,T,N_tokens] otherwise. A single clip [T,N_tokens,D] is also accepted;
    outputs then omit the batch axis. Parameters do not depend on T or N_tokens.
    """
    def __init__(self, input_dim: int, num_queries: int = 1, *, hidden_dim: int = 256,
                 attention_dim: int = 256, dropout: float = 0.4):
        super().__init__(input_dim, HeadConfig(name="R4", num_queries=num_queries,
                         hidden_dim=hidden_dim, attention_dim=attention_dim, dropout=dropout))

    def forward(self, x, return_attention=False):
        if x.ndim not in (3, 4):
            raise ValueError("R4 expects [T,N_tokens,D] or [B,T,N_tokens,D]")
        single = x.ndim == 3
        result = super().forward(x.unsqueeze(0) if single else x,
                                 return_attention=return_attention)
        if not single:
            return result
        return (result[0][0], result[1][0]) if return_attention else result[0]


class TokenFeatureStore:
    """Second-pass input contract: one selected (layer,sigma), variable token count.

    No feature extraction, training or queue work occurs on construction. Clips
    are loaded individually so full-token arrays never accumulate on the GPU.
    """
    def __init__(self, directory, expected_protocol_hash=None):
        from pathlib import Path
        self.directory = Path(directory)
        self.expected_protocol_hash = expected_protocol_hash

    def load_clip(self, clip_id):
        import json
        import numpy as np
        if '/' in clip_id or '\\' in clip_id or clip_id in {'.', '..'}:
            raise ValueError('clip_id must be a filename component')
        with np.load(self.directory / f'{clip_id}.npz', allow_pickle=False) as archive:
            tokens = archive['feat_tokens']
            if tokens.ndim != 3 or min(tokens.shape) < 1 or tokens.dtype != np.float16:
                raise ValueError('R4 requires float16 feat_tokens (T,N,D)')
            if not np.isfinite(tokens).all():
                raise ValueError('R4 tokens contain NaN/Inf')
            raw = archive['meta_json'].item()
            meta = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
            if self.expected_protocol_hash is not None and meta.get('protocol_hash') != self.expected_protocol_hash:
                raise ValueError('R4 selected-token protocol hash mismatch')
            return tokens, meta


def r4_protocol_interface(frame, splits, dataset, seed):
    """Expose exactly the first-pass frozen outer and grouped inner fold sets.

    The caller must fit standardization/PCA on each inner training fold, select
    query count and head hyperparameters there, then use fixed-epoch outer refit
    and training-inner-OOF Youden thresholds. No second-pass run is launched here.
    """
    from .cv import frozen_folds, inner_folds
    outer = frozen_folds(frame, splits, f'{dataset}/sgkf5_seed{seed}')
    return [dict(fold=k, train=train, test=test,
                 inner=inner_folds(frame.iloc[train].reset_index(drop=True), seed=seed*100+k))
            for k, train, test in outer]


def r4_head_candidates():
    """Frozen second-pass head grid; layer/sigma come from first-pass selection."""
    return [HeadConfig(name='R4', num_queries=q, hidden_dim=h, dropout=p)
            for q in (1,2,3,4) for h in (128,256) for p in (.3,.5)]
