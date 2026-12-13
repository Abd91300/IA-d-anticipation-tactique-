"""Modèle séquentiel de prédiction de la prochaine action.

Réimplémentation légère dans l'esprit de Seq2Event (Simpson et al., KDD 2022) : chaque action
du contexte est plongée dans un vecteur (type, zone d'arrivée, résultat, même équipe ou non,
coordonnées, délai), la séquence passe dans un encodeur Transformer, et la sortie prédit la
loi jointe (type, zone d'arrivée) de l'action suivante. Ce n'est pas une reproduction des
résultats de l'article : la cible, les données et le protocole sont ceux de ce projet.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config
from .dataset import sort_actions, zone_of


class SequenceData:
    """Tableaux par action, dans l'ordre de jeu, à partir desquels on assemble les contextes."""

    def __init__(self, actions: pd.DataFrame, length: int = config.SEQ_LENGTH,
                 frames: pd.DataFrame | None = None):
        a = sort_actions(actions)
        self.length = length
        # Résumés des images 360, une ligne par action (optionnel). Distances ramenées à ~1.
        self.frames = None
        if frames is not None:
            from .frames import PRESSURE
            scale = np.ones(frames.shape[1], dtype=np.float32)
            for name in ("near_opp", "near_mate"):
                scale[frames.columns.get_loc(name)] = 10.0
            self.frames = frames.to_numpy(dtype=np.float32) / scale
        self.n_cont = 5 + (0 if frames is None else frames.shape[1])
        self.n_types = int(a.type_id.max()) + 1
        self.n_results = int(a.result_id.max()) + 1
        self.type = a.type_id.to_numpy()
        self.result = a.result_id.to_numpy()
        self.team = a.team_id.to_numpy()
        self.xy = a[["start_x", "start_y", "end_x", "end_y"]].to_numpy(dtype=np.float32)
        self.time = a.time_seconds.to_numpy(dtype=np.float32)
        self.group = (a.game_id.astype(str) + "_" + a.period_id.astype(str)).factorize()[0]

    def batch(self, rows: np.ndarray) -> dict[str, torch.Tensor]:
        """Contexte des `length` actions qui précèdent chaque ligne cible, complété à gauche."""
        offsets = np.arange(-self.length, 0)
        idx = rows[:, None] + offsets[None, :]
        safe = np.clip(idx, 0, None)
        mask = (idx >= 0) & (self.group[safe] == self.group[rows][:, None])
        same = self.team[safe] == self.team[rows][:, None]

        xy = self.xy[safe].copy()
        flip = ~same
        xy[..., 0] = np.where(flip, config.PITCH_LENGTH - xy[..., 0], xy[..., 0])
        xy[..., 2] = np.where(flip, config.PITCH_LENGTH - xy[..., 2], xy[..., 2])
        xy[..., 1] = np.where(flip, config.PITCH_WIDTH - xy[..., 1], xy[..., 1])
        xy[..., 3] = np.where(flip, config.PITCH_WIDTH - xy[..., 3], xy[..., 3])
        zone = zone_of(xy[..., 2], xy[..., 3])
        xy = xy / np.array([config.PITCH_LENGTH, config.PITCH_WIDTH] * 2, dtype=np.float32)

        # Délai entre une action du contexte et la suivante du contexte (jamais la cible).
        nxt = np.clip(safe + 1, 0, len(self.time) - 1)
        dt = np.clip(self.time[nxt] - self.time[safe], 0, 60) / 10.0
        dt[:, -1] = 0.0

        parts = [xy, dt[..., None]]
        if self.frames is not None:
            from .frames import for_team
            parts.append(for_team(self.frames[safe], same))
        cont = np.concatenate(parts, axis=-1).astype(np.float32)
        cont[~mask] = 0.0
        return {
            "type": torch.from_numpy(np.where(mask, self.type[safe] + 1, 0)),
            "zone": torch.from_numpy(np.where(mask, zone + 1, 0)),
            "result": torch.from_numpy(np.where(mask, self.result[safe] + 1, 0)),
            "same": torch.from_numpy(np.where(mask, same.astype(int) + 1, 0)),
            "cont": torch.from_numpy(cont),
            "pad": torch.from_numpy(~mask),
        }


class NextActionModel(nn.Module):
    def __init__(self, n_types: int, n_results: int, n_classes: int, length: int, n_cont: int = 5,
                 dim: int = 64, heads: int = 4, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.type_emb = nn.Embedding(n_types + 1, dim, padding_idx=0)
        self.zone = nn.Embedding(config.N_ZONES + 1, dim, padding_idx=0)
        self.result = nn.Embedding(n_results + 1, dim, padding_idx=0)
        self.same = nn.Embedding(3, dim, padding_idx=0)
        self.cont = nn.Linear(n_cont, dim)
        self.position = nn.Parameter(torch.zeros(length, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_classes))

    def forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        x = (self.type_emb(b["type"]) + self.zone(b["zone"]) + self.result(b["result"])
             + self.same(b["same"]) + self.cont(b["cont"]) + self.position)
        # La dernière position est toujours une vraie action : elle sert de résumé.
        return self.head(self.encoder(x, src_key_padding_mask=b["pad"])[:, -1])


class Sequential:
    """Même interface que les baselines : fit(train, seed) puis predict_proba(test)."""

    def __init__(self, n_classes: int, data: SequenceData, batch_size: int = 512, lr: float = 2e-3):
        self.n_classes, self.data, self.batch_size, self.lr = n_classes, data, batch_size, lr

    def _logits(self, rows: np.ndarray) -> torch.Tensor:
        return self.model_(self.data.batch(rows))

    def _loss(self, examples: pd.DataFrame) -> float:
        self.model_.eval()
        rows, y = examples.action_row.to_numpy(), torch.from_numpy(examples.y.to_numpy())
        total = 0.0
        with torch.no_grad():
            for i in range(0, len(rows), 4096):
                total += nn.functional.cross_entropy(self._logits(rows[i:i + 4096]), y[i:i + 4096], reduction="sum").item()
        return total / len(rows)

    def fit(self, train: pd.DataFrame, seed: int = 0) -> "Sequential":
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        # Arrêt anticipé sur des matchs entiers retirés de l'entraînement, jamais sur le test.
        games = np.array(sorted(train.game_id.unique()))
        held = set(rng.choice(games, size=min(config.SEQ_VALID_MATCHES, len(games) // 5), replace=False).tolist())
        valid, fit = train[train.game_id.isin(held)], train[~train.game_id.isin(held)]

        d = self.data
        self.model_ = NextActionModel(d.n_types, d.n_results, self.n_classes, d.length, d.n_cont)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=0.01)
        rows, y = fit.action_row.to_numpy(), torch.from_numpy(fit.y.to_numpy())
        best, best_state, stale = float("inf"), None, 0
        for epoch in range(config.SEQ_EPOCHS):
            self.model_.train()
            order = rng.permutation(len(rows))
            for i in range(0, len(order), self.batch_size):
                pick = order[i:i + self.batch_size]
                loss = nn.functional.cross_entropy(self._logits(rows[pick]), y[pick])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                optimizer.step()
            score = self._loss(valid)
            if score < best - 1e-4:
                best, stale = score, 0
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
            else:
                stale += 1
                if stale >= config.SEQ_PATIENCE:
                    break
        self.model_.load_state_dict(best_state)
        self.epochs_ = epoch + 1
        return self

    def predict_proba(self, test: pd.DataFrame) -> np.ndarray:
        self.model_.eval()
        rows = test.action_row.to_numpy()
        out = []
        with torch.no_grad():
            for i in range(0, len(rows), 4096):
                out.append(torch.softmax(self._logits(rows[i:i + 4096]), dim=1).numpy())
        return np.concatenate(out).astype(np.float64)
