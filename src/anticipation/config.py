"""Paramètres figés du protocole. Toute modification se consigne dans docs/protocole-evaluation.md."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"

# StatsBomb Open Data : 1. Bundesliga 2023/2024 (34 matchs, tous de Bayer Leverkusen).
COMPETITION_ID = 9
SEASON_ID = 281
TEAM_ID = 904  # Bayer Leverkusen
TEAM_NAME = "Bayer Leverkusen"

# Terrain SPADL (mètres) et grille de zones d'arrivée : 4 bandes en longueur, 3 en largeur.
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
ZONES_X = 4
ZONES_Y = 3
N_ZONES = ZONES_X * ZONES_Y

# Protocole
HISTORY = 3          # nombre d'actions de contexte
N_FOLDS = 5          # validation croisée groupée par match
FOLD_SEED = 20261211 # graine du tirage des blocs, fixée une fois
SEEDS = (0, 1, 2)
N_BOOTSTRAP = 2000

# Modèle séquentiel
SEQ_LENGTH = 16      # actions de contexte vues par le modèle séquentiel
SEQ_EPOCHS = 25      # maximum ; arrêt anticipé sur des matchs de validation internes
SEQ_PATIENCE = 2
SEQ_VALID_MATCHES = 4
