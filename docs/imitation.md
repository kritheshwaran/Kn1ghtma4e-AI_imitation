# Krith 700: personalised imitation

Goal: **play the move Krithesh would most likely play** - not the best move.
Mistakes are kept as training labels and are never corrected. Stockfish is not used and
the tactical layer (`tactics.py`) is **off by default** (`use_tactics=false`); it remains
only as an opt-in experiment.

## How it learns
1. `data_collection/chesscom.py` downloads your games; `training/pgn_parser.py` keeps only
   positions where **you** were to move (blunders included) and writes
   `data/processed/<user>_positions.jsonl`. Black positions are mirrored to White's
   point of view; predictions are mirrored back.
2. **Classifier (default, unchanged)** - `training/train_model.py`: one class per move
   string, 781 binary features. It can only choose moves it has seen.
3. **Ranker (experimental)** - `training/train_ranker.py`: scores every legal move from
   (position, move) features (17,664 features), so it can rate moves never seen in
   training. Safety/attack features are *inputs it may learn*, never filters.
   Saved separately in `models/krith_700/experiments/<name>/` with `config.json`; it
   refuses to overwrite an existing model.

## Importing new games / retraining (PowerShell, from `backend/`)
```powershell
python -m app.data_collection.chesscom        # download games
python -m app.training.pgn_parser             # build positions
python -m app.training.train_model            # original classifier (backup the old .joblib first)
python -m app.training.train_ranker --help    # experimental ranker
```
Never overwrite `models/krith_700/move_model.joblib` without a backup and a comparison.

## Evaluating (measured on held-out GAMES, seed 42, 20%)
```powershell
python -m app.evaluation.imitation --help   # top-1/top-3, by phase/colour/opening, rare vs common, calibration, paired test
python -m app.evaluation.replay --help      # model plays your side of held-out games; stops at first divergence
python -m app.evaluation.self_play --help   # supplementary only; drift is expected and is not proof
```
Replay: the model never sees the target move; results after the first divergence are
not a clean comparison. The evaluator refuses models whose training games overlap the
held-out games. For the original classifier it ASSUMES it was trained on the same
seed-42 split (it records no game ids) and prints a warning.

## Promoting the ranker
Only if the imitation report's verdict is "candidate clearly better" on held-out games:
```powershell
$env:KRITH_700_ENGINE = "ranker"
$env:KRITH_700_RANKER_FILE = "..\models\krith_700\experiments\<name>\model.joblib"
```
Otherwise keep the default classifier.

## No learned legal move
The API returns `fallback_used=true`, flag `no_learned_legal_move`, source
`fallback_unlearned`, with legal moves in a deterministic hash order (style-neutral). The
UI shows a notice that this move is not a style prediction.

## Whole app
```powershell
cd backend; .venv\Scripts\Activate.ps1; uvicorn app.main:app --reload --port 8000
cd frontend; npm install; npm run dev
```

## Manual browser test
`scripts/e2e_play_krith700.py` drives real games through the UI (White, Black, ranker,
missing model, fallback). It uses synthetic stand-in models, so it checks plumbing only.

## Limits
Linear model; no clock/rating/time-control context; FEN-only input (no move history);
replay stops at divergence; self-play drifts; Krith 1500 not trained.
