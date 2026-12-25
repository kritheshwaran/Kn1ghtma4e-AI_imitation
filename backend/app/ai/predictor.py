"""Krith 700 move prediction.

DEFAULT (personalised imitation) path
-------------------------------------
1. The personal model scores moves in White's perspective (Black positions are
   mirrored before the model sees them and predictions are mirrored back).
   Engine "classifier" = the original SGDClassifier in
   models/krith_700/move_model.joblib. Engine "ranker" = the experimental move
   ranker (env KRITH_700_RANKER_FILE). Default engine: classifier.
2. Only legal moves are considered.
3. The model's ranking is returned as is. NOTHING overrides it: a legal but
   tactically poor move stays selectable, because the goal is to imitate the
   player, mistakes included.

FALLBACK POLICY (documented, explicit, never silent)
----------------------------------------------------
If the model has no learned legal move in a position, the response says so
(`fallback_used=true`, flag `no_learned_legal_move`) and lists the legal moves
with probability 0 and source `fallback_unlearned`, in a fixed pseudo-random
order derived from the position. That order is style-neutral and is NOT a
strength heuristic. The ranker engine avoids this case because it scores every
legal move.

OPTIONAL experiment (off by default)
------------------------------------
`use_tactics=True` enables the Phase 2 tactical layer (app.ai.tactics), which
demotes moves that lose material. It is kept for experimentation only.

The model files are only ever read, never written.
"""

import hashlib
import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import chess
import joblib
import numpy as np

from app.ai import tactics

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_FILE = Path(
    os.environ.get(
        "KRITH_700_MODEL_FILE",
        PROJECT_ROOT / "models" / "krith_700" / "move_model.joblib",
    )
)

ENGINES = ("classifier", "ranker")
DEFAULT_RANKER_FILE = (
    PROJECT_ROOT / "models" / "krith_700" / "experiments" / "ranker_v1" / "model.joblib"
)


def current_engine() -> str:
    """Selected personal-model engine (env KRITH_700_ENGINE, default classifier)."""
    engine = os.environ.get("KRITH_700_ENGINE", "classifier").strip().lower()
    if engine not in ENGINES:
        raise ModelLoadError(f"KRITH_700_ENGINE must be one of {ENGINES}, got '{engine}'.")
    return engine


def ranker_file() -> Path:
    return Path(os.environ.get("KRITH_700_RANKER_FILE", DEFAULT_RANKER_FILE))

MODEL_NAME = "Krith 700"
FEATURE_SIZE = 781

SOURCE_MODEL = "model"  # the classifier's own ranking
SOURCE_RANKER = "ranker"  # the experimental ranker's own ranking
SOURCE_TACTICS = "tactics_fallback"  # tactics-mode only: ordered by tactics, not by the model
SOURCE_UNLEARNED = "fallback_unlearned"  # model had no learned legal move (see FALLBACK POLICY)


class InvalidPositionError(Exception):
    pass


class ModelNotFoundError(Exception):
    pass


class ModelLoadError(Exception):
    """The model file exists but cannot be used (corrupt or incompatible)."""


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_artifact() -> dict:
    if not MODEL_FILE.exists():
        raise ModelNotFoundError(f"Model file not found: {MODEL_FILE}")

    try:
        artifact = joblib.load(MODEL_FILE)
    except Exception as exc:  # unpickling can fail in many ways
        raise ModelLoadError(
            f"Could not load {MODEL_FILE.name}: {exc}. If scikit-learn was "
            "upgraded, install the version the model was trained with "
            "(see backend/requirements.txt)."
        ) from exc

    # The training script saves a dict; also accept a bare estimator.
    if isinstance(artifact, dict):
        model = artifact.get("model")
        metadata = {k: v for k, v in artifact.items() if k != "model"}
    else:
        model, metadata = artifact, {}

    if model is None or not hasattr(model, "predict_proba"):
        raise ModelLoadError("Model artifact does not contain a predict_proba estimator.")

    declared_size = metadata.get("feature_size", FEATURE_SIZE)
    if declared_size != FEATURE_SIZE:
        raise ModelLoadError(
            f"Unexpected model feature size {declared_size}; expected {FEATURE_SIZE}."
        )

    n_features = getattr(model, "n_features_in_", FEATURE_SIZE)
    if n_features != FEATURE_SIZE:
        raise ModelLoadError(
            f"Model expects {n_features} input features; expected {FEATURE_SIZE}."
        )

    if not hasattr(model, "classes_") or len(model.classes_) == 0:
        raise ModelLoadError("Model has no learned move classes.")

    return {"model": model, "metadata": metadata}


def load_model():
    """Return the trained estimator (cached)."""
    return _load_artifact()["model"]


def clear_model_cache() -> None:
    _load_artifact.cache_clear()


def get_model_info() -> dict:
    """Describe the loaded model without running a prediction."""
    import sklearn

    artifact = _load_artifact()
    model = artifact["model"]
    return {
        "model_name": MODEL_NAME,
        "estimator": type(model).__name__,
        "classes": int(len(model.classes_)),
        "feature_size": FEATURE_SIZE,
        "username": artifact["metadata"].get("username"),
        "runtime_scikit_learn": sklearn.__version__,
        "file": MODEL_FILE.name,
    }


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def fen_to_features(fen: str) -> np.ndarray:
    try:
        board = chess.Board(fen)
    except (ValueError, TypeError) as exc:
        raise InvalidPositionError("Invalid FEN") from exc

    if not board.is_valid():
        raise InvalidPositionError("Invalid chess position")

    features = np.zeros(FEATURE_SIZE, dtype=np.uint8)

    # Piece-square features
    for square, piece in board.piece_map().items():
        if piece.color == chess.WHITE:
            piece_index = piece.piece_type - 1
        else:
            piece_index = piece.piece_type + 5

        features[square * 12 + piece_index] = 1

    # Side to move
    features[768] = int(board.turn == chess.WHITE)

    # Castling rights
    features[769] = int(board.has_kingside_castling_rights(chess.WHITE))
    features[770] = int(board.has_queenside_castling_rights(chess.WHITE))
    features[771] = int(board.has_kingside_castling_rights(chess.BLACK))
    features[772] = int(board.has_queenside_castling_rights(chess.BLACK))

    # En-passant file
    if board.ep_square is not None:
        features[773 + chess.square_file(board.ep_square)] = 1

    return features.reshape(1, FEATURE_SIZE)


# ---------------------------------------------------------------------------
# Raw model output (no tactics)
# ---------------------------------------------------------------------------

def _board_from_fen(fen: str) -> chess.Board:
    try:
        board = chess.Board(fen)
    except (ValueError, TypeError) as exc:
        raise InvalidPositionError("Invalid FEN") from exc

    if not board.is_valid():
        raise InvalidPositionError("Invalid chess position")
    return board


def _mirror_move(move: chess.Move) -> chess.Move:
    return chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        promotion=move.promotion,
    )


def model_move_probabilities(board: chess.Board, model=None) -> Dict[chess.Move, float]:
    """Model probability for each legal move the model has learned.

    Probabilities are renormalised across the learned legal moves. Legal moves
    the model never saw in training are absent from the result. Black positions
    are mirrored to White's perspective for the model and mapped back.
    """
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return {}

    if model is None:
        model = load_model()

    is_black = board.turn == chess.BLACK
    normalized_board = board.mirror() if is_black else board

    normalized_to_original: Dict[str, chess.Move] = {}
    for original_move in legal_moves:
        model_move = _mirror_move(original_move) if is_black else original_move
        normalized_to_original[model_move.uci()] = original_move

    features = fen_to_features(normalized_board.fen())
    probabilities = model.predict_proba(features)[0]
    classes = model.classes_

    result: Dict[chess.Move, float] = {}
    for move_uci, probability in zip(classes, probabilities):
        original_move = normalized_to_original.get(str(move_uci))
        if original_move is not None:
            result[original_move] = float(probability)

    total = sum(result.values())
    if total > 0:
        result = {move: p / total for move, p in result.items()}
    return result


def engine_probabilities(board: chess.Board, engine: str):
    """(probabilities, source label) for the selected personal-model engine."""
    if engine == "ranker":
        from app.ai.ranker import load_ranker

        try:
            ranker = load_ranker(ranker_file())
        except FileNotFoundError as exc:
            raise ModelNotFoundError(str(exc)) from exc
        except Exception as exc:
            raise ModelLoadError(str(exc)) from exc
        return ranker.probabilities(board), SOURCE_RANKER
    return model_move_probabilities(board), SOURCE_MODEL


def _unlearned_order(fen: str, moves):
    """Style-neutral, deterministic order for the unlearned fallback."""
    return sorted(
        moves, key=lambda m: hashlib.sha256(f"{fen}|{m.uci()}".encode()).hexdigest()
    )


# ---------------------------------------------------------------------------
# Combined prediction
# ---------------------------------------------------------------------------

@dataclass
class PredictionResult:
    predictions: List[dict]
    tactics_applied: bool
    fallback_used: bool  # True when the model had no prediction for any legal move
    model_candidates: int  # legal moves the model had an opinion on
    legal_moves: int
    flags: List[str] = field(default_factory=list)


def _entry(board: chess.Board, move: chess.Move, probability: float, source: str,
           assessment: Optional[tactics.MoveAssessment]) -> dict:
    entry = {
        "uci": move.uci(),
        "san": board.san(move),
        "probability": float(probability),
        "source": source,
    }
    if assessment is not None:
        entry["tactical_score"] = float(assessment.delta)
        entry["is_check"] = assessment.gives_check
        entry["is_capture"] = assessment.is_capture
        entry["flags"] = list(assessment.flags)
    return entry


def predict_moves_detailed(
    fen: str,
    top_k: int = 5,
    use_tactics: bool = False,
    tolerance: float = tactics.DEFAULT_TOLERANCE,
    engine: Optional[str] = None,
) -> PredictionResult:
    board = _board_from_fen(fen)
    legal_moves = list(board.legal_moves)

    if not legal_moves:
        return PredictionResult([], use_tactics, False, 0, 0)

    engine = engine or current_engine()
    ml, model_source = engine_probabilities(board, engine)

    # ----- personalised model only (DEFAULT): no override of any kind -----
    if not use_tactics:
        learned = sorted(
            ((m, p) for m, p in ml.items() if p > 0),
            key=lambda item: (-item[1], item[0].uci()),
        )
        if learned:
            predictions = [_entry(board, m, p, model_source, None) for m, p in learned[:top_k]]
            return PredictionResult(predictions, False, False, len(learned), len(legal_moves))
        ordered = _unlearned_order(fen, legal_moves)
        predictions = [_entry(board, m, 0.0, SOURCE_UNLEARNED, None) for m in ordered[:top_k]]
        return PredictionResult(
            predictions, False, True, 0, len(legal_moves),
            flags=["no_learned_legal_move"],
        )

    # ----- model + tactics -----
    assessments = tactics.assess_all_moves(board)
    best_delta = max(a.delta for a in assessments.values())

    safe = [m for m in legal_moves if best_delta - assessments[m].delta <= tolerance]
    unsafe = [m for m in legal_moves if m not in set(safe)]

    safe_ml = {m: ml[m] for m in safe if ml.get(m, 0.0) > 0.0}
    ml_total = sum(safe_ml.values())

    def tie_key(move: chess.Move):
        a = assessments[move]
        return (
            -a.delta,
            -tactics.fallback_preference(board, move),
            move.uci(),
        )

    flags: List[str] = []
    ordered_entries: List[dict] = []

    if ml_total > 0:
        # The personalised model decides among tactically safe moves.
        for move in sorted(safe_ml, key=lambda m: -safe_ml[m]):
            ordered_entries.append(
                _entry(board, move, safe_ml[move] / ml_total, model_source,
                       assessments[move])
            )
        # Safe moves the model never learned come next, probability 0.
        unseen_safe = sorted((m for m in safe if m not in safe_ml), key=tie_key)
        for move in unseen_safe:
            ordered_entries.append(
                _entry(board, move, 0.0, SOURCE_TACTICS, assessments[move])
            )
        fallback_used = False
        demoted_top = (
            ml and max(ml, key=ml.get) in unsafe
        )
        if demoted_top:
            flags.append("model_top_move_rejected_as_tactical_error")
    else:
        # The model has no prediction for any safe legal move.
        fallback_used = True
        flags.append("no_learned_safe_move_tactical_fallback")
        ranked = sorted(safe, key=tie_key)
        share = 1.0 / len(ranked)
        for move in ranked:
            ordered_entries.append(
                _entry(board, move, share, SOURCE_TACTICS, assessments[move])
            )

    # Tactical errors last, best of them first, probability 0.
    for move in sorted(unsafe, key=tie_key):
        ordered_entries.append(
            _entry(board, move, 0.0, SOURCE_TACTICS, assessments[move])
        )

    return PredictionResult(
        predictions=ordered_entries[:top_k],
        tactics_applied=True,
        fallback_used=fallback_used,
        model_candidates=len(ml),
        legal_moves=len(legal_moves),
        flags=flags,
    )


def predict_moves(fen: str, top_k: int = 5, use_tactics: bool = False) -> List[dict]:
    """Return the top_k predicted moves as dictionaries (see PredictionResult)."""
    return predict_moves_detailed(fen, top_k, use_tactics).predictions
