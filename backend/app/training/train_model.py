
"""Train a fair original-classifier baseline for combined_ranker_v1.

Uses the same combined dataset and game-level split as the ranker.

Run from backend:
python -m app.training.train_model --positions ..\data\processed\combined_positions_dedup.jsonl
"""

import argparse
import json
from pathlib import Path

import chess
import joblib
import numpy as np

from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score

from app.training import dataset
from app.ai.perspective import move_to_white_perspective


FEATURE_SIZE = 781

MODEL_NAME = "combined_classifier_v1"

DEFAULT_OUTPUT = (
    dataset.PROJECT_ROOT
    / "models"
    / "krith_700"
    / "experiments"
    / MODEL_NAME
)


def fen_to_features(fen):
    """Extract the original 781 chess-position features."""

    board = chess.Board(fen)
    features = np.zeros(FEATURE_SIZE, dtype=np.uint8)

    # 768 piece-square features
    for square, piece in board.piece_map().items():

        piece_index = (
            piece.piece_type - 1
            if piece.color == chess.WHITE
            else piece.piece_type + 5
        )

        features[square * 12 + piece_index] = 1

    # Side to move
    features[768] = int(board.turn == chess.WHITE)

    # Castling rights
    features[769] = int(
        board.has_kingside_castling_rights(chess.WHITE)
    )
    features[770] = int(
        board.has_queenside_castling_rights(chess.WHITE)
    )
    features[771] = int(
        board.has_kingside_castling_rights(chess.BLACK)
    )
    features[772] = int(
        board.has_queenside_castling_rights(chess.BLACK)
    )

    # En passant file
    if board.ep_square is not None:
        file_index = chess.square_file(board.ep_square)
        features[773 + file_index] = 1

    return features


def prepare_data(positions):
    """Convert user positions into the original classifier format."""

    X = []
    y = []

    for pos in positions:

        board = pos.board

        # Normalize Black positions to White's perspective
        if pos.color == chess.BLACK:
            board = board.mirror()

        normalized_move = move_to_white_perspective(
            pos.move,
            pos.color
        )

        X.append(fen_to_features(board.fen()))
        y.append(normalized_move.uci())

    X = csr_matrix(
        np.asarray(X, dtype=np.uint8)
    )

    y = np.asarray(y)

    return X, y


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    classes = model.classes_

    known_mask = np.isin(y_test, classes)

    known_count = int(np.sum(known_mask))
    unseen_count = len(y_test) - known_count

    print("\n========== CLASSIFIER EVALUATION ==========")

    print("Testing positions:", len(y_test))
    print("Known moves:", known_count)
    print("Unseen moves:", unseen_count)

    accuracy = accuracy_score(y_test, predictions)

    print(
        "Overall Top-1 Accuracy:",
        round(accuracy * 100, 2),
        "%"
    )

    if known_count == 0:
        return

    known_accuracy = accuracy_score(
        y_test[known_mask],
        predictions[known_mask]
    )

    print(
        "Known-move Top-1 Accuracy:",
        round(known_accuracy * 100, 2),
        "%"
    )

    known_probabilities = probabilities[known_mask]
    known_targets = y_test[known_mask]

    for k in [3, 5]:

        k = min(k, len(classes))

        top_indices = np.argsort(
            known_probabilities,
            axis=1
        )[:, -k:]

        top_moves = classes[top_indices]

        correct = np.any(
            top_moves == known_targets[:, None],
            axis=1
        )

        print(
            f"Known-move Top-{k} Accuracy:",
            round(np.mean(correct) * 100, 2),
            "%"
        )


def train(args):

    print("Loading user positions...")

    positions, stats = dataset.load_user_positions(
        args.positions
    )

    print("\n========== DATASET SUMMARY ==========")
    print("Valid user positions:", len(positions))
    print("Invalid records skipped:", stats.invalid_records)
    print("Unique games:", len(set(p.game_id for p in positions)))

    print("\nCreating game-level train/test split...")

    train_indices, test_indices = dataset.split_by_game(
        positions,
        args.test_size,
        args.seed
    )

    train_positions = [
        positions[i] for i in train_indices
    ]

    test_positions = [
        positions[i] for i in test_indices
    ]

    train_game_ids = sorted(
        {p.game_id for p in train_positions}
    )

    test_game_ids = sorted(
        {p.game_id for p in test_positions}
    )

    # Explicitly verify there is no game overlap
    overlap = set(train_game_ids) & set(test_game_ids)

    if overlap:
        raise RuntimeError(
            f"Train/test game leakage detected: {len(overlap)} games"
        )

    print("\n========== SPLIT SUMMARY ==========")

    print("Training games:", len(train_game_ids))
    print("Testing games:", len(test_game_ids))
    print("Training positions:", len(train_positions))
    print("Testing positions:", len(test_positions))
    print("Game overlap:", len(overlap))

    print("\nPreparing classifier features...")

    X_train, y_train = prepare_data(train_positions)
    X_test, y_test = prepare_data(test_positions)

    print("Training feature matrix:", X_train.shape)
    print("Testing feature matrix:", X_test.shape)
    print("Unique training move classes:", len(set(y_train)))

    # Same classifier algorithm and hyperparameters as the original
    model = SGDClassifier(
        loss="log_loss",
        alpha=0.0001,
        max_iter=1000,
        tol=0.001,
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining combined classifier baseline...")

    model.fit(X_train, y_train)

    print("\nTraining complete!")

    print(
        "Training accuracy:",
        round(model.score(X_train, y_train) * 100, 2),
        "%"
    )

    evaluate_model(model, X_test, y_test)

    # Save separately; never overwrite the original classifier
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_file = output_dir / "model.joblib"

    artifact = {
        "model": model,
        "feature_size": FEATURE_SIZE,
        "username": "combined",
        "model_name": MODEL_NAME,
        "classes": model.classes_,

        # Metadata used to verify held-out game separation
        "trained_game_ids": train_game_ids,
        "test_game_ids": test_game_ids,
        "refit_all": False,
        "split_seed": args.seed,
        "test_size": args.test_size,
        "positions_file": str(Path(args.positions).resolve()),
    }

    joblib.dump(artifact, model_file)

    print("\n========== MODEL SAVED ==========")
    print("Location:", model_file)
    print("Learned move classes:", len(model.classes_))
    print("Training games recorded:", len(train_game_ids))
    print("Held-out games recorded:", len(test_game_ids))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--positions",
        default=str(dataset.DEFAULT_POSITIONS_FILE)
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT)
    )

    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
