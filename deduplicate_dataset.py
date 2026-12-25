
import json
import hashlib
from pathlib import Path
from collections import defaultdict

DATA_DIR = Path("data/processed")

GAMES_FILE = DATA_DIR / "combined_games.jsonl"
POSITIONS_FILE = DATA_DIR / "combined_positions.jsonl"

OUT_GAMES = DATA_DIR / "combined_games_dedup.jsonl"
OUT_POSITIONS = DATA_DIR / "combined_positions_dedup.jsonl"

# Load games
games = []
with GAMES_FILE.open(encoding="utf-8") as f:
    for line in f:
        if line.strip():
            games.append(json.loads(line))

# Group positions by game ID
positions_by_game = defaultdict(list)

with POSITIONS_FILE.open(encoding="utf-8") as f:
    for line in f:
        if line.strip():
            p = json.loads(line)
            positions_by_game[p["game_id"]].append(p)

seen = set()
unique_games = []
unique_positions = []
duplicates = 0
missing_positions = 0

for game in games:
    game_id = game["game_id"]
    game_positions = sorted(
        positions_by_game.get(game_id, []),
        key=lambda p: p["ply"]
    )

    if not game_positions:
        missing_positions += 1
        continue

    moves = [p["move_uci"] for p in game_positions]

    sequence = " ".join(moves)
    game_hash = hashlib.sha256(
        sequence.encode("utf-8")
    ).hexdigest()

    if game_hash in seen:
        duplicates += 1
        continue

    seen.add(game_hash)
    unique_games.append(game)
    unique_positions.extend(game_positions)

# Save separate deduplicated files
with OUT_GAMES.open("w", encoding="utf-8") as f:
    for game in unique_games:
        f.write(json.dumps(game) + "\n")

with OUT_POSITIONS.open("w", encoding="utf-8") as f:
    for position in unique_positions:
        f.write(json.dumps(position) + "\n")

print("\n===== DEDUPLICATION RESULTS =====")
print("Original games:", len(games))
print("Duplicate games:", duplicates)
print("Games missing positions:", missing_positions)
print("Unique games:", len(unique_games))
print("Unique positions:", len(unique_positions))
print("Saved games:", OUT_GAMES)
print("Saved positions:", OUT_POSITIONS)
