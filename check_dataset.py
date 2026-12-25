
import json
from pathlib import Path
from collections import Counter

DATA = Path("data/processed")

games_file = DATA / "combined_games.jsonl"
positions_file = DATA / "combined_positions.jsonl"

games = []
positions = []

with games_file.open(encoding="utf-8") as f:
    for line in f:
        if line.strip():
            games.append(json.loads(line))

with positions_file.open(encoding="utf-8") as f:
    for line in f:
        if line.strip():
            positions.append(json.loads(line))

print("\n===== DATASET SUMMARY =====")
print("Total games:", len(games))
print("Total positions:", len(positions))

print("\n===== USER COLOR =====")
print(Counter(g["user_color"] for g in games))

print("\n===== POSITIONS =====")
print("User-to-move positions:",
      sum(p["is_user_move"] for p in positions))

print("Opponent-to-move positions:",
      sum(not p["is_user_move"] for p in positions))

print("\n===== GAME RESULTS =====")
print(Counter(g["result"] for g in games))

print("\n===== GAME IDS =====")
ids = [g["game_id"] for g in games]
print("Unique game IDs:", len(set(ids)))
print("Duplicate game IDs:", len(ids) - len(set(ids)))

print("\n===== USERNAMES =====")
for g in games:
    if g["user_color"] not in ("white", "black"):
        print("Invalid user color:", g["game_id"])

print("\nValidation completed.")
