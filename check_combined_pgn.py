
import chess.pgn
from pathlib import Path
from collections import Counter

pgn_path = Path("data/raw/combined_games.pgn")

usernames = {"kn1ghtma4e", "krithesh_007"}

total_games = 0
parsing_errors = 0
recognized_games = 0
unrecognized_games = 0
player_counts = Counter()

with pgn_path.open("r", encoding="utf-8-sig") as file:
    while True:
        game = chess.pgn.read_game(file)

        if game is None:
            break

        total_games += 1

        if game.errors:
            parsing_errors += 1

        white = game.headers.get("White", "").strip().casefold()
        black = game.headers.get("Black", "").strip().casefold()

        player_counts[white] += 1
        player_counts[black] += 1

        white_is_you = white in usernames
        black_is_you = black in usernames

        if white_is_you != black_is_you:
            recognized_games += 1
        else:
            unrecognized_games += 1

print("\n===== PGN VALIDATION =====")
print("Total games:", total_games)
print("Parsing errors:", parsing_errors)
print("Recognized games:", recognized_games)
print("Unrecognized/ambiguous games:", unrecognized_games)

print("\n===== PLAYER NAMES =====")
for name, count in player_counts.most_common(10):
    print(name, ":", count)

