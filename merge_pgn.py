from pathlib import Path

old_pgn = Path("data/raw/Kn1ghtma4e_rapid.pgn")
new_pgn = Path("data/raw/Krithesh_007.pgn")
output_pgn = Path("data/raw/combined_games.pgn")

with old_pgn.open("r", encoding="utf-8-sig") as f1:
    old_data = f1.read().strip()

with new_pgn.open("r", encoding="utf-8-sig") as f2:
    new_data = f2.read().strip()

with output_pgn.open("w", encoding="utf-8") as output:
    output.write(old_data)
    output.write("\n\n")
    output.write(new_data)
    output.write("\n")

print("PGN files merged successfully!")
print(f"Output: {output_pgn}")