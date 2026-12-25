
import requests
import time
from pathlib import Path

USERNAME = "Krithesh_007"

BASE_URL = f"https://api.chess.com/pub/player/{USERNAME}"

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def download_games():

    headers = {
        "User-Agent": "Kn1ghtma4eAI/1.0"
    }

    session = requests.Session()
    session.headers.update(headers)

    print(f"Fetching archives for {USERNAME}...")

    response = session.get(
        f"{BASE_URL}/games/archives",
        timeout=30
    )
    response.raise_for_status()

    archives = response.json().get("archives", [])

    print("Total monthly archives:", len(archives))

    output_file = OUTPUT_DIR / f"{USERNAME}_rapid.pgn"

    total_games = 0
    rapid_games = 0
    other_games = 0
    missing_pgn = 0

    with open(output_file, "w", encoding="utf-8") as file:

        for index, archive in enumerate(archives, start=1):

            print(f"\nDownloading archive {index}/{len(archives)}")

            # Fetch JSON instead of the /pgn endpoint.
            response = session.get(
                archive,
                timeout=60
            )
            response.raise_for_status()

            games = response.json().get("games", [])

            total_games += len(games)

            for game in games:

                # Use Chess.com's official game metadata.
                if game.get("time_class") != "rapid":
                    other_games += 1
                    continue

                pgn = game.get("pgn")

                if not pgn:
                    missing_pgn += 1
                    continue

                file.write(pgn.strip() + "\n\n")
                rapid_games += 1

            print(
                f"Total: {total_games} | "
                f"Rapid: {rapid_games} | "
                f"Other: {other_games}"
            )

            time.sleep(1)

    print("\n========== DOWNLOAD COMPLETE ==========")
    print("Username:", USERNAME)
    print("Total games:", total_games)
    print("Rapid games saved:", rapid_games)
    print("Other games skipped:", other_games)
    print("Missing Rapid PGNs:", missing_pgn)
    print("Output:", output_file)


if __name__ == "__main__":
    download_games()
