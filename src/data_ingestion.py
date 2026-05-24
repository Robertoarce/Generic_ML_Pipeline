import os
import time
import yaml
import requests
import random
from typing import List, Dict, Any

# Load configuration
def load_config() -> Dict[str, Any]:
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

CONFIG = load_config()

class LichessDataIngestor:
    def __init__(self, cache_dir: str = None):
        self.cache_dir = cache_dir or CONFIG["data"]["cache_dir"]
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def download_player_games(self, username: str, max_games: int = 50) -> str:
        """
        Downloads public games for a given user from Lichess in PGN format.
        """
        print(f"Downloading up to {max_games} games for player '{username}' from Lichess API...")
        url = f"https://lichess.org/api/games/user/{username}"
        params = {
            "max": max_games,
            "clocks": "true",
            "evals": "false",
            "opening": "true",
            "literate": "true"
        }
        headers = {
            "Accept": "application/x-chess-pgn"
        }
        
        # Exponential backoff for rate limiting
        retries = 3
        backoff = 2
        for attempt in range(retries):
            try:
                response = requests.get(url, params=params, headers=headers, timeout=30)
                if response.status_code == 200:
                    pgn_data = response.text
                    cache_file = os.path.join(self.cache_dir, f"{username}_games.pgn")
                    with open(cache_file, "w", encoding="utf-8") as f:
                        f.write(pgn_data)
                    return pgn_data
                elif response.status_code == 429:
                    print(f"Lichess API rate limit hit (429). Retrying in {backoff} seconds...")
                    time.sleep(backoff)
                    backoff *= 2
                else:
                    print(f"Lichess API returned status {response.status_code}: {response.text}")
                    break
            except Exception as e:
                print(f"Exception during request: {e}")
                time.sleep(backoff)
                backoff *= 2
                
        print(f"Failed to fetch games for {username}. Falling back to cached data or local seed.")
        cache_file = os.path.join(self.cache_dir, f"{username}_games.pgn")
        if os.path.exists(cache_file):
            with open(cache_file, "r", encoding="utf-8") as f:
                return f.read()
        return ""

    def download_multi_players(self, players: List[str] = None, games_per_player: int = 50) -> str:
        """
        Downloads games from multiple players and aggregates them.
        """
        players = players or CONFIG["data"]["default_players"]
        aggregated_pgns = []
        for player in players:
            pgn = self.download_player_games(player, games_per_player)
            if pgn:
                aggregated_pgns.append(pgn)
            # Sleep to respect rate limits
            time.sleep(1)
            
        full_pgn = "\n\n".join(aggregated_pgns)
        
        # Save aggregated games
        raw_path = CONFIG["data"]["raw_data_path"]
        os.makedirs(os.path.dirname(raw_path), exist_ok=True)
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(full_pgn)
            
        print(f"Successfully aggregated and saved games to {raw_path}")
        return full_pgn

    def generate_seed_data(self, file_path: str = None, num_games: int = 100) -> str:
        """
        Generates realistic high-fidelity PGN synthetic data representing elite chess games.
        This provides a zero-dependency local seed dataset.
        """
        file_path = file_path or CONFIG["data"]["raw_data_path"]
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        openings = [
            # Each: (name, eco, moves_white, moves_black) — interleaved
            ("Najdorf Sicilian", "B90", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6", "Be3", "e5", "Nb3", "Be6", "f3", "Nbd7", "Qd2", "b5", "O-O-O", "Be7"]),
            ("Berlin Defense", "C67", ["e4", "e5", "Nf3", "Nc6", "Bb5", "Nf6", "O-O", "Nxe4", "d4", "Nd6", "Bxc6", "dxc6", "dxe5", "Nf5", "Qxd8+", "Kxd8", "Rd1+", "Ke8"]),
            ("QGD Orthodox", "D60", ["d4", "d5", "c4", "e6", "Nc3", "Nf6", "Bg5", "Be7", "e3", "O-O", "Nf3", "Nbd7", "Rc1", "c6", "Bd3", "dxc4", "Bxc4", "b5"]),
            ("KID Orthodox", "E97", ["d4", "Nf6", "c4", "g6", "Nc3", "Bg7", "e4", "d6", "Nf3", "O-O", "Be2", "e5", "O-O", "Nc6", "d5", "Ne7"]),
            ("Caro-Kann Classical", "B18", ["e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Bf5", "Ng3", "Bg6", "h4", "h6", "Nf3", "Nd7", "h5", "Bh7"]),
            ("French Winawer", "C18", ["e4", "e6", "d4", "d5", "Nc3", "Bb4", "e5", "c5", "a3", "Bxc3+", "bxc3", "Ne7", "Qd3", "Nbc6", "Nf3", "Qa5"]),
            ("Italian Giuoco Piano", "C50", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "O-O", "Nf6", "d3", "d6", "c3", "O-O", "Nbd2", "a5", "Re1", "Ba7"]),
            ("Petrov Defense", "C42", ["e4", "e5", "Nf3", "Nf6", "Nxe5", "d6", "Nf3", "Nxe4", "d4", "d5", "Bd3", "Nc6", "O-O", "Be7", "c4", "Nb4"]),
            ("Sicilian Dragon", "B70", ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "g6", "Be3", "Bg7", "f3", "O-O", "Qd2", "Nc6"]),
            ("Slav Defense", "D10", ["d4", "d5", "c4", "c6", "Nc3", "Nf6", "Nf3", "dxc4", "a4", "Bf5", "e3", "e6", "Bxc4", "Bb4", "O-O", "O-O"]),
            ("Ruy Lopez Closed", "C84", ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7", "Re1", "b5", "Bb3", "d6", "c3", "O-O"]),
            ("Queen's Indian", "E15", ["d4", "Nf6", "c4", "e6", "Nf3", "b6", "g3", "Ba6", "b3", "Bb4+", "Bd2", "Be7", "Bg2", "c6", "O-O", "d5"]),
            ("Grünfeld Defense", "D85", ["d4", "Nf6", "c4", "g6", "Nc3", "d5", "cxd5", "Nxd5", "e4", "Nxc3", "bxc3", "Bg7", "Nf3", "c5", "Bb5+", "Nc6"]),
            ("Nimzo-Indian", "E32", ["d4", "Nf6", "c4", "e6", "Nc3", "Bb4", "Qc2", "O-O", "a3", "Bxc3+", "Qxc3", "d6", "Nf3", "e5", "dxe5", "dxe5"]),
            ("Benoni Defense", "A67", ["d4", "Nf6", "c4", "c5", "d5", "e6", "Nc3", "exd5", "cxd5", "d6", "e4", "g6", "Nf3", "Bg7", "Be2", "O-O"]),
        ]
        terminations = ["Normal", "Time forfeit", "Rules infraction"]
        players = CONFIG["data"]["default_players"]

        pgns = []
        for i in range(num_games):
            white = random.choice(players)
            black = random.choice([p for p in players if p != white])

            # Select rating based on player strength (simulated around 2500 - 2900)
            white_rating = random.randint(2450, 2850)
            black_rating = random.randint(2450, 2850)
            rating_diff = white_rating - black_rating

            # Determine outcome based on rating difference + slight white advantage
            draw_prob = 0.35  # grandmaster draws are common
            white_win_prob = 0.35 + (rating_diff / 800) + 0.05
            black_win_prob = 1.0 - draw_prob - white_win_prob

            # Clip probabilities to realistic limits
            white_win_prob = max(0.1, min(0.7, white_win_prob))
            black_win_prob = max(0.1, min(0.7, black_win_prob))
            draw_prob = 1.0 - white_win_prob - black_win_prob

            outcome_roll = random.random()
            if outcome_roll < white_win_prob:
                result = "1-0"
            elif outcome_roll < white_win_prob + black_win_prob:
                result = "0-1"
            else:
                result = "1/2-1/2"

            opening_name, eco, all_moves = random.choice(openings)

            # Build full PGN move text with clocks
            white_clock = 180.0
            black_clock = 180.0
            inc = 2.0

            move_strs = []
            for move_num in range(0, len(all_moves), 2):
                w_time = random.uniform(1.0, 15.0)
                b_time = random.uniform(1.0, 15.0)
                white_clock = max(0.5, white_clock - w_time + inc)
                black_clock = max(0.5, black_clock - b_time + inc)

                w_min, w_sec = int(white_clock // 60), int(white_clock % 60)
                b_min, b_sec = int(black_clock // 60), int(black_clock % 60)

                w_clk = f"{{[%clk {w_min}:{w_sec:02d}]}}"
                b_clk = f"{{[%clk {b_min}:{b_sec:02d}]}}"

                full_move_num = (move_num // 2) + 1
                w_move = all_moves[move_num]
                b_move = all_moves[move_num + 1] if move_num + 1 < len(all_moves) else ""
                
                if b_move:
                    move_strs.append(f"{full_move_num}. {w_move} {w_clk} {b_move} {b_clk}")
                else:
                    move_strs.append(f"{full_move_num}. {w_move} {w_clk}")

            moves_text = " ".join(move_strs) + f" {result}"
            
            time_control = "180+2"
            event = "Rated Blitz game"
            termination = random.choice(terminations)
            
            pgn = f"""[Event "{event}"]
[Site "https://lichess.org/mock{i}"]
[Date "2026.05.{random.randint(1, 20):02d}"]
[White "{white}"]
[Black "{black}"]
[Result "{result}"]
[WhiteElo "{white_rating}"]
[BlackElo "{black_rating}"]
[WhiteRatingDiff "{random.randint(-15, 15)}"]
[BlackRatingDiff "{random.randint(-15, 15)}"]
[ECO "{eco}"]
[Opening "{opening_name}"]
[TimeControl "{time_control}"]
[Termination "{termination}"]
[UTCDate "2026.05.{random.randint(1, 20):02d}"]
[UTCTime "{random.randint(0, 23):02d}:{random.randint(0, 59):02d}:{random.randint(0, 59):02d}"]
[Variant "Standard"]

{moves_text}
"""
            pgns.append(pgn)
            
        aggregated = "\n\n".join(pgns)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(aggregated)
        print(f"Generated {num_games} synthetic seed games in PGN format at {file_path}")
        return aggregated

if __name__ == "__main__":
    ingestor = LichessDataIngestor()
    ingestor.generate_seed_data(num_games=100)
