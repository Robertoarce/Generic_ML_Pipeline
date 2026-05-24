import io
import os
import re
import yaml
import chess
import chess.pgn
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Tuple

# Load configuration
def load_config() -> Dict[str, Any]:
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

CONFIG = load_config()

class ChessFeatureEngineer:
    def __init__(self):
        self.piece_values = {
            chess.PAWN: 1,
            chess.KNIGHT: 3,
            chess.BISHOP: 3,
            chess.ROOK: 5,
            chess.QUEEN: 9,
            chess.KING: 0
        }

    def parse_clock_time(self, comment: str) -> float:
        """
        Parses [%clk 0:02:58] format from PGN comments and returns seconds.
        """
        if not comment:
            return None
        match = re.search(r'%clk\s+(\d+):(\d+):(\d+)', comment)
        if match:
            hours, minutes, seconds = map(int, match.groups())
            return hours * 3600 + minutes * 60 + seconds
        
        # Try minute:second format
        match = re.search(r'%clk\s+(\d+):(\d+)', comment)
        if match:
            minutes, seconds = map(int, match.groups())
            return minutes * 60 + seconds
            
        return None

    def calculate_material_value(self, board: chess.Board, color: chess.Color) -> int:
        """
        Sum of piece values for a given color.
        """
        val = 0
        for piece_type in self.piece_values:
            val += len(board.pieces(piece_type, color)) * self.piece_values[piece_type]
        return val

    def extract_game_features(self, game: chess.pgn.Game) -> Dict[str, Any]:
        """
        Extracts detailed chess-specific tabular features from a single PGN game object.
        """
        headers = game.headers
        
        # Target Outcome
        result = headers.get("Result", "*")
        if result == "1-0":
            outcome = "white_win"
        elif result == "0-1":
            outcome = "black_win"
        elif result == "1/2-1/2":
            outcome = "draw"
        else:
            return None  # ignore unfinished or corrupted outcomes
            
        # Player Ratings
        try:
            white_rating = int(headers.get("WhiteElo", 1500))
            black_rating = int(headers.get("BlackElo", 1500))
        except ValueError:
            white_rating = 1500
            black_rating = 1500
            
        rating_diff = white_rating - black_rating
        
        # Time Control
        time_control = headers.get("TimeControl", "-")
        base_time = 180.0
        increment = 0.0
        if time_control and "+" in time_control:
            try:
                parts = time_control.split("+")
                base_time = float(parts[0])
                increment = float(parts[1])
            except ValueError:
                pass
                
        # Rated Status
        rated = 1 if headers.get("Event", "").startswith("Rated") else 0
        
        # ECO Category
        eco = headers.get("ECO", "A00")
        
        # Parse moves to get heuristics
        board = game.board()
        material_at_10 = 0
        material_at_20 = 0
        material_at_30 = 0
        
        white_castled = 0
        black_castled = 0
        
        white_checks = 0
        black_checks = 0
        
        # Move times tracking
        white_move_times = []
        black_move_times = []
        
        prev_w_clk = None
        prev_b_clk = None
        
        node = game
        move_count = 0
        
        while node.variations:
            next_node = node.variation(0)
            move = next_node.move
            
            # Check castling
            if board.is_castling(move):
                if board.turn == chess.WHITE:
                    white_castled = 1
                else:
                    black_castled = 1
                    
            # Make move
            board.push(move)
            move_count += 1
            
            # Check delivery
            if board.is_check():
                # Note: after board.push(move), board.turn represents the next player's turn,
                # so if board.turn == BLACK, it means White just delivered the check.
                if board.turn == chess.BLACK:
                    white_checks += 1
                else:
                    black_checks += 1
            
            # Capture Material values at moves 10, 20, 30 (plys 20, 40, 60)
            if move_count == 20:
                material_at_10 = self.calculate_material_value(board, chess.WHITE) - self.calculate_material_value(board, chess.BLACK)
            elif move_count == 40:
                material_at_20 = self.calculate_material_value(board, chess.WHITE) - self.calculate_material_value(board, chess.BLACK)
            elif move_count == 60:
                material_at_30 = self.calculate_material_value(board, chess.WHITE) - self.calculate_material_value(board, chess.BLACK)
                
            # Parse clock time
            clk = self.parse_clock_time(next_node.comment)
            if clk is not None:
                if board.turn == chess.BLACK:  # White just moved
                    if prev_w_clk is not None:
                        # Diff represents elapsed time
                        elapsed = prev_w_clk - clk + increment
                        white_move_times.append(max(0.1, elapsed))
                    prev_w_clk = clk
                else:  # Black just moved
                    if prev_b_clk is not None:
                        elapsed = prev_b_clk - clk + increment
                        black_move_times.append(max(0.1, elapsed))
                    prev_b_clk = clk
                    
            node = next_node
            
        # If game ended before moves 10, 20, 30, use final material balance
        final_mat_bal = self.calculate_material_value(board, chess.WHITE) - self.calculate_material_value(board, chess.BLACK)
        if move_count < 20:
            material_at_10 = final_mat_bal
            material_at_20 = final_mat_bal
            material_at_30 = final_mat_bal
        elif move_count < 40:
            material_at_20 = final_mat_bal
            material_at_30 = final_mat_bal
        elif move_count < 60:
            material_at_30 = final_mat_bal
            
        # Calculate move time metrics
        avg_w_move_time = np.mean(white_move_times) if white_move_times else 5.0
        avg_b_move_time = np.mean(black_move_times) if black_move_times else 5.0
        avg_move_time_diff = avg_w_move_time - avg_b_move_time
        
        return {
            "white_rating": white_rating,
            "black_rating": black_rating,
            "rating_diff": rating_diff,
            "time_control_base": base_time,
            "time_control_increment": increment,
            "rated": rated,
            "opening_eco": eco,
            "material_balance_move_10": material_at_10,
            "material_balance_move_20": material_at_20,
            "material_balance_move_30": material_at_30,
            "castling_diff": white_castled - black_castled,
            "checks_diff": white_checks - black_checks,
            "avg_move_time_diff": avg_move_time_diff,
            "game_length_moves": move_count // 2,
            "outcome": outcome
        }

    def process_pgn_file(self, pgn_path: str) -> pd.DataFrame:
        """
        Reads a PGN file and processes all games into a clean tabular pandas DataFrame.
        """
        print(f"Starting feature engineering on PGN file: {pgn_path}")
        if not os.path.exists(pgn_path):
            raise FileNotFoundError(f"PGN file not found: {pgn_path}")
            
        games_features = []
        with open(pgn_path, "r", encoding="utf-8") as f:
            while True:
                try:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    features = self.extract_game_features(game)
                    if features:
                        games_features.append(features)
                except Exception as e:
                    print(f"Skipping a game due to parsing exception: {e}")
                    
        df = pd.DataFrame(games_features)
        print(f"Finished processing. Extracted features for {len(df)} games.")
        return df

    def save_features(self, df: pd.DataFrame, output_path: str = None):
        """
        Saves tabular features to a CSV file.
        """
        output_path = output_path or CONFIG["data"]["processed_data_path"]
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Tabular features successfully saved to {output_path}")

if __name__ == "__main__":
    raw_pgn = CONFIG["data"]["raw_data_path"]
    engineer = ChessFeatureEngineer()
    if os.path.exists(raw_pgn):
        df = engineer.process_pgn_file(raw_pgn)
        engineer.save_features(df)
    else:
        print("No raw pgn file found. Please run ingestion or synthetic generator first.")
