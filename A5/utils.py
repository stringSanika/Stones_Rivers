# In utils.py
import torch
import numpy as np
from simple_game_env import Piece # Need this for type hint

# --- Constants ---
# (No more global constants for size)
NUM_CHANNELS = 5

class Utils:
    def __init__(self, rows: int, cols: int):
        self.ROWS = rows
        self.COLS = cols
        self.NUM_CHANNELS = NUM_CHANNELS
        
        self.move_to_idx = {}
        self.idx_to_move = []
        
        self._create_move_mappings()
        
        self.TOTAL_POSSIBLE_MOVES = len(self.idx_to_move)
        print(f"Initialized Utils for {rows}x{cols} with {self.TOTAL_POSSIBLE_MOVES} moves.")

    def _create_move_mappings(self):
        """
        Creates a fixed mapping based on the INSTANCE'S rows/cols.
        """
        # 1. Move/Push "Intents"
        dirs = [(-1, 0), (0, 1), (1, 0), (0, -1)] # Up, Right, Down, Left
        for r in range(self.ROWS): # Use self.ROWS
            for c in range(self.COLS): # Use self.COLS
                for dr, dc in dirs:
                    action_tuple = ("move", r, c, dr, dc)
                    self.move_to_idx[action_tuple] = len(self.idx_to_move)
                    self.idx_to_move.append(action_tuple)

        # 2. Flip (Stone -> River)
        for r in range(self.ROWS):
            for c in range(self.COLS):
                action_tuple = ("flip_to_horiz", r, c)
                self.move_to_idx[action_tuple] = len(self.idx_to_move)
                self.idx_to_move.append(action_tuple)
                
                action_tuple = ("flip_to_vert", r, c)
                self.move_to_idx[action_tuple] = len(self.idx_to_move)
                self.idx_to_move.append(action_tuple)

        # 3. Flip (River -> Stone)
        for r in range(self.ROWS):
            for c in range(self.COLS):
                action_tuple = ("flip_to_stone", r, c)
                self.move_to_idx[action_tuple] = len(self.idx_to_move)
                self.idx_to_move.append(action_tuple)

        # 4. Rotate (River)
        for r in range(self.ROWS):
            for c in range(self.COLS):
                action_tuple = ("rotate", r, c)
                self.move_to_idx[action_tuple] = len(self.idx_to_move)
                self.idx_to_move.append(action_tuple)

    def move_dict_to_tuple(self, move_dict):
        """Converts a move dict to its canonical action tuple."""
        action = move_dict["action"]
        from_c, from_r = move_dict["from"]

        if action == "move" or action == "push":
            to_c, to_r = move_dict["to"]
            dr, dc = to_r - from_r, to_c - from_c
            
            if dr > 0: dr = 1
            elif dr < 0: dr = -1
            if dc > 0: dc = 1
            elif dc < 0: dc = -1
            
            if dr != 0 and dc != 0:
                if abs(dr) > abs(dc): dc = 0
                else: dr = 0
            
            return ("move", from_r, from_c, dr, dc)
        elif action == "flip":
            orientation = move_dict.get("orientation")
            if orientation == "horizontal":
                return ("flip_to_horiz", from_r, from_c)
            elif orientation == "vertical":
                return ("flip_to_vert", from_r, from_c)
            else:
                return ("flip_to_stone", from_r, from_c)
        elif action == "rotate":
            return ("rotate", from_r, from_c)
        return None

    def tuple_to_move_dict(self, action_tuple):
        """Converts an action tuple back into a move dict."""
        action_type, from_r, from_c = action_tuple[0], action_tuple[1], action_tuple[2]
        
        if action_type == "move":
            dr, dc = action_tuple[3], action_tuple[4]
            return {"action": "move", "from": [from_c, from_r], "to": [from_c + dc, from_r + dr]}
        elif action_type == "flip_to_horiz":
            return {"action": "flip", "from": [from_c, from_r], "orientation": "horizontal"}
        elif action_type == "flip_to_vert":
            return {"action": "flip", "from": [from_c, from_r], "orientation": "vertical"}
        elif action_type == "flip_to_stone":
            return {"action": "flip", "from": [from_c, from_r]}
        elif action_type == "rotate":
            return {"action": "rotate", "from": [from_c, from_r]}
        return {}

    def board_to_tensor(self, board, player):
        """
        Converts a list-of-lists board state into a tensor.
        This tensor is *not* padded; it's the exact size of the board.
        """
        player_val = 1.0 if player == "circle" else -1.0
        opponent = "square" if player == "circle" else "circle"
        
        # Use the dynamic self.ROWS and self.COLS
        my_stones = np.zeros((self.ROWS, self.COLS), dtype=np.float32)
        my_rivers = np.zeros((self.ROWS, self.COLS), dtype=np.float32)
        opp_stones = np.zeros((self.ROWS, self.COLS), dtype=np.float32)
        opp_rivers = np.zeros((self.ROWS, self.COLS), dtype=np.float32)
        player_turn = np.full((self.ROWS, self.COLS), player_val, dtype=np.float32)

        for r in range(self.ROWS):
            for c in range(self.COLS):
                piece = board[r][c]
                if piece:
                    if piece.owner == player:
                        if piece.side == "stone": my_stones[r, c] = 1.0
                        else: my_rivers[r, c] = 1.0 if piece.orientation == "horizontal" else -1.0
                    elif piece.owner == opponent:
                        if piece.side == "stone": opp_stones[r, c] = 1.0
                        else: opp_rivers[r, c] = 1.0 if piece.orientation == "horizontal" else -1.0

        tensor_np = np.stack([my_stones, my_rivers, opp_stones, opp_rivers, player_turn])
        return torch.tensor(tensor_np, dtype=torch.float32).unsqueeze(0)

    def get_legal_moves_mask(self, legal_action_tuples):
        """Converts a list of legal action tuples into a one-hot boolean mask."""
        mask = np.zeros(self.TOTAL_POSSIBLE_MOVES, dtype=np.float32)
        for action_tuple in legal_action_tuples:
            if action_tuple in self.move_to_idx:
                mask[self.move_to_idx[action_tuple]] = 1.0
        return mask

    def index_to_action_tuple(self, index):
        """Converts a single integer index back into its action tuple."""
        if 0 <= index < self.TOTAL_POSSIBLE_MOVES:
            return self.idx_to_move[index]
        else:
            raise IndexError(f"Move index {index} is out of range.")