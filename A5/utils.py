import torch
import numpy as np

# --- Constants ---
BOARD_HEIGHT = 17
BOARD_WIDTH = 16
NUM_CHANNELS = 5

class Utils:
    def __init__(self, rows=BOARD_HEIGHT, cols=BOARD_WIDTH):
        self.ROWS = rows
        self.COLS = cols
        self.NUM_CHANNELS = NUM_CHANNELS
        
        self.move_to_idx = {}
        self.idx_to_move = []
        
        self._create_move_mappings()
        
        self.TOTAL_POSSIBLE_MOVES = len(self.idx_to_move)

    def _create_move_mappings(self):
        """Creates a fixed mapping from an action tuple to a unique index."""
        # 1. Move/Push "Intents"
        # (action_type, from_r, from_c, dr, dc)
        # Note: dr, dc are direction deltas, not absolute coords
        dirs = [(-1, 0), (0, 1), (1, 0), (0, -1)] # Up, Right, Down, Left
        for r in range(self.ROWS):
            for c in range(self.COLS):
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

        print(f"Initialized action space with {len(self.idx_to_move)} total possible moves.")

    def move_dict_to_tuple(self, move_dict):
        """
        Converts a move dictionary (from simple_game_env) 
        into the canonical action tuple key.
        """
        action = move_dict["action"]
        from_c, from_r = move_dict["from"] # Note: [c, r]

        if action == "move" or action == "push":
            to_c, to_r = move_dict["to"]
            dr, dc = to_r - from_r, to_c - from_c
            
            # --- START FIX ---
            # Normalize to a 1-step cardinal direction (the "intent")
            if dr > 0: dr = 1
            elif dr < 0: dr = -1
            
            if dc > 0: dc = 1
            elif dc < 0: dc = -1
            
            # Snap diagonal to cardinal (matches C++ implementation)
            if dr != 0 and dc != 0:
                if abs(dr) > abs(dc):
                    dc = 0
                else:
                    dr = 0
            # --- END FIX ---
            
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
            
        return None # Should not happen

    def tuple_to_move_dict(self, action_tuple):
        """
        Converts an action tuple back into a move dictionary
        that simple_game_env can understand.
        """
        action_type = action_tuple[0]
        from_r, from_c = action_tuple[1], action_tuple[2]
        
        if action_type == "move":
            dr, dc = action_tuple[3], action_tuple[4]
            # The game env will figure out if this is a move, push, or flow
            return {"action": "move", "from": [from_c, from_r], "to": [from_c + dc, from_r + dr]}
        
        elif action_type == "flip_to_horiz":
            return {"action": "flip", "from": [from_c, from_r], "orientation": "horizontal"}
        
        elif action_type == "flip_to_vert":
            return {"action": "flip", "from": [from_c, from_r], "orientation": "vertical"}
            
        elif action_type == "flip_to_stone":
            return {"action": "flip", "from": [from_c, from_r]}
            
        elif action_type == "rotate":
            return {"action": "rotate", "from": [from_c, from_r]}
        
        return {} # Should not happen

    def board_to_tensor(self, board, player):
        """
        Converts a list-of-lists board state into a tensor for the network.
        (Copied from your provided file, this is correct)
        """
        player_val = 1.0 if player == "circle" else -1.0
        opponent = "square" if player == "circle" else "circle"
        
        my_stones = np.zeros((self.ROWS, self.COLS), dtype=np.float32)
        my_rivers = np.zeros((self.ROWS, self.COLS), dtype=np.float32)
        opp_stones = np.zeros((self.ROWS, self.COLS), dtype=np.float32)
        opp_rivers = np.zeros((self.ROWS, self.COLS), dtype=np.float32)
        player_turn = np.full((self.ROWS, self.COLS), player_val, dtype=np.float32)

        input_rows = len(board)
        input_cols = len(board[0]) if input_rows > 0 else 0

        for r in range(input_rows):
            for c in range(input_cols):
                if r >= self.ROWS or c >= self.COLS:
                    continue
                piece = board[r][c]
                if piece:
                    # Assumes piece is an object (from simple_game_env)
                    p_owner = piece.owner
                    p_side = piece.side
                    p_ori = piece.orientation
                    
                    if p_owner == player:
                        if p_side == "stone":
                            my_stones[r, c] = 1.0
                        else:
                            my_rivers[r, c] = 1.0 if p_ori == "horizontal" else -1.0
                    elif p_owner == opponent:
                        if p_side == "stone":
                            opp_stones[r, c] = 1.0
                        else:
                            opp_rivers[r, c] = 1.0 if p_ori == "horizontal" else -1.0

        tensor_np = np.stack([my_stones, my_rivers, opp_stones, opp_rivers, player_turn])
        return torch.tensor(tensor_np, dtype=torch.float32).unsqueeze(0)

    def get_legal_moves_mask(self, legal_action_tuples):
        """
        Converts a list of legal action tuples into a one-hot boolean mask.
        (Copied from your provided file, this is correct)
        """
        mask = np.zeros(self.TOTAL_POSSIBLE_MOVES, dtype=np.float32)
        for action_tuple in legal_action_tuples:
            if action_tuple in self.move_to_idx:
                mask[self.move_to_idx[action_tuple]] = 1.0
            else:
                print(f"Warning: Legal action {action_tuple} not in move_to_idx mapping.")
        return mask

    def index_to_action_tuple(self, index):
        """
        Converts a single integer index back into its action tuple.
        (Copied from your provided file, this is correct)
        """
        if 0 <= index < self.TOTAL_POSSIBLE_MOVES:
            return self.idx_to_move[index]
        else:
            raise IndexError(f"Move index {index} is out of range.")