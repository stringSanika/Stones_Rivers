# In simple_game_env.py
import copy
import random
from math import inf

# --- Piece Class ---
class Piece:
    def __init__(self, owner: str, side: str = "stone", orientation: str = None):
        self.owner = owner
        self.side = side
        self.orientation = orientation if orientation else "horizontal"
    def to_dict(self):
        return {"owner": self.owner, "side": self.side, "orientation": self.orientation}

# --- Helper Functions ---
def in_bounds(r, c, rows, cols):
    return 0 <= r < rows and 0 <= c < cols

def top_score_row():
    return 2

def bottom_score_row(rows):
    return rows - 3

def is_opponent_score_cell(c, r, player, score_cols, rows):
    if player == "circle":
        return r == bottom_score_row(rows) and c in score_cols
    else:
        return r == top_score_row() and c in score_cols

def is_own_score_cell(c, r, player, score_cols, rows):
    if player == "circle":
        return r == top_score_row() and c in score_cols
    else:
        return r == bottom_score_row(rows) and c in score_cols

def river_flow(board, rx, ry, sx, sy, player, score_cols, rows, cols, river_push=False, avoid_own_score_cells=False):
    destinations = []
    visited = set()
    queue = [(rx, ry)]
    
    while queue:
        x, y = queue.pop(0)
        
        if not in_bounds(y, x, rows, cols):
            continue
        if (x, y) in visited:
            continue
        
        if avoid_own_score_cells and is_own_score_cell(x, y, player, score_cols, rows):
            continue
            
        visited.add((x, y))
        
        cell = board[y][x]
        if river_push and x == rx and y == ry:
            cell = board[sy][sx]
        
        if cell is None:
            if not is_opponent_score_cell(x, y, player, score_cols, rows):
                destinations.append((x, y))
            continue

        if cell.side != "river":
            continue

        dirs = [(0, 1), (0, -1)] if cell.orientation == "vertical" else [(1, 0), (-1, 0)]
        
        for dx, dy in dirs:
            nx, ny = x + dx, y + dy
            while in_bounds(ny, nx, rows, cols):
                if is_opponent_score_cell(nx, ny, player, score_cols, rows):
                    break
                if avoid_own_score_cells and is_own_score_cell(nx, ny, player, score_cols, rows):
                    break
                    
                next_cell = board[ny][nx]
                if next_cell is None:
                    destinations.append((nx, ny))
                    nx, ny = nx + dx, ny + dy
                    continue
                
                if nx == sx and ny == sy:
                    nx, ny = nx + dx, ny + dy
                    continue
                    
                if next_cell.side == "river":
                    queue.append((nx, ny))
                    break
                break
                
    unique_dests = list(set(destinations))
    return unique_dests

def compute_valid_moves_for_piece(board, sx, sy, player, rows, cols, score_cols):
    moves = []
    piece = board[sy][sx]
    if not piece or piece.owner != player:
        return []
        
    piece_side = piece.side
    opponent_side = "square" if player == "circle" else "circle"
    dirs = [(0, -1), (0, 1), (1, 0), (-1, 0)] # Up, Down, Right, Left (dx, dy)

    for dx, dy in dirs:
        tx, ty = sx + dx, sy + dy
        if not in_bounds(ty, tx, rows, cols):
            continue
        if is_opponent_score_cell(tx, ty, player, score_cols, rows):
            continue
            
        target = board[ty][tx]
        
        if target is None:
            moves.append({"action": "move", "from": [sx, sy], "to": [tx, ty]})
        
        elif target.side == "river":
            flow = river_flow(board, tx, ty, sx, sy, player, score_cols, rows, cols)
            for dest_x, dest_y in flow:
                if not is_opponent_score_cell(dest_x, dest_y, player, score_cols, rows):
                    moves.append({"action": "move", "from": [sx, sy], "to": [dest_x, dest_y]})
        
        elif target.side == "stone":
            if piece_side == "stone":
                px, py = tx + dx, ty + dy
                if (in_bounds(py, px, rows, cols) and board[py][px] is None and
                    not is_opponent_score_cell(px, py, player, score_cols, rows)):
                    
                    is_invalid = (target.owner == opponent_side and
                                  is_own_score_cell(px, py, player, score_cols, rows))
                    if not is_invalid:
                        moves.append({"action": "push", "from": [sx, sy], "to": [tx, ty], "pushed_to": [px, py]})
            
            elif piece_side == "river":
                is_pushing_opponent = (target.owner == opponent_side)
                flow = river_flow(board, tx, ty, sx, sy, player, score_cols, rows, cols,
                                  river_push=True, avoid_own_score_cells=is_pushing_opponent)
                
                for dest_x, dest_y in flow:
                    if (not is_opponent_score_cell(dest_x, dest_y, player, score_cols, rows) and
                        board[dest_y][dest_x] is None):
                        
                        is_invalid = (is_pushing_opponent and
                                      is_own_score_cell(dest_x, dest_y, player, score_cols, rows))
                        if not is_invalid:
                            moves.append({"action": "push", "from": [sx, sy], "to": [tx, ty], "pushed_to": [dest_x, dest_y]})

    if piece_side == "stone":
        for orientation in ["horizontal", "vertical"]:
            temp_piece = Piece(player, "river", orientation)
            board[sy][sx] = temp_piece
            flow = river_flow(board, sx, sy, sx, sy, player, score_cols, rows, cols)
            board[sy][sx] = piece 
            
            is_safe = True
            for dest_x, dest_y in flow:
                if is_opponent_score_cell(dest_x, dest_y, player, score_cols, rows):
                    is_safe = False
                    break
            if is_safe:
                moves.append({"action": "flip", "from": [sx, sy], "orientation": orientation})
    
    else: 
        moves.append({"action": "flip", "from": [sx, sy]})
        
        new_orientation = "vertical" if piece.orientation == "horizontal" else "horizontal"
        temp_piece = Piece(player, "river", new_orientation)
        board[sy][sx] = temp_piece
        flow = river_flow(board, sx, sy, sx, sy, player, score_cols, rows, cols)
        board[sy][sx] = piece
        
        is_safe = True
        for dest_x, dest_y in flow:
            if is_opponent_score_cell(dest_x, dest_y, player, score_cols, rows):
                is_safe = False
                break
        if is_safe:
            moves.append({"action": "rotate", "from": [sx, sy]})
            
    return moves

def _calculate_total_distance(board, player, rows, cols, score_cols):
    if player == "circle":
        score_row = top_score_row()
    else:
        score_row = bottom_score_row(rows)
    
    total_distance = 0
    stone_count = 0
    
    for r in range(rows):
        for c in range(cols):
            piece = board[r][c]
            if piece and piece.owner == player and piece.side == "stone":
                min_dist = min(abs(c - sx) + abs(r - score_row) for sx in score_cols)
                total_distance += min_dist
                stone_count += 1
    
    return total_distance / (stone_count + 1e-6) if stone_count > 0 else 1000.0

def check_win(board, rows, cols, score_cols, win_count):
    circle_count = 0
    square_count = 0
    top = top_score_row()
    bot = bottom_score_row(rows)
    
    for c in score_cols:
        p = board[top][c]
        if p and p.owner == "circle" and p.side == "stone":
            circle_count += 1
        
        q = board[bot][c]
        if q and q.owner == "square" and q.side == "stone":
            square_count += 1
            
    if circle_count >= win_count: return "circle"
    if square_count >= win_count: return "square"
    return None

class Game:
    def __init__(self, board_size_name: str = "small"):
        if board_size_name == "small":
            self.rows = 13
            self.cols = 12
            self.win_count = 4
            self.score_col_count = 4
        elif board_size_name == "medium":
            self.rows = 15
            self.cols = 14
            self.win_count = 5
            self.score_col_count = 5
        elif board_size_name == "large":
            self.rows = 17
            self.cols = 16
            self.win_count = 6
            self.score_col_count = 6
        else:
            raise ValueError(f"Unknown board_size_name: {board_size_name}")
            
        self.score_cols = self._get_score_cols()

    def _get_score_cols(self):
        w = self.score_col_count
        start = max(0, (self.cols - w) // 2)
        return list(range(start, start + w))

    def get_initial_state(self):
        board = [[None for _ in range(self.cols)] for _ in range(self.rows)]
        width = min(6, max(2, self.cols - 6))
        start_cols = list(range((self.cols - width)//2, (self.cols - width)//2 + width))
        top_rows = [3,4]
        bot_rows = [self.rows-5, self.rows-4]
        
        for r in top_rows:
            for c in start_cols:
                board[r][c] = Piece("square", "stone")
        for r in bot_rows:
            for c in start_cols:
                board[r][c] = Piece("circle", "stone")
        return board, "circle" 

    def get_legal_moves(self, state):
        board, player = state
        all_moves = []
        for r in range(self.rows):
            for c in range(self.cols):
                p = board[r][c]
                if p and p.owner == player:
                    all_moves.extend(
                        compute_valid_moves_for_piece(board, c, r, player, self.rows, self.cols, self.score_cols)
                    )
        return all_moves

    def apply_move(self, state, move):
        board, player = state
        
        avg_dist_before = _calculate_total_distance(board, player, self.rows, self.cols, self.score_cols)
        
        new_board = copy.deepcopy(board)
        action = move.get("action")
        fr = move.get("from")
        fx, fy = fr[0], fr[1]
        
        distance_reward = 0.0
        event_reward = 0.0
        
        is_scoring_stone = lambda p: p and p.owner == player and p.side == "stone"

        if action == "move":
            to = move.get("to")
            tx, ty = to[0], to[1]
            
            piece = new_board[fy][fx]
            if is_scoring_stone(piece):
                if is_own_score_cell(tx, ty, player, self.score_cols, self.rows) and \
                   not is_own_score_cell(fx, fy, player, self.score_cols, self.rows):
                    event_reward = 0.5 
                elif not is_own_score_cell(tx, ty, player, self.score_cols, self.rows) and \
                     is_own_score_cell(fx, fy, player, self.score_cols, self.rows):
                    event_reward = -0.5 
            
            new_board[ty][tx] = new_board[fy][fx]
            new_board[fy][fx] = None
            
        elif action == "push":
            to = move.get("to")
            tx, ty = to[0], to[1]
            pushed = move.get("pushed_to")
            px, py = pushed[0], pushed[1]
            
            pushed_piece_before = new_board[ty][tx]
            if is_scoring_stone(pushed_piece_before) and \
               is_own_score_cell(px, py, player, self.score_cols, self.rows) and \
               not is_own_score_cell(tx, ty, player, self.score_cols, self.rows):
                event_reward = 0.5
            
            new_board[py][px] = new_board[ty][tx]
            new_board[ty][tx] = new_board[fy][fx]
            new_board[fy][fx] = None
            
            mover = new_board[ty][tx]
            if mover and mover.side == "river": 
                mover.side = "stone"
                mover.orientation = None
        
        elif action == "flip":
            piece = new_board[fy][fx]
            if piece.side == "river" and is_own_score_cell(fx, fy, player, self.score_cols, self.rows):
                event_reward = 0.5 
                
            if piece.side == "stone":
                piece.side = "river"
                piece.orientation = move.get("orientation")
                event_reward = -0.001
            else:
                piece.side = "stone"
                piece.orientation = None
                event_reward = -0.001
                
        elif action == "rotate":
            piece = new_board[fy][fx]
            if piece.orientation == "horizontal":
                piece.orientation = "vertical"
                event_reward = -0.001
            else:
                piece.orientation = "horizontal"
                event_reward = -0.001
        
        next_player = "square" if player == "circle" else "circle"
        
        avg_dist_after = _calculate_total_distance(new_board, player, self.rows, self.cols, self.score_cols)
        
        distance_reward = avg_dist_before - avg_dist_after
        total_immediate_reward = distance_reward + event_reward
        
        return (new_board, next_player), total_immediate_reward

    def is_terminal(self, state, move_count):
        """Checks if the game is over (win, 500-move draw, or stalemate)."""
        board, player = state
        
        # 1. Check for win
        winner = check_win(board, self.rows, self.cols, self.score_cols, self.win_count)
        if winner is not None:
            return True
            
        # 2. Check for move count
        if move_count >= 500:
            return True
        
        # --- START FIX ---
        # 3. NEW: Check for stalemate (no legal moves)
        if not self.get_legal_moves(state):
            return True
        # --- END FIX ---
            
        return False

    def get_result(self, state, move_count):
        """Gets the game result from the perspective of the *previous* player."""
        board, current_player = state
        
        winner = check_win(board, self.rows, self.cols, self.score_cols, self.win_count)
        
        if winner is None: # Check for draw
            if move_count >= 500:
                return 0.0
            
            # --- START FIX ---
            # NEW: Check for stalemate
            if not self.get_legal_moves(state):
                return 0.0 # Stalemate is a draw
            # --- END FIX ---
            
            else:
                return None # Game not over
        
        previous_player = "square" if current_player == "circle" else "circle"
        
        return 1.0 if winner == previous_player else -1.0