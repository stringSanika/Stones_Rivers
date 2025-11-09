# In simple_game_env.py
import copy
import random

# --- Piece Class (optional but cleaner) ---
# Using a simple class is easier than dictionaries
class Piece:
    def __init__(self, owner: str, side: str = "stone", orientation: str = None):
        self.owner = owner
        self.side = side
        self.orientation = orientation if orientation else "horizontal"

    def to_dict(self):
        return {"owner": self.owner, "side": self.side, "orientation": self.orientation}

# --- Helper Functions (Ported from C++/gameEngine.py) ---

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
    dirs = [(0, 1), (0, -1), (1, 0), (-1, 0)] # dy, dx

    for dy, dx in dirs:
        tx, ty = sx + dx, sy + dy
        if not in_bounds(ty, tx, rows, cols):
            continue
        if is_opponent_score_cell(tx, ty, player, score_cols, rows):
            continue
            
        target = board[ty][tx]
        
        # Case 1: Move to empty cell
        if target is None:
            moves.append({"action": "move", "from": [sx, sy], "to": [tx, ty]})
        
        # Case 2: Move onto a river
        elif target.side == "river":
            flow = river_flow(board, tx, ty, sx, sy, player, score_cols, rows, cols)
            for dest_x, dest_y in flow:
                if not is_opponent_score_cell(dest_x, dest_y, player, score_cols, rows):
                    moves.append({"action": "move", "from": [sx, sy], "to": [dest_x, dest_y]})
        
        # Case 3: Push a stone
        elif target.side == "stone":
            if piece_side == "stone":
                # stone pushing stone
                px, py = tx + dx, ty + dy
                if (in_bounds(py, px, rows, cols) and board[py][px] is None and
                    not is_opponent_score_cell(px, py, player, score_cols, rows)):
                    
                    is_invalid = (target.owner == opponent_side and
                                  is_own_score_cell(px, py, player, score_cols, rows))
                    if not is_invalid:
                        moves.append({"action": "push", "from": [sx, sy], "to": [tx, ty], "pushed_to": [px, py]})
            
            elif piece_side == "river":
                # river pushing stone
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

    # Case 4: Flips and Rotates
    if piece_side == "stone":
        for orientation in ["horizontal", "vertical"]:
            # Check for safety (don't flow into opp score)
            # Create a shallow copy for safety check
            temp_piece = Piece(player, "river", orientation)
            board[sy][sx] = temp_piece
            flow = river_flow(board, sx, sy, sx, sy, player, score_cols, rows, cols)
            board[sy][sx] = piece # Revert
            
            is_safe = True
            for dest_x, dest_y in flow:
                if is_opponent_score_cell(dest_x, dest_y, player, score_cols, rows):
                    is_safe = False
                    break
            if is_safe:
                moves.append({"action": "flip", "from": [sx, sy], "orientation": orientation})
    
    else: # river
        # Flip to stone
        moves.append({"action": "flip", "from": [sx, sy]})
        
        # Rotate
        new_orientation = "vertical" if piece.orientation == "horizontal" else "horizontal"
        
        temp_piece = Piece(player, "river", new_orientation)
        board[sy][sx] = temp_piece
        flow = river_flow(board, sx, sy, sx, sy, player, score_cols, rows, cols)
        board[sy][sx] = piece # Revert
        
        is_safe = True
        for dest_x, dest_y in flow:
            if is_opponent_score_cell(dest_x, dest_y, player, score_cols, rows):
                is_safe = False
                break
        if is_safe:
            moves.append({"action": "rotate", "from": [sx, sy]})
            
    return moves

def check_win(board, rows, cols, score_cols):
    """Checks for a win condition."""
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
            
    if circle_count >= 4: return "circle" # Assumes 4-to-win
    if square_count >= 4: return "square"
    return None

class Game:
    """A simplified, headless game environment for training."""
    
    def __init__(self, rows=13, cols=12):
        self.rows = rows
        self.cols = cols
        self.score_cols = self._get_score_cols()
        self.win_count = 4 # You can adjust this based on board size

    def _get_score_cols(self):
        w = 4 # Can be 4, 5, or 6
        start = max(0, (self.cols - w) // 2)
        return list(range(start, start + w))

    def get_initial_state(self):
        """Returns a new board state."""
        board = [[None for _ in range(self.cols)] for _ in range(self.rows)]
        
        # This logic is from gameEngine.py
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
        
        return board, "circle" # (board, current_player)

    def get_legal_moves(self, state):
        """Returns a list of all legal moves (in dict format)."""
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
        """Returns the new state after making a move."""
        board, player = state
        new_board = copy.deepcopy(board)
        
        action = move.get("action")
        fr = move.get("from")
        fx, fy = fr[0], fr[1]
        
        if action == "move":
            to = move.get("to")
            tx, ty = to[0], to[1]
            new_board[ty][tx] = new_board[fy][fx]
            new_board[fy][fx] = None
            
        elif action == "push":
            to = move.get("to")
            tx, ty = to[0], to[1]
            pushed = move.get("pushed_to")
            px, py = pushed[0], pushed[1]
            
            new_board[py][px] = new_board[ty][tx]
            new_board[ty][tx] = new_board[fy][fx]
            new_board[fy][fx] = None
            
            # Pushing with a river flips it to stone
            mover = new_board[ty][tx]
            if mover.side == "river":
                mover.side = "stone"
                mover.orientation = None
        
        elif action == "flip":
            piece = new_board[fy][fx]
            if piece.side == "stone":
                piece.side = "river"
                piece.orientation = move.get("orientation")
            else:
                piece.side = "stone"
                piece.orientation = None
                
        elif action == "rotate":
            piece = new_board[fy][fx]
            if piece.orientation == "horizontal":
                piece.orientation = "vertical"
            else:
                piece.orientation = "horizontal"
        
        return (new_board, "square" if player == "circle" else "circle")

    def is_terminal(self, state, move_count):
        """Checks if the game is over (win or 500-move draw)."""
        board, player = state
        if move_count >= 500:
            return True
        
        winner = check_win(board, self.rows, self.cols, self.score_cols)
        return winner is not None

    def get_result(self, state, move_count):
        """
        Gets the game result from the perspective of the *previous* player.
        Returns +1 for a win, -1 for a loss, 0 for a draw.
        """
        board, current_player = state
        
        winner = check_win(board, self.rows, self.cols, self.score_cols)
        
        if winner is None or move_count >= 500:
            return 0
        
        # If the winner is 'circle' and current_player is 'square',
        # it means 'circle' (the previous player) won.
        previous_player = "square" if current_player == "circle" else "circle"
        
        if winner == previous_player:
            return 1
        else:
            return -1