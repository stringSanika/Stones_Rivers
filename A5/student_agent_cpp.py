import build.student_agent_module as student_agent
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


def get_opponent(player: str) -> str:
    return "square" if player == "circle" else "circle"

def in_bounds(x: int, y: int, rows: int, cols: int) -> bool:
    """Check if coordinates are within board boundaries."""
    return 0 <= x < cols and 0 <= y < rows

def score_cols_for(cols: int) -> List[int]:
    """Get the column indices for scoring areas."""
    w = 4
    start = max(0, (cols - w) // 2)
    return list(range(start, start + w))

def top_score_row() -> int:
    """Get the row index for Circle's scoring area."""
    return 2

def bottom_score_row(rows: int) -> int:
    """Get the row index for Square's scoring area."""
    return rows - 3

def is_opponent_score_cell(x: int, y: int, player: str, rows: int, cols: int, score_cols: List[int]) -> bool:
    """Check if a cell is in the opponent's scoring area."""
    if player == "circle":
        return (y == bottom_score_row(rows)) and (x in score_cols)
    else:
        return (y == top_score_row()) and (x in score_cols)

def is_own_score_cell(x: int, y: int, player: str, rows: int, cols: int, score_cols: List[int]) -> bool:
    """Check if a cell is in the player's own scoring area."""
    if player == "circle":
        return (y == top_score_row()) and (x in score_cols)
    else:
        return (y == bottom_score_row(rows)) and (x in score_cols)

class BaseAgent(ABC):
    """
    Abstract base class for all agents.
    """
    def __init__(self, player: str):
        """Initialize agent with player identifier."""
        self.player = player
        self.opponent = get_opponent(player)
    
    @abstractmethod
    def choose(self, board: List[List[Any]], rows: int, cols: int, score_cols: List[int], current_player_time: float, opponent_time: float) -> Optional[Dict[str, Any]]:
        pass

class StudentAgent(BaseAgent):
    def __init__(self, player: str):
        super().__init__(player)

        self.agent = student_agent.StudentAgent(player)

    def choose(self, board: List[List[Any]], rows: int, cols: int, score_cols: List[int], current_player_time: float, opponent_time: float) -> Optional[Dict[str, Any]]:
        
        # 1. Convert the board of 'Piece' objects to a format C++ can understand.
        # This handles the Python 'None' type by converting it to an empty string.
        cpp_board = []
        for row in board:
            cpp_row = []
            for piece in row:
                if piece:
                    piece_dict = piece.to_dict()
                    if piece_dict.get("orientation") is None:
                        piece_dict["orientation"] = ""
                    cpp_row.append(piece_dict)
                else:
                    cpp_row.append({})
            cpp_board.append(cpp_row)

        # 2. Pass the correctly formatted data to the C++ agent
        cpp_move = self.agent.choose(cpp_board, rows, cols, score_cols, current_player_time, opponent_time)

        # 3. If C++ returns a move with an empty action, it means no move was found.
        if not cpp_move.action:
            return None

        # 4. Translate the C++ move object back to a Python dictionary
        move_dict = {"action": cpp_move.action, "from": cpp_move.from_pos}
        if cpp_move.to_pos:
            move_dict["to"] = cpp_move.to_pos
        if cpp_move.pushed_to:
            move_dict["pushed_to"] = cpp_move.pushed_to
        if cpp_move.orientation:
            move_dict["orientation"] = cpp_move.orientation
            
        return move_dict
    

def test_student_agent():
    """
    Basic test to verify the student agent can be created and make moves.
    """
    print("Testing StudentAgent...")
    
    try:
        from gameEngine import default_start_board, DEFAULT_ROWS, DEFAULT_COLS
        
        rows, cols = DEFAULT_ROWS, DEFAULT_COLS
        score_cols = score_cols_for(cols)
        board = default_start_board(rows, cols)
        
        agent = StudentAgent("circle")
        move = agent.choose(board, rows, cols, score_cols,1.0,1.0)
        
        if move:
            print("Agent successfully generated a move")
        else:
            print("Agent returned no move")
    
    except ImportError:
        agent = StudentAgent("circle")
        print("StudentAgent created successfully")

if __name__ == "__main__":
    # Run basic test when file is executed directly
    test_student_agent()