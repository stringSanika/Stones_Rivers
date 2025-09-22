#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <vector>
#include <map>
#include <random>
#include <algorithm>
#include <cmath>
#include <limits>

namespace py = pybind11;

struct Move {
    std::string action;
    std::vector<int> from_pos;
    std::vector<int> to_pos;
    std::vector<int> pushed_to;
    std::string orientation;
};

using Board = std::vector<std::vector<std::map<std::string, std::string>>>;

class StudentAgent {
public:
    explicit StudentAgent(std::string player_side) 
        : side(std::move(player_side)), move_count(0) {
        opponent_side = (side == "circle") ? "square" : "circle";
    }

    Move choose(const Board& board, int rows, int cols, const std::vector<int>& score_cols,
                float current_player_time, float opponent_time) {
        
        // 1. Calculate dynamic cutoff depth
        int time_component = static_cast<int>(0.5 * current_player_time);
        int move_component = static_cast<int>(0.5 * std::max(0, 500 - move_count));
        int depth = std::max(1, (time_component + move_component) / 60); // Heuristic scaling factor
        if (current_player_time < 10.0) depth = 1; // Blitz mode if time is low

        // 2. Start the Alpha-Beta search
        Move best_move;
        double best_score = std::numeric_limits<double>::lowest();
        
        auto legal_moves = generate_moves(board, side, rows, cols, score_cols);
        
        for (const auto& move : legal_moves) {
            Board next_board = apply_move(board, move);
            double score = alpha_beta_search(next_board, depth - 1, std::numeric_limits<double>::lowest(), std::numeric_limits<double>::max(), false, rows, cols, score_cols);
            
            if (score > best_score) {
                best_score = score;
                best_move = move;
            }
        }
        
        move_count++;
        
        if (best_move.action.empty() && !legal_moves.empty()){
            return legal_moves[0]; // Fallback to a random move if search fails
        }

        return best_move;
    }

private:
    std::string side;
    std::string opponent_side;
    int move_count;

    // The core recursive Alpha-Beta search algorithm
    double alpha_beta_search(const Board& board, int depth, double alpha, double beta, bool is_maximizing_player,
                             int rows, int cols, const std::vector<int>& score_cols) {
        // Base case: if depth is 0 or game is over, return evaluation
        if (depth == 0) { // Add a check_win condition here if needed
            return evaluate_board(board, rows, cols, score_cols);
        }

        if (is_maximizing_player) {
            double max_eval = std::numeric_limits<double>::lowest();
            auto legal_moves = generate_moves(board, side, rows, cols, score_cols);
            for (const auto& move : legal_moves) {
                Board next_board = apply_move(board, move);
                double eval = alpha_beta_search(next_board, depth - 1, alpha, beta, false, rows, cols, score_cols);
                max_eval = std::max(max_eval, eval);
                alpha = std::max(alpha, eval);
                if (beta <= alpha) {
                    break; // Prune
                }
            }
            return max_eval;
        } else { // Minimizing player
            double min_eval = std::numeric_limits<double>::max();
            auto legal_moves = generate_moves(board, opponent_side, rows, cols, score_cols);
            for (const auto& move : legal_moves) {
                Board next_board = apply_move(board, move);
                double eval = alpha_beta_search(next_board, depth - 1, alpha, beta, true, rows, cols, score_cols);
                min_eval = std::min(min_eval, eval);
                beta = std::min(beta, eval);
                if (beta <= alpha) {
                    break; // Prune
                }
            }
            return min_eval;
        }
    }

    // Custom evaluation function based on your requirements
    double evaluate_board(const Board& board, int rows, int cols, const std::vector<int>& score_cols) {
        double score = 0.0;
        
        // Weights for the two heuristics
        const double W_DISTANCE = 2.0;
        const double W_BLOCKING = 1.5;

        int own_score_row = (side == "circle") ? 2 : rows - 3;
        int opp_score_row = (side == "circle") ? rows - 3 : 2;

        double total_distance = 0;
        int own_stones = 0;
        double blocking_score = 0;

        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const auto& cell = board[y][x];
                if (cell.empty() || cell.find("owner") == cell.end()) continue;

                if (cell.at("owner") == side) {
                    if (cell.at("side") == "stone") {
                        // 1. Distance heuristic: Manhattan distance to the closest score cell
                        int min_dist = 1000;
                        for (int sx : score_cols) {
                            min_dist = std::min(min_dist, std::abs(x - sx) + std::abs(y - own_score_row));
                        }
                        total_distance += min_dist;
                        own_stones++;
                    }
                } else { // Opponent piece
                    // 2. Blocking heuristic: Check if our pieces are near opponent's score row
                    for (int dx = -1; dx <= 1; ++dx) {
                        for (int dy = -1; dy <= 1; ++dy) {
                            int nx = x + dx, ny = y + dy;
                            if (ny == opp_score_row && std::find(score_cols.begin(), score_cols.end(), nx) != score_cols.end()) {
                                blocking_score += 1.0;
                            }
                        }
                    }
                }
            }
        }
        
        // Final score calculation
        double avg_distance = (own_stones > 0) ? total_distance / own_stones : 100.0;
        score += W_DISTANCE * (1.0 / (1.0 + avg_distance)); // Inverse of distance is good
        score += W_BLOCKING * blocking_score;

        return score;
    }

    // Generates all legal moves for a given player
    std::vector<Move> generate_moves(const Board& board, const std::string& player, int rows, int cols, const std::vector<int>& score_cols) {
        std::vector<Move> moves;
        std::vector<std::pair<int, int>> dirs = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const auto& cell = board[y][x];
                if (cell.empty() || cell.find("owner") == cell.end() || cell.at("owner") != player) continue;

                // Standard moves to empty adjacent cells
                for (auto [dx, dy] : dirs) {
                    int nx = x + dx, ny = y + dy;
                    if (nx >= 0 && nx < cols && ny >= 0 && ny < rows && board[ny][nx].empty()) {
                        moves.push_back({"move", {x, y}, {nx, ny}, {}, ""});
                    }
                }
                 // Add more logic here for push, flip, rotate based on game rules
            }
        }
        return moves;
    }

    // Applies a move to a board and returns the new board state
    Board apply_move(Board board, const Move& move) {
        // This is a simplified apply_move. A full implementation would handle pushes, etc.
        if (move.action == "move") {
            auto piece = board[move.from_pos[1]][move.from_pos[0]];
            board[move.to_pos[1]][move.to_pos[0]] = piece;
            board[move.from_pos[1]][move.from_pos[0]].clear();
        }
        // Add more logic for other actions
        return board;
    }
};

// PyBind11 bindings to expose the C++ classes and methods to Python
PYBIND11_MODULE(student_agent_module, m) {
    py::class_<Move>(m, "Move")
        .def(py::init<>())
        .def_readwrite("action", &Move::action)
        .def_readwrite("from_pos", &Move::from_pos)
        .def_readwrite("to_pos", &Move::to_pos)
        .def_readwrite("pushed_to", &Move::pushed_to)
        .def_readwrite("orientation", &Move::orientation);

    py::class_<StudentAgent>(m, "StudentAgent")
        .def(py::init<std::string>())
        .def("choose", &StudentAgent::choose);
}