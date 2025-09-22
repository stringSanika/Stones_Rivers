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
// in bounds check
bool in_bounds(int x, int y, int rows, int cols) {
       return x >= 0 && x < cols && y >= 0 && y < rows;
}

bool is_opponent_score_cell(int x, int y, const std::string &player,const std::vector<int> &score_cols, int rows) {
       if (player== "circle") {
              return (y ==rows- 3) && (std::find(score_cols.begin(), score_cols.end(), x) != score_cols.end());
       } else {
              return (y== 2) && (std::find(score_cols.begin(),score_cols.end(),x) != score_cols.end());
       }
}

//river flow simulation
std::vector<std::pair<int, int>> river_flow(
       const Board &board,
       int rx, int ry, int sx, int sy, const std::string &player,
       const std::vector<int> &score_cols, bool river_push = false) {
       
       std::vector<std::pair<int, int>> destinations;
       std::set<std::pair<int, int>> visited;
       std::vector<std::pair<int, int>> queue = {{rx,ry}};
       
       int rows = board.size();
       int cols = board[0].size();
       
       while (!queue.empty()) {
              auto [x, y] = queue.back();
              queue.pop_back();
              
              if (visited.find({x, y}) != visited.end() || !in_bounds(x, y, rows, cols)) continue;
              visited.insert({x, y});
              
              const auto &cell = board[y][x];

              if (river_push && x ==rx && y ==ry) {
                     //using pushing piece's properties 
                     const auto &pushing_piece = board[sy][sx];
                     if (pushing_piece.empty() || pushing_piece.at("side") != "river") {
                            continue;
                     }
                     // if this cell is empty or can be moved to
                     if (cell.empty()) {
                            if (!is_opponent_score_cell(x, y, player, score_cols, rows)) {
                                   destinations.push_back({x,y});
                            }
                            continue;
                     }
                     
                     // river flow directions from the pushing piece
                     std::vector<std::pair<int, int>> dirs;
                     if (pushing_piece.at("orientation") == "horizontal") {
                            dirs = {{1,0}, {-1,0}};
                     } else {
                            dirs = {{0, 1}, {0, -1}};
                     }
                     
                     for (auto [dx,dy] : dirs) {
                            int nx = x +dx, ny = y +dy;
                            while (in_bounds(nx, ny, rows, cols)) {
                                   if (is_opponent_score_cell(nx, ny, player, score_cols, rows)) {
                                          break;
                                   }
                                   const auto &next_cell = board[ny][nx];
                                   if (next_cell.empty()) {
                                          destinations.push_back({nx, ny});
                                          nx += dx;
                                          ny += dy;
                                          continue;
                                   }
                                   if (nx == sx && ny == sy) {
                                          nx += dx;
                                          ny += dy;
                                          continue;
                                   }
                                   if (next_cell.at("side") == "river") {
                                          queue.push_back({nx, ny});
                                          break;
                                   }
                                   break;
                            }
                     }
                     continue;
              }
              
              // regular river flow
              if (cell.empty()) {
                     if (!is_opponent_score_cell(x, y, player, score_cols, rows)) {
                            destinations.push_back({x, y});
                     }
                     continue;
              }
              if (cell.at("side") != "river") {
                     continue;
              }
              
              // river flow directions
              std::vector<std::pair<int, int>> dirs;
              if (cell.at("orientation") == "horizontal") {
                     dirs = {{1, 0}, {-1, 0}};
              } else {
                     dirs = {{0, 1}, {0, -1}};
              }
              
              for (auto [dx, dy] : dirs) {
                     int nx = x + dx, ny = y + dy;
                     while (in_bounds(nx, ny, rows, cols)) {
                            if (is_opponent_score_cell(nx, ny, player, score_cols, rows)) {
                                   break;
                            }
                            const auto &next_cell = board[ny][nx];
                            if (next_cell.empty()) {
                                   destinations.push_back({nx, ny});
                                   nx += dx;
                                   ny += dy;
                                   continue;
                            }
                            
                            if (nx == sx && ny == sy) {
                                   nx += dx;
                                   ny += dy;
                                   continue;
                            }
                            
                            if (next_cell.at("side") == "river") {
                                   queue.push_back({nx, ny});
                                   break;
                            }
                            break;
                     }
              }
       }
       
       // remove duplicates
       std::set<std::pair<int, int>> unique_dests(destinations.begin(), destinations.end());
       return std::vector<std::pair<int, int>>(unique_dests.begin(), unique_dests.end());
}


// generate valid moves for a single piece 
std::vector<Move> compute_valid_moves_for_piece(
       const Board &board,
       int sx, int sy, const std::string &player,
       int rows, int cols, const std::vector<int> &score_cols) {
       
       std::vector<Move> moves;
       if (!in_bounds(sx, sy, rows, cols)) return moves;
       
       const auto &piece = board[sy][sx];
       if (piece.empty() || piece.at("owner") != player) return moves;
       
       std::string piece_side = piece.at("side");
       
       // normal adjacent moves 
       std::vector<std::pair<int, int>> dirs = {{1,0}, {-1,0}, {0, 1}, {0, -1}};
       
       for (auto [dx, dy] : dirs) {
              int tx = sx +dx, ty = sy +dy;
              if (!in_bounds(tx, ty, rows, cols)) continue;
              if (is_opponent_score_cell(tx, ty, player, score_cols, rows)) continue;
              
              const auto &target = board[ty][tx];
              
              // case 1: empty cell - simple move
              if (target.empty()) {
                     Move m;
                     m.action = "move";
                     m.from_pos = {sx, sy};
                     m.to_pos = {tx, ty};
                     moves.push_back(m);
              }
              // case 2: stepping into river - river flow
              else if (target.at("side") == "river") {
                     auto flow = river_flow(board, tx, ty, sx, sy, player, score_cols);
                     for (auto &dest : flow) {
                            Move m;
                            m.action = "move";
                            m.from_pos = {sx, sy};
                            m.to_pos = {dest.first, dest.second};
                            moves.push_back(m);
                     }
              }
              // case 3: Pushes
              else {
                     if (piece_side == "stone") {
                            // stone pushing stone
                            int px = tx + dx, py = ty + dy;
                            if (in_bounds(px, py, rows, cols) && board[py][px].empty() &&
                                !is_opponent_score_cell(px, py, player, score_cols, rows)) {
                                   Move m;
                                   m.action = "push";
                                   m.from_pos = {sx, sy};
                                   m.to_pos = {tx, ty};
                                   m.pushed_to = {px, py};
                                   moves.push_back(m);
                            }
                     } else if (piece_side == "river") {
                            // river pushing stone
                            auto flow = river_flow(board, tx, ty, sx, sy, player, score_cols, true);
                            for (auto &dest : flow) {
                                   if (!is_opponent_score_cell(dest.first, dest.second, player, score_cols, rows)) {
                                          Move m;
                                          m.action = "push";
                                          m.from_pos = {sx, sy};
                                          m.to_pos = {tx, ty};
                                          m.pushed_to = {dest.first, dest.second};
                                          moves.push_back(m);
                                   }
                            }
                     }
              }
       }
       
       // flips
       if (piece_side == "stone") {
              for (std::string orientation : {"horizontal", "vertical"}) {
                     // check if flip is safe (won't allow flow into opponent score)
                     bool safe = true;
             
                     // create a temporary board to test the flip
                     auto temp_board = board;
                     temp_board[sy][sx]["side"] = "river";
                     temp_board[sy][sx]["orientation"] = orientation;
                     
                     auto flow = river_flow(temp_board, sx, sy, sx, sy, player, score_cols);
                     for (auto &dest : flow) {
                            if (is_opponent_score_cell(dest.first, dest.second, player, score_cols, rows)) {
                                   safe = false;
                                   break;
                            }
                     }
                     if (safe) {
                            Move m;
                            m.action = "flip";
                            m.from_pos = {sx, sy};
                            m.to_pos = {sx, sy};
                            m.orientation = orientation;
                            moves.push_back(m);
                     }
              }
       } else {
              // river to stone flip (this is always allowed)
              Move m;
              m.action = "flip";
              m.from_pos = {sx, sy};
              m.to_pos = {sx, sy};
              moves.push_back(m);
       }
       
       // rotations
       if (piece_side == "river") {
              std::string new_orientation = (piece.at("orientation") == "horizontal") ? "vertical" : "horizontal";
              
              // check if rotation is safe
              bool safe = true;
              
              // create a temporary board to test the rotation
              auto temp_board = board;
              temp_board[sy][sx]["orientation"] = new_orientation;
              
              auto flow = river_flow(temp_board, sx, sy, sx, sy, player, score_cols);
              for (auto &dest : flow) {
                     if (is_opponent_score_cell(dest.first, dest.second, player, score_cols, rows)) {
                            safe = false;
                            break;
                     }
              }
              if (safe) {
                     Move m;
                     m.action = "rotate";
                     m.from_pos = {sx, sy};
                     m.to_pos = {sx, sy};
                     moves.push_back(m);
              }
       }
       
       return moves;
}

// generate all moves for player
std::vector<Move> generate_all_valid_moves(
       const Board &board,
       const std::string &player, const std::vector<int> &score_cols) {
       
       std::vector<Move> all_moves;
       int rows = board.size();
       int cols = board[0].size();
       
       for (int y = 0; y < rows; ++y) {
              for (int x = 0; x < cols; ++x) {
                     if (board[y][x].empty()) continue;
                     if (board[y][x].at("owner") != player) continue;
                     
                     auto piece_moves = compute_valid_moves_for_piece(board, x, y, player, rows, cols, score_cols);
                     all_moves.insert(all_moves.end(), piece_moves.begin(), piece_moves.end());
              }
       }
       return all_moves;
}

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
              
              auto legal_moves = generate_all_valid_moves(board, side, score_cols);
              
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
                     auto legal_moves = generate_all_valid_moves(board, side, score_cols);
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
                     auto legal_moves = generate_all_valid_moves(board, opponent_side, score_cols);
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
