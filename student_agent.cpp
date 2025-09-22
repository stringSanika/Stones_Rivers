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
        if (current_player_time < 0.5) depth = 1; // Blitz mode if time is low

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

    std::string check_win(const Board& board, int rows, int cols, std::vector<int> score_cols){
        int top = 2; int bot = rows-3;
        int ccount=0; int scount=0;

        for (int x: score_cols){
            if(in_bounds(x, top, rows, cols)){
                auto p = board[top][x]; 
                if (!p.empty() && p.at("owner")=="circle" && p.at("side")=="stone") ccount+=1;}
            if(in_bounds(x, bot, rows, cols)){
                auto q = board[bot][x];
                if (!q.empty() && q.at("owner")=="square" && q.at("side")=="stone") scount+=1;}
        }

        if (ccount >= 4) return "circle";
        if (scount >= 4) return "square";

        return "None";
    }

    double alpha_beta_search(const Board& board, int depth, double alpha, double beta, bool maximizing_player,
                             int rows, int cols, const std::vector<int>& score_cols) {
        
        if (depth == 0 || (check_win(board, rows, cols, score_cols) == "circle" || check_win(board, rows, cols, score_cols) == "square")) { 
            return evaluate_board(board, rows, cols, score_cols);
        }

        if (maximizing_player) {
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

    double evaluate_board(const Board& board, int rows, int cols, const std::vector<int>& score_cols) {
        double score = 0.0;
        int own_score_row = (side == "circle") ? 2 : rows - 3;
        
        //weights
        const double W_DISTANCE = 2.0;
        const double W_BLOCKING = 1.0;

        // two factors included as distance to our score area and blockage due to our pieces
        // add more factors here....
        double total_distance = 0;
        double blocking_score = 0;

        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < cols; ++x) {
                const auto& cell = board[y][x];
                if (cell.empty()) continue;

                if (cell.at("owner") == side) {
                    if (cell.at("side") == "stone") {
                        // Manhattan distance to the closest score cell
                        int min_dist = 1000;
                        for (int sx : score_cols) {
                            min_dist = std::min(min_dist, std::abs(x - sx) + std::abs(y - own_score_row));
                        }
                        total_distance += min_dist;
                    }
                } else { // Opponent piece
                    // Check if our pieces are surrounding opponent's score area
                    for (int dx = -1; dx <= 1; ++dx) {
                        for (int dy = -1; dy <= 1; ++dy) {
                            int nx = x + dx, ny = y + dy;
                            if (is_opponent_score_cell(nx, ny, side, score_cols, rows)) {
                                blocking_score += 1.0;
                            }
                        }
                    }
                }
            }
        }
        
        // Final evaluation score 
        score += W_BLOCKING * blocking_score;
        score -= W_DISTANCE * total_distance; 

        return score;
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

    Board apply_move(Board board, const Move& move) {
        // the move action
        if (move.action == "move") {
            // fr = move.get("from")
            // to = move.get("to")
            // if not fr or not to:
            //     return False, "bad move format"
            
            // fx, fy = int(fr[0]), int(fr[1])
            // tx, ty = int(to[0]), int(to[1])
            
            // if not in_bounds(fx, fy, rows, cols) or not in_bounds(tx, ty, rows, cols):
            //     return False, "out of bounds"
            
            // if is_opponent_score_cell(tx, ty, player, rows, cols, score_cols):
            //     return False, "cannot move into opponent score cell"
            
            // piece = board[fy][fx]
            // if piece is None or piece.owner != player:
            //     return False, "invalid piece"
            
            // if board[ty][tx] is None:
            //     # Simple move
            //     board[ty][tx] = piece
            //     board[fy][fx] = None
            //     return True, "moved"
            
            // # Move with push
            // pushed_to = move.get("pushed_to")
            // if not pushed_to:
            //     return False, "destination occupied; pushed_to required"
            
            // ptx, pty = int(pushed_to[0]), int(pushed_to[1])
            // dx, dy = tx - fx, ty - fy
            
            // if (ptx, pty) != (tx + dx, ty + dy):
            //     return False, "invalid pushed_to"
            
            // if not in_bounds(ptx, pty, rows, cols):
            //     return False, "pushed_to out of bounds"
            
            // if is_opponent_score_cell(ptx, pty, player, rows, cols, score_cols):
            //     return False, "cannot push into opponent score"
            
            // if board[pty][ptx] is not None:
            //     return False, "pushed_to not empty"
            
            // board[pty][ptx] = board[ty][tx]
            // board[ty][tx] = piece
            // board[fy][fx] = None
            // return True, "moved with push"
        }

        // the flip action
        else if(move.action == "flip") {
            // fr = move.get("from")
            // if not fr:
            //     return False, "bad flip format"
            
            // fx, fy = int(fr[0]), int(fr[1])
            // piece = board[fy][fx]
            
            // if piece is None or piece.owner != player:
            //     return False, "invalid piece"
            
            // if piece.side == "stone":
            //     # Stone to river
            //     orientation = move.get("orientation")
            //     if orientation not in ("horizontal", "vertical"):
            //         return False, "stone->river needs orientation"
                
            //     # Check if new river would allow flow into opponent score
            //     board[fy][fx].side = "river"
            //     board[fy][fx].orientation = orientation
            //     flow = agent_river_flow(board, fx, fy, fx, fy, player, rows, cols, score_cols)
                
            //     # Revert for safety check
            //     board[fy][fx].side = "stone"
            //     board[fy][fx].orientation = None
                
            //     for dx, dy in flow:
            //         if is_opponent_score_cell(dx, dy, player, rows, cols, score_cols):
            //             return False, "flip would allow flow into opponent score cell"
                
            //     # Apply flip
            //     board[fy][fx].side = "river"
            //     board[fy][fx].orientation = orientation
            //     return True, "flipped to river"
            // else:
            //     # River to stone
            //     board[fy][fx].side = "stone"
            //     board[fy][fx].orientation = None
            //     return True, "flipped to stone"
        }

        // the rotate action
        else if(move.action == "rotate") {
            // fr = move.get("from")
            // if not fr:
            //     return False, "bad rotate format"
            
            // fx, fy = int(fr[0]), int(fr[1])
            // piece = board[fy][fx]
            
            // if piece is None or piece.owner != player or piece.side != "river":
            //     return False, "invalid rotate"
            
            // # Try rotation
            // old_orientation = piece.orientation
            // piece.orientation = "horizontal" if piece.orientation == "vertical" else "vertical"
            
            // # Check flow safety after rotation
            // flow = agent_river_flow(board, fx, fy, fx, fy, player, rows, cols, score_cols)
            
            // for dx, dy in flow:
            //     if is_opponent_score_cell(dx, dy, player, rows, cols, score_cols):
            //         # Revert rotation
            //         piece.orientation = old_orientation
            //         return False, "rotate would allow flow into opponent score cell"
            
            // return True, "rotated"
        }

        // the push action
        else if(move.action == "push") {
            // fr = move.get("from")
            // to = move.get("to")
            // pushed_to = move.get("pushed_to")
            
            // if not fr or not to or not pushed_to:
            //     return False, "bad push format"
            
            // fx, fy = int(fr[0]), int(fr[1])
            // tx, ty = int(to[0]), int(to[1])
            // px, py = int(pushed_to[0]), int(pushed_to[1])
            
            // if (is_opponent_score_cell(tx, ty, player, rows, cols, score_cols) or
            //     is_opponent_score_cell(px, py, player, rows, cols, score_cols)):
            //     return False, "push would move into opponent score cell"
            
            // if not (in_bounds(fx, fy, rows, cols) and 
            //         in_bounds(tx, ty, rows, cols) and 
            //         in_bounds(px, py, rows, cols)):
            //     return False, "out of bounds"
            
            // piece = board[fy][fx]
            // if piece is None or piece.owner != player:
            //     return False, "invalid piece"
            
            // if board[ty][tx] is None:
            //     return False, "'to' must be occupied"
            
            // if board[py][px] is not None:
            //     return False, "pushed_to not empty"
            
            // board[py][px] = board[ty][tx]
            // board[ty][tx] = board[fy][fx]
            // board[fy][fx] = None
            // return True, "pushed"
        }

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