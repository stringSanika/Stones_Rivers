// In student_agent.cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/script.h> // The LibTorch C++ API
#include <torch/torch.h>

#include <string>
#include <vector>
#include <map>
#include <memory> 
#include <cmath>
#include <algorithm>
#include <set>
#include <chrono> 
#include <stdexcept>

namespace py = pybind11;
using Board = std::vector<std::vector<std::map<std::string, std::string>>>;

// --- Constants ---
// (No more global size constants)
const int NUM_CHANNELS = 5;
const double C_PUCT = 1.0; 

// --- Move Struct (remains the same) ---
struct Move {
    std::string action;
    std::vector<int> from_pos;
    std::vector<int> to_pos;
    std::vector<int> pushed_to;
    std::string orientation;
};

// --- Game Logic Functions (remain the same) ---
bool in_bounds(int r, int c, int rows, int cols) {
    return 0 <= r < rows && 0 <= c < cols;
}
int top_score_row() { return 2; }
int bottom_score_row(int rows) { return rows - 3; }

bool is_opponent_score_cell(int c, int r, const std::string& player, const std::vector<int>& score_cols, int rows) {
    if (player == "circle")
        return r == bottom_score_row(rows) && std::find(score_cols.begin(), score_cols.end(), c) != score_cols.end();
    return r == top_score_row() && std::find(score_cols.begin(), score_cols.end(), c) != score_cols.end();
}

bool is_own_score_cell(int c, int r, const std::string& player, const std::vector<int>& score_cols, int rows) {
    if (player == "circle")
        return r == top_score_row() && std::find(score_cols.begin(), score_cols.end(), c) != score_cols.end();
    return r == bottom_score_row(rows) && std::find(score_cols.begin(), score_cols.end(), c) != score_cols.end();
}

std::vector<std::pair<int, int>> river_flow(
    const Board &board, int rx, int ry, int sx, int sy, const std::string &player,
    const std::vector<int> &score_cols, bool river_push = false,
    bool avoid_own_score_cells = false) {

    std::vector<std::pair<int, int>> destinations;
    std::set<std::pair<int, int>> visited;
    std::vector<std::pair<int, int>> queue = {{rx, ry}};
    if (board.empty() || board[0].empty()) return {};
    int rows = board.size();
    int cols = board[0].size();

    while (!queue.empty()) {
        auto [x, y] = queue.front();
        queue.erase(queue.begin());

        if (!in_bounds(y, x, rows, cols) || visited.count({x, y})) continue;
        if (avoid_own_score_cells && is_own_score_cell(x, y, player, score_cols, rows)) continue;
            
        visited.insert({x, y});
        auto cell = board[y][x];
        if (river_push && x == rx && y == ry) cell = board[sy][sx];
        
        if (cell.empty()) {
            if (!is_opponent_score_cell(x, y, player, score_cols, rows))
                destinations.push_back({x, y});
            continue;
        }
        if (cell.find("side") == cell.end() || cell.at("side") != "river") continue;

        std::vector<std::pair<int, int>> dirs = (cell.at("orientation") == "vertical") ?
            std::vector<std::pair<int, int>>({{0, 1}, {0, -1}}) :
            std::vector<std::pair<int, int>>({{1, 0}, {-1, 0}});

        for (auto [dx, dy] : dirs) {
            int nx = x + dx, ny = y + dy;
            while (in_bounds(ny, nx, rows, cols)) {
                if (is_opponent_score_cell(nx, ny, player, score_cols, rows)) break;
                if (avoid_own_score_cells && is_own_score_cell(nx, ny, player, score_cols, rows)) break;
                
                auto next_cell = board[ny][nx];
                if (next_cell.empty()) {
                    destinations.push_back({nx, ny});
                    nx += dx; ny += dy;
                    continue;
                }
                if (nx == sx && ny == sy) {
                    nx += dx; ny += dy;
                    continue;
                }
                if (next_cell.find("side") != next_cell.end() && next_cell.at("side") == "river") {
                    queue.push_back({nx, ny});
                    break;
                }
                break;
            }
        }
    }
    std::set<std::pair<int, int>> unique_dests(destinations.begin(), destinations.end());
    return std::vector<std::pair<int, int>>(unique_dests.begin(), unique_dests.end());
}

std::vector<Move> compute_valid_moves_for_piece(const Board& board, int sx, int sy, const std::string& player, const std::vector<int>& score_cols) {
    std::vector<Move> moves;
    if (board.empty() || board[0].empty()) return moves;
    int rows = board.size();
    int cols = board[0].size();
    const auto& piece = board[sy][sx];
    if (piece.empty() || piece.at("owner") != player) return moves;

    std::string piece_side = piece.at("side");
    std::string opponent_side = (player == "circle") ? "square" : "circle";
    std::vector<std::pair<int, int>> dirs = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}}; // Up, Down, Left, Right

    for (auto [dy, dx] : dirs) {
        int tx = sx + dx, ty = sy + dy; // Target cell
        if (!in_bounds(ty, tx, rows, cols)) continue;
        if (is_opponent_score_cell(tx, ty, player, score_cols, rows)) continue;
        
        const auto& target = board[ty][tx];
        
        if (target.empty()) {
            moves.push_back({"move", {sx, sy}, {tx, ty}, {}, ""});
        } else if (target.at("side") == "river") {
            auto flow = river_flow(board, tx, ty, sx, sy, player, score_cols);
            for (auto& dest : flow) {
                if (!is_opponent_score_cell(dest.first, dest.second, player, score_cols, rows))
                    moves.push_back({"move", {sx, sy}, {dest.first, dest.second}, {}, ""});
            }
        } else if (target.at("side") == "stone") {
            if (piece_side == "stone") {
                int px = tx + dx, py = ty + dy; // Pushed-to cell
                if (in_bounds(py, px, rows, cols) && board[py][px].empty() &&
                    !is_opponent_score_cell(px, py, player, score_cols, rows)) {
                    bool invalid = (target.at("owner") == opponent_side && is_own_score_cell(px, py, player, score_cols, rows));
                    if (!invalid)
                        moves.push_back({"push", {sx, sy}, {tx, ty}, {px, py}, ""});
                }
            } else if (piece_side == "river") {
                bool is_pushing_opp = (target.at("owner") == opponent_side);
                auto flow = river_flow(board, tx, ty, sx, sy, player, score_cols, true, is_pushing_opp);
                for (auto& dest : flow) {
                    if (!is_opponent_score_cell(dest.first, dest.second, player, score_cols, rows) && board[dest.second][dest.first].empty()) {
                        bool invalid = (is_pushing_opp && is_own_score_cell(dest.first, dest.second, player, score_cols, rows));
                        if (!invalid)
                            moves.push_back({"push", {sx, sy}, {tx, ty}, {dest.first, dest.second}, ""});
                    }
                }
            }
        }
    }
    
    // Flips and Rotates
    if (piece_side == "stone") {
        for (std::string orientation : {"horizontal", "vertical"}) {
            Board temp_board = board;
            temp_board[sy][sx]["side"] = "river";
            temp_board[sy][sx]["orientation"] = orientation;
            auto flow = river_flow(temp_board, sx, sy, sx, sy, player, score_cols);
            bool safe = true;
            for (auto& dest : flow) {
                if (is_opponent_score_cell(dest.first, dest.second, player, score_cols, rows)) {
                    safe = false; break;
                }
            }
            if (safe) moves.push_back({"flip", {sx, sy}, {}, {}, orientation});
        }
    } else {
        moves.push_back({"flip", {sx, sy}, {}, {}, ""});
        std::string new_orientation = (piece.at("orientation") == "horizontal") ? "vertical" : "horizontal";
        Board temp_board = board;
        temp_board[sy][sx]["orientation"] = new_orientation;
        auto flow = river_flow(temp_board, sx, sy, sx, sy, player, score_cols);
        bool safe = true;
        for (auto& dest : flow) {
            if (is_opponent_score_cell(dest.first, dest.second, player, score_cols, rows)) {
                safe = false; break;
            }
        }
        if (safe) moves.push_back({"rotate", {sx, sy}, {}, {}, ""});
    }
    return moves;
}

std::vector<Move> generate_all_valid_moves(const Board& board, const std::string& player, const std::vector<int>& score_cols) {
    std::vector<Move> all_moves;
    if (board.empty() || board[0].empty()) return all_moves;
    int rows = board.size();
    int cols = board[0].size();
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (!board[r][c].empty() && board[r][c].at("owner") == player) {
                auto piece_moves = compute_valid_moves_for_piece(board, c, r, player, score_cols);
                all_moves.insert(all_moves.end(), piece_moves.begin(), piece_moves.end());
            }
        }
    }
    return all_moves;
}

Board apply_move(Board board, const Move& move, const std::string& player) {
    if (move.from_pos.empty()) return board; // Handle empty move
    int fx = move.from_pos[0], fy = move.from_pos[1];
    
    if (move.action == "move") {
        int tx = move.to_pos[0], ty = move.to_pos[1];
        board[ty][tx] = board[fy][fx];
        board[fy][fx].clear();
    } else if (move.action == "push") {
        int tx = move.to_pos[0], ty = move.to_pos[1];
        int px = move.pushed_to[0], py = move.pushed_to[1];
        board[py][px] = board[ty][tx];
        board[ty][tx] = board[fy][fx];
        board[fy][fx].clear();
        if (board[ty][tx].at("side") == "river") {
            board[ty][tx]["side"] = "stone";
            board[ty][tx]["orientation"] = "";
        }
    } else if (move.action == "flip") {
        if (board[fy][fx].at("side") == "stone") {
            board[fy][fx]["side"] = "river";
            board[fy][fx]["orientation"] = move.orientation;
        } else {
            board[fy][fx]["side"] = "stone";
            board[fy][fx]["orientation"] = "";
        }
    } else if (move.action == "rotate") {
        board[fy][fx]["orientation"] = (board[fy][fx].at("orientation") == "horizontal") ? "vertical" : "horizontal";
    }
    return board;
}

std::string check_win(const Board& board, int rows, int cols, const std::vector<int>& score_cols) {
    // This needs to be dynamic based on win_count
    int circle_count = 0, square_count = 0;
    int top = top_score_row(), bot = bottom_score_row(rows);
    
    int win_count = 4; // Default
    if (rows == 15) win_count = 5;
    else if (rows == 17) win_count = 6;
    
    for (int c : score_cols) {
        if (!board[top][c].empty() && board[top][c].at("owner") == "circle" && board[top][c].at("side") == "stone")
            circle_count++;
        if (!board[bot][c].empty() && board[bot][c].at("owner") == "square" && board[bot][c].at("side") == "stone")
            square_count++;
    }
    if (circle_count >= win_count) return "circle";
    if (square_count >= win_count) return "square";
    return "";
}


// --- Action Space Mapping (now a class) ---
class MoveMapper {
private:
    std::map<std::vector<std::string>, int> move_to_idx;
    int total_moves = 0;

    void add_mapping(const std::vector<std::string>& key) {
        move_to_idx[key] = total_moves++;
    }

public:
    int TOTAL_POSSIBLE_MOVES;

    MoveMapper(int rows, int cols) {
        // 1. Move/Push Intents
        std::vector<std::pair<int, int>> dirs = {{-1, 0}, {0, 1}, {1, 0}, {0, -1}};
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                for (const auto& dir : dirs) {
                    add_mapping({"move", std::to_string(r), std::to_string(c), std::to_string(dir.first), std::to_string(dir.second)});
                }
            }
        }
        // 2. Flip (Stone -> River)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                add_mapping({"flip_to_horiz", std::to_string(r), std::to_string(c)});
                add_mapping({"flip_to_vert", std::to_string(r), std::to_string(c)});
            }
        }
        // 3. Flip (River -> Stone)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                add_mapping({"flip_to_stone", std::to_string(r), std::to_string(c)});
            }
        }
        // 4. Rotate (River)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                add_mapping({"rotate", std::to_string(r), std::to_string(c)});
            }
        }
        TOTAL_POSSIBLE_MOVES = total_moves;
    }

    std::vector<std::string> move_to_key(const Move& move) const {
        int r = move.from_pos[1];
        int c = move.from_pos[0];

        if (move.action == "move" || move.action == "push") {
            int to_r = move.to_pos[1];
            int to_c = move.to_pos[0];
            int dr = to_r - r;
            int dc = to_c - c;
            
            if (dr > 0) dr = 1; else if (dr < 0) dr = -1;
            if (dc > 0) dc = 1; else if (dc < 0) dc = -1;
            
            if (dr != 0 && dc != 0) {
                 if (std::abs(dr) > std::abs(dc)) dc = 0; else dr = 0;
            }
            return {"move", std::to_string(r), std::to_string(c), std::to_string(dr), std::to_string(dc)};
        }
        else if (move.action == "flip") {
            if (move.orientation == "horizontal")
                return {"flip_to_horiz", std::to_string(r), std::to_string(c)};
            else if (move.orientation == "vertical")
                return {"flip_to_vert", std::to_string(r), std::to_string(c)};
            else
                return {"flip_to_stone", std::to_string(r), std::to_string(c)};
        }
        else if (move.action == "rotate") {
            return {"rotate", std::to_string(r), std::to_string(c)};
        }
        return {};
    }

    int get_index(const Move& move) const {
        auto key = move_to_key(move);
        if (key.empty()) return -1;
        if (move_to_idx.count(key)) {
            return move_to_idx.at(key);
        }
        return -1;
    }
};

// --- Global Variables: One for each model size ---
std::shared_ptr<torch::jit::script::Module> g_network_small = nullptr;
std::shared_ptr<torch::jit::script::Module> g_network_medium = nullptr;
std::shared_ptr<torch::jit::script::Module> g_network_large = nullptr;

std::unique_ptr<MoveMapper> g_mapper_small = nullptr;
std::unique_ptr<MoveMapper> g_mapper_medium = nullptr;
std::unique_ptr<MoveMapper> g_mapper_large = nullptr;

// --- MCTS Node ---
struct MCTSNode {
    std::shared_ptr<MCTSNode> parent;
    std::map<int, std::shared_ptr<MCTSNode>> children; // {move_index: Node}
    int visit_count = 0;
    double total_value = 0.0;
    double prior_p;
    Move move; // The move that led to this node

    MCTSNode(std::shared_ptr<MCTSNode> p, double prior, Move m) : parent(p), prior_p(prior), move(m) {}

    std::shared_ptr<MCTSNode> select_child() {
        std::shared_ptr<MCTSNode> best_child = nullptr;
        double best_score = -1e9;

        for (auto const& [move_idx, child] : children) {
            double Q = (child->visit_count == 0) ? 0 : (-child->total_value / child->visit_count);
            double U = C_PUCT * child->prior_p * std::sqrt(visit_count) / (1 + child->visit_count);
            double score = Q + U;
            if (score > best_score) {
                best_score = score;
                best_child = child;
            }
        }
        return best_child;
    }

    void expand(const torch::Tensor& policy_tensor, const std::map<int, Move>& legal_moves) {
        auto policy_accessor = policy_tensor.accessor<float, 1>();
        for (auto const& [move_idx, move] : legal_moves) {
            if (children.find(move_idx) == children.end()) {
                double prior = 0.0;
                if(move_idx >= 0 && move_idx < policy_accessor.size(0)) {
                    prior = policy_accessor[move_idx];
                }
                children[move_idx] = std::make_shared<MCTSNode>(
                    this->parent, prior, move
                );
            }
        }
    }

    void backpropagate(double value) {
        visit_count++;
        total_value += value;
        if (parent) {
            parent->backpropagate(-value);
        }
    }
};

// --- Helper Functions (C++ / LibTorch) ---
// Now takes rows/cols and does NO padding
torch::Tensor board_to_tensor(const Board& board, const std::string& player, int rows, int cols) {
    auto tensor = torch::zeros({1, NUM_CHANNELS, rows, cols}, torch::kCPU);
    auto accessor = tensor.accessor<float, 4>();
    
    std::string opponent = (player == "circle") ? "square" : "circle";
    float player_val = (player == "circle") ? 1.0f : -1.0f;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const auto& piece = board[r][c];
            if (!piece.empty()) {
                if (piece.at("owner") == player) {
                    if (piece.at("side") == "stone") accessor[0][0][r][c] = 1.0f;
                    else accessor[0][1][r][c] = (piece.at("orientation") == "horizontal") ? 1.0f : -1.0f;
                } else {
                    if (piece.at("side") == "stone") accessor[0][2][r][c] = 1.0f;
                    else accessor[0][3][r][c] = (piece.at("orientation") == "horizontal") ? 1.0f : -1.0f;
                }
            }
            accessor[0][4][r][c] = player_val;
        }
    }
    return tensor;
}

// Now takes the specific mapper to use
std::map<int, Move> get_legal_moves_map(
    const MoveMapper& mapper, 
    const Board& board, 
    const std::string& player, 
    const std::vector<int>& score_cols) 
{
    std::map<int, Move> legal_moves_map;
    auto moves = generate_all_valid_moves(board, player, score_cols);
    
    for (const auto& move : moves) {
        int move_idx = mapper.get_index(move);
        if (move_idx != -1) { 
            legal_moves_map[move_idx] = move;
        }
    }
    return legal_moves_map;
}


// --- Main StudentAgent Class ---
class StudentAgent {
public:
    explicit StudentAgent(std::string player_side) : side(std::move(player_side)) {
        opponent_side = (side == "circle") ? "square" : "circle";
        
        // --- Load ALL THREE models and mappers on init ---
        try {
            if (!g_network_small) {
                g_network_small = std::make_shared<torch::jit::script::Module>(torch::jit::load("model_small.pt"));
                g_network_small->eval();
                g_mapper_small = std::make_unique<MoveMapper>(13, 12);
            }
            if (!g_network_medium) {
                g_network_medium = std::make_shared<torch::jit::script::Module>(torch::jit::load("model_medium.pt"));
                g_network_medium->eval();
                g_mapper_medium = std::make_unique<MoveMapper>(15, 14);
            }
            if (!g_network_large) {
                g_network_large = std::make_shared<torch::jit::script::Module>(torch::jit::load("model_large.pt"));
                g_network_large->eval();
                g_mapper_large = std::make_unique<MoveMapper>(17, 16);
            }
        } catch (const c10::Error& e) {
             // Failed to load models
        }
    }

    Move choose(const Board& board, int rows, int cols, const std::vector<int>& score_cols,
                float current_player_time, float opponent_time) {
        
        // --- 1. Select the correct model and mapper based on board size ---
        std::shared_ptr<torch::jit::script::Module>& current_network = g_network_small;
        MoveMapper* current_mapper = g_mapper_small.get();

        if (rows == 15) {
            current_network = g_network_medium;
            current_mapper = g_mapper_medium.get();
        } else if (rows == 17) {
            current_network = g_network_large;
            current_mapper = g_mapper_large.get();
        }

        if (!current_network || !current_mapper) {
            auto failsafe_moves = generate_all_valid_moves(board, side, score_cols);
            return failsafe_moves.empty() ? Move{} : failsafe_moves[0];
        }
        
        auto time_limit = std::chrono::milliseconds((int)(current_player_time * 1000) - 500);
        if (time_limit.count() <= 100) time_limit = std::chrono::milliseconds(100);
        auto start_time = std::chrono::high_resolution_clock::now();

        // --- 2. Get Root Predictions ---
        auto state_tensor = board_to_tensor(board, side, rows, cols); // Pass dynamic size
        torch::NoGradGuard no_grad; 
        
        auto outputs = current_network->forward({state_tensor}).toTuple();
        auto policy_tensor = outputs->elements()[0].toTensor().cpu();
        auto value_tensor = outputs->elements()[1].toTensor().cpu();
        float root_value = value_tensor.item<float>();

        auto legal_moves = get_legal_moves_map(*current_mapper, board, side, score_cols);
        if (legal_moves.empty()) return {};

        auto root = std::make_shared<MCTSNode>(nullptr, 1.0, Move{});
        root->expand(policy_tensor.squeeze(0), legal_moves);

        // --- 3. MCTS Search Loop ---
        int simulations = 0;
        while(true) {
            auto now = std::chrono::high_resolution_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time) > time_limit)
                break; 

            auto node = root;
            Board sim_board = board;
            std::string sim_player = side;
            std::string opp_player = opponent_side;

            // 1. Select
            while (!node->children.empty()) {
                node = node->select_child();
                sim_board = apply_move(sim_board, node->move, sim_player);
                std::swap(sim_player, opp_player);
            }

            // 2. Expand & Evaluate
            double value = 0.0;
            std::string winner = check_win(sim_board, rows, cols, score_cols);
            
            if (!winner.empty()) {
                value = (winner == side) ? 1.0 : -1.0;
            } else {
                auto leaf_tensor = board_to_tensor(sim_board, sim_player, rows, cols); // Pass dynamic size
                auto leaf_outputs = current_network->forward({leaf_tensor}).toTuple();
                auto leaf_policy = leaf_outputs->elements()[0].toTensor().cpu();
                auto leaf_value = leaf_outputs->elements()[1].toTensor().cpu();
                value = leaf_value.item<float>();
                
                auto sim_legal_moves = get_legal_moves_map(*current_mapper, sim_board, sim_player, score_cols);
                node->expand(leaf_policy.squeeze(0), sim_legal_moves);
            }
            
            // 3. Backpropagate
            node->backpropagate(value);
            simulations++;
        }
        
        // --- 4. Select best move ---
        std::shared_ptr<MCTSNode> best_child = nullptr;
        int max_visits = -1;
        for (auto const& [move_idx, child] : root->children) {
            if (child->visit_count > max_visits) {
                max_visits = child->visit_count;
                best_child = child;
            }
        }
        
        if (!best_child) {
            return legal_moves.empty() ? Move{} : legal_moves.begin()->second;
        }
        
        return best_child->move;
    }

private:
    std::string side;
    std::string opponent_side;
};

// --- PyBind11 Bindings (remains the same) ---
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