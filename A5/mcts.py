# In mcts.py
import numpy as np
import math
import copy
import torch
# --- REMOVED THIS IMPORT ---
# from model import TOTAL_POSSIBLE_MOVES 

class Node:
    # ... (Node class is unchanged) ...
    def __init__(self, parent, prior_p, player):
        self.parent = parent
        self.children = {}  # {move_index: Node}
        self.player = player
        self.visit_count = 0
        self.total_value = 0.0
        self.prior_probability = prior_p

    def select_child(self, c_puct=1.0):
        # ... (unchanged) ...
        best_score = -float('inf')
        best_move_idx = -1
        
        for move_idx, child in self.children.items():
            Q = child.total_value / (1 + child.visit_count)
            Q_from_parent_perspective = -Q 
            U = c_puct * child.prior_probability * \
                (math.sqrt(self.visit_count) / (1 + child.visit_count))
            score = Q_from_parent_perspective + U
            
            if score > best_score:
                best_score = score
                best_move_idx = move_idx
                
        return best_move_idx, self.children[best_move_idx]

    def expand(self, move_policy_from_network, legal_moves_mask, next_player):
        # ... (unchanged) ...
        for move_idx, prob in enumerate(move_policy_from_network):
            if legal_moves_mask[move_idx] == 1.0: # If this move is legal
                self.children[move_idx] = Node(self, prob, next_player)
    
    def backpropagate(self, value):
        # ... (unchanged) ...
        self.visit_count += 1
        self.total_value += value
        if self.parent:
            self.parent.backpropagate(-value)

class MCTS:
    """The main MCTS search class for training."""
    def __init__(self, network, game_env, utils):
        self.network = network
        self.game = game_env
        self.utils = utils
        
        # --- ADDED THIS LINE ---
        # Get the action space size from the utils object
        self.TOTAL_POSSIBLE_MOVES = self.utils.TOTAL_POSSIBLE_MOVES

    def run_search(self, state, num_simulations=100):
        """Runs the MCTS search and returns the best move and the training policy."""
        root_node = Node(None, 1.0, state[1])
        
        # 1. Initial Expansion (Evaluate the root state)
        # ... (This logic is correct from your file) ...
        state_tensor = self.utils.board_to_tensor(state[0], state[1]) 
        
        legal_moves_list = self.game.get_legal_moves(state)
        legal_action_tuples = [self.utils.move_dict_to_tuple(m) for m in legal_moves_list if self.utils.move_dict_to_tuple(m) is not None]
        legal_moves_mask = self.utils.get_legal_moves_mask(legal_action_tuples)
        
        with torch.no_grad():
            log_policy, value = self.network(state_tensor)
        
        policy = torch.exp(log_policy).cpu().numpy()[0]
        value = value.cpu().numpy()[0][0]
        
        policy = policy * legal_moves_mask
        policy_sum = np.sum(policy)
        if policy_sum > 0:
            policy /= policy_sum
        else:
            policy = legal_moves_mask / (np.sum(legal_moves_mask) + 1e-6)
        
        root_node.expand(policy, legal_moves_mask, state[1])
        
        # 2. Run Simulations
        for _ in range(num_simulations):
            node = root_node
            sim_state = copy.deepcopy(state)
            
            # --- Select ---
            while node.children:
                # --- FIXED index_to_move LOGIC ---
                move_idx, node = node.select_child()
                action_tuple = self.utils.index_to_action_tuple(move_idx)
                move_dict = self.utils.tuple_to_move_dict(action_tuple)
                # Unpack the (new_state, reward) tuple and discard the reward
                sim_state, _ = self.game.apply_move(sim_state, move_dict)
            
            # --- Expand & Evaluate ---
            # ... (This logic is correct from your file) ...
            if not self.game.is_terminal(sim_state, 0): # move_count 0 is dummy
                sim_state_tensor = self.utils.board_to_tensor(sim_state[0], sim_state[1])
                
                sim_legal_moves_list = self.game.get_legal_moves(sim_state)
                sim_legal_action_tuples = [self.utils.move_dict_to_tuple(m) for m in sim_legal_moves_list if self.utils.move_dict_to_tuple(m) is not None]
                sim_legal_moves_mask = self.utils.get_legal_moves_mask(sim_legal_action_tuples)

                with torch.no_grad():
                    log_policy, value = self.network(sim_state_tensor)
                
                policy = torch.exp(log_policy).cpu().numpy()[0]
                value = value.cpu().numpy()[0][0]
                
                policy = policy * sim_legal_moves_mask
                policy_sum = np.sum(policy)
                if policy_sum > 0:
                    policy /= policy_sum
                else:
                    policy = sim_legal_moves_mask / (np.sum(sim_legal_moves_mask) + 1e-6)
                
                node.expand(policy, sim_legal_moves_mask, sim_state[1])
            else:
                value = self.game.get_result(sim_state, 0) # move_count 0 is dummy
                if value is None: # Handle non-terminal state
                    value = 0.0 
                
            # --- Backpropagate ---
            node.backpropagate(value)

        # 3. Get Training Policy (based on visit counts)
        # --- FIXED THIS LINE ---
        policy_out = np.zeros(self.TOTAL_POSSIBLE_MOVES)
        for move_idx, child in root_node.children.items():
            policy_out[move_idx] = child.visit_count
        policy_out /= np.sum(policy_out)
        
        best_move_idx = np.argmax(policy_out)
        
        # ... (This logic is correct from your file) ...
        best_action_tuple = self.utils.index_to_action_tuple(best_move_idx)
        best_move_dict = self.utils.tuple_to_move_dict(best_action_tuple)

        return best_move_dict, policy_out