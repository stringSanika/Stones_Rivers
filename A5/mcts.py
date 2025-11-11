# In mcts.py
import numpy as np
import math
import copy
import torch

class Node:
    def __init__(self, parent, prior_p, player):
        self.parent = parent
        self.children = {}  # {move_index: Node}
        self.player = player
        self.visit_count = 0
        self.total_value = 0.0
        self.prior_probability = prior_p

    def select_child(self, c_puct=1.0):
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
        for move_idx, prob in enumerate(move_policy_from_network):
            if legal_moves_mask[move_idx] == 1.0: 
                if move_idx not in self.children:
                    self.children[move_idx] = Node(self, prob, next_player)
    
    def backpropagate(self, value):
        self.visit_count += 1
        self.total_value += value
        if self.parent:
            self.parent.backpropagate(-value)

class MCTS:
    def __init__(self, network, game_env, utils):
        self.network = network
        self.game = game_env
        self.utils = utils
        self.TOTAL_POSSIBLE_MOVES = self.utils.TOTAL_POSSIBLE_MOVES
        self.dirichlet_alpha = 0.3 # For exploration noise
        self.exploration_fraction = 0.25

    def run_search(self, state, num_simulations=100):
        root_node = Node(None, 1.0, state[1])
        
        # 1. Initial Expansion (Evaluate the root state)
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

        # --- Add Dirichlet Noise for exploration ---
        noise = np.random.dirichlet([self.dirichlet_alpha] * int(np.sum(legal_moves_mask)))
        noisy_policy = policy.copy()
        noise_idx = 0
        for i in range(len(noisy_policy)):
            if noisy_policy[i] > 0:
                noisy_policy[i] = (1 - self.exploration_fraction) * noisy_policy[i] + self.exploration_fraction * noise[noise_idx]
                noise_idx += 1
        
        root_node.expand(noisy_policy, legal_moves_mask, state[1])
        
        # 2. Run Simulations
        for _ in range(num_simulations):
            node = root_node
            sim_state = copy.deepcopy(state)
            
            # --- Select ---
            while node.children:
                move_idx, node = node.select_child()
                action_tuple = self.utils.index_to_action_tuple(move_idx)
                move_dict = self.utils.tuple_to_move_dict(action_tuple)
                sim_state, _ = self.game.apply_move(sim_state, move_dict)
            
            # --- Expand & Evaluate ---
            value = 0.0
            terminal_result = self.game.get_result(sim_state, 0)
            
            if terminal_result is None: # Game is not over
                sim_state_tensor = self.utils.board_to_tensor(sim_state[0], sim_state[1])
                
                sim_legal_moves_list = self.game.get_legal_moves(sim_state)
                sim_legal_action_tuples = [self.utils.move_dict_to_tuple(m) for m in sim_legal_moves_list if self.utils.move_dict_to_tuple(m) is not None]
                sim_legal_moves_mask = self.utils.get_legal_moves_mask(sim_legal_action_tuples)

                with torch.no_grad():
                    log_policy, value_tensor = self.network(sim_state_tensor)
                
                value = value_tensor.cpu().numpy()[0][0]
                policy = torch.exp(log_policy).cpu().numpy()[0]
                
                policy = policy * sim_legal_moves_mask
                policy_sum = np.sum(policy)
                if policy_sum > 0:
                    policy /= policy_sum
                else:
                    policy = sim_legal_moves_mask / (np.sum(sim_legal_moves_mask) + 1e-6)
                
                node.expand(policy, sim_legal_moves_mask, sim_state[1])
            else:
                value = terminal_result
                
            # --- Backpropagate ---
            node.backpropagate(value)

        # 3. Get Training Policy (based on visit counts)
        policy_out = np.zeros(self.TOTAL_POSSIBLE_MOVES)
        for move_idx, child in root_node.children.items():
            policy_out[move_idx] = child.visit_count
        policy_out /= np.sum(policy_out)
        
        # Use temperature for move selection (more exploration)
        # For training, we can use temperature = 1
        move_indices = list(root_node.children.keys())
        visit_counts = np.array([root_node.children[i].visit_count for i in move_indices])
        
        # Probabilities based on visit counts
        probs = visit_counts / np.sum(visit_counts)
        # Choose move stochastically for exploration
        chosen_move_idx = np.random.choice(move_indices, p=probs)
        
        best_action_tuple = self.utils.index_to_action_tuple(chosen_move_idx)
        best_move_dict = self.utils.tuple_to_move_dict(best_action_tuple)

        return best_move_dict, policy_out