# In train.py
import torch
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import numpy as np
import argparse # <-- IMPORTED
import os

from model import GameNetwork, NUM_CHANNELS
from mcts import MCTS
from simple_game_env import Game
from utils import Utils 

# --- Hyperparameters ---
# NUM_EPOCHS = 600
# GAMES_PER_EPOCH = 30
NUM_EPOCHS = 5
GAMES_PER_EPOCH = 1
BATCH_SIZE = 32
REPLAY_BUFFER_SIZE = 50000
LEARNING_RATE = 0.001

def main():
    # --- 1. Parse Command-Line Arguments ---
    parser = argparse.ArgumentParser(description="Train RL agent for Stones & Rivers")
    parser.add_argument(
        '--board-size', 
        type=str, 
        default='small', 
        choices=['small', 'medium', 'large'],
        help='The board size to train on.'
    )
    args = parser.parse_args()
    
    print(f"Starting training for: {args.board_size} board")
    
    # --- 2. Set up size-specific variables ---
    if args.board_size == 'small':
        ROWS, COLS = 13, 12
    elif args.board_size == 'medium':
        ROWS, COLS = 15, 14
    else: # large
        ROWS, COLS = 17, 16
        
    MODEL_PATH = f"model_{args.board_size}.pth"
    TRACED_MODEL_PATH = f"model_{args.board_size}.pt"

    # --- 3. Initialize size-specific components ---
    game_env = Game(board_size_name=args.board_size)
    utils = Utils(rows=ROWS, cols=COLS)
    network = GameNetwork(
        rows=ROWS, 
        cols=COLS, 
        total_possible_moves=utils.TOTAL_POSSIBLE_MOVES
    )
    
    # Load weights if they already exist to continue training
    if os.path.exists(MODEL_PATH):
        print("Loading existing model weights...")
        network.load_state_dict(torch.load(MODEL_PATH))
        
    optimizer = optim.Adam(network.parameters(), lr=LEARNING_RATE)
    mcts = MCTS(network, game_env, utils)
    
    replay_buffer = deque(maxlen=REPLAY_BUFFER_SIZE)

    print("Starting training...")
    for epoch in range(NUM_EPOCHS):
        print(f"--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        
        for game_num in range(GAMES_PER_EPOCH):
            game_data = [] # This will now store (state, mcts_policy, immediate_reward)
            state = game_env.get_initial_state()
            move_count = 0
            
            while not game_env.is_terminal(state, move_count):
                move, mcts_policy = mcts.run_search(state)
                
                # --- Store state and policy BEFORE the move ---
                game_data.append((state, mcts_policy)) 
                
                # --- Get NEW STATE and IMMEDIATE REWARD from apply_move ---
                (new_state, immediate_reward) = game_env.apply_move(state, move)
                
                # --- Store the reward ---
                game_data[-1] = (state, mcts_policy, immediate_reward)
                
                state = new_state
                move_count += 1
            
            # --- Game is over, get the FINAL result ---
            terminal_result = game_env.get_result(state, move_count) # +1, -1, or 0
            
            # --- Backfill the rewards ---
            running_reward = terminal_result
            
            for (state_data, policy_data, imm_reward) in reversed(game_data):
                # The value of a state is its immediate reward + the value of the next state
                # (This is a simplified temporal-difference update)
                current_value = imm_reward + running_reward
                
                replay_buffer.append((
                    utils.board_to_tensor(state_data[0], state_data[1]), 
                    policy_data, 
                    current_value # <-- Store the calculated value
                ))
                
                # The "value" for the previous state is the value of this state
                # (flipped for the other player)
                running_reward = -current_value 
            
            print(f"Epoch {epoch+1}, Game {game_num+1} finished.")

        # 2. Train the Network
        if len(replay_buffer) < BATCH_SIZE:
            continue
            
        print("Training network...")
        for _ in range(100): 
            batch = random.sample(replay_buffer, BATCH_SIZE)
            
            state_batch_tuple, policy_batch, value_batch = zip(*batch)
            
            # --- FIXED ---
            # state_batch_tuple is already a tuple of tensors. Just cat them.
            state_tensors = torch.cat(state_batch_tuple, dim=0) 
            
            true_policies = torch.tensor(np.array(policy_batch), dtype=torch.float32)
            true_values = torch.tensor(np.array(value_batch), dtype=torch.float32).unsqueeze(1)
            
            pred_policies_logs, pred_values = network(state_tensors)
            
            policy_loss = -torch.sum(true_policies * pred_policies_logs) / BATCH_SIZE
            value_loss = F.mse_loss(pred_values, true_values)
            loss = policy_loss + value_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 3. Save the models with size-specific names
        print(f"Saving models to {MODEL_PATH} and {TRACED_MODEL_PATH}...")
        torch.save(network.state_dict(), MODEL_PATH)

        try:
            network.eval() 
            dummy_input = torch.zeros(1, NUM_CHANNELS, ROWS, COLS)
            traced_model = torch.jit.trace(network, dummy_input)
            traced_model.save(TRACED_MODEL_PATH)
            network.train() 
            print("Traced model saved successfully.")
        except Exception as e:
            print(f"Error saving traced model: {e}")

if __name__ == "__main__":
    main()