# In train.py
import torch
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import numpy as np

from model import GameNetwork, NUM_BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH
from mcts import MCTS
from simple_game_env import Game
from utils import Utils 

# --- Hyperparameters ---
NUM_EPOCHS = 20
GAMES_PER_EPOCH = 5
BATCH_SIZE = 32
REPLAY_BUFFER_SIZE = 50000
LEARNING_RATE = 0.001

def main():
    network = GameNetwork()
    optimizer = optim.Adam(network.parameters(), lr=LEARNING_RATE)
    game_env = Game()
    utils = Utils()
    mcts = MCTS(network, game_env, utils)
    
    replay_buffer = deque(maxlen=REPLAY_BUFFER_SIZE)

    print("Starting training...")
    for epoch in range(NUM_EPOCHS):
        print(f"--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        
        # 1. Generate Self-Play Data
        for game_num in range(GAMES_PER_EPOCH):
            game_data = []
            state = game_env.get_initial_state()
            move_count = 0
            
            while not game_env.is_terminal(state, move_count):
                move, mcts_policy = mcts.run_search(state)
                game_data.append((state, mcts_policy))
                state = game_env.apply_move(state, move)
                move_count += 1
            
            result = game_env.get_result(state, move_count)
            
            for state_data, policy_data in game_data:
                # --- FIXED board_to_tensor CALL (ADDED state_data[1] for player) ---
                replay_buffer.append((
                    utils.board_to_tensor(state_data[0], state_data[1]), 
                    policy_data, 
                    result
                ))
                result = -result 
            
            print(f"Epoch {epoch+1}, Game {game_num+1} finished.")
            
        # 2. Train the Network
        if len(replay_buffer) < BATCH_SIZE:
            continue
            
        print("Training network...")
        for _ in range(100): 
            batch = random.sample(replay_buffer, BATCH_SIZE)
            
            # state_batch is a tuple of tensors, needs stacking
            state_batch_tuple, policy_batch, value_batch = zip(*batch)
            
            # --- CORRECTED Stacking ---
            # unsqueeze(0) was already done in utils, so just stack
            state_tensors = torch.cat(state_batch_tuple, dim=0) 
            
            true_policies = torch.tensor(np.array(policy_batch), dtype=torch.float32)
            true_values = torch.tensor(np.array(value_batch), dtype=torch.float32).unsqueeze(1)
            
            pred_policies_logs, pred_values = network(state_tensors)
            
            # Use negative log-likelihood for policy loss
            policy_loss = -torch.sum(true_policies * pred_policies_logs) / BATCH_SIZE
            value_loss = F.mse_loss(pred_values, true_values)
            loss = policy_loss + value_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 3. Save the model (both .pth for Python and .pt for C++)
        print("Saving models...")
        # Save the standard .pth state dict
        torch.save(network.state_dict(), "model.pth")

        # --- ADDED: Save the TRACED model for C++ (LibTorch) ---
        try:
            print("Saving traced model (model.pt) for C++...")
            network.eval() # Put model in eval mode for tracing
            # Create a dummy input with the correct size
            dummy_input = torch.zeros(1, NUM_BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH)
            traced_model = torch.jit.trace(network, dummy_input)
            traced_model.save("model.pt") # Save as .pt
            network.train() # Put model back in train mode
            print("Traced model saved successfully.")
        except Exception as e:
            print(f"Error saving traced model: {e}")

if __name__ == "__main__":
    main()