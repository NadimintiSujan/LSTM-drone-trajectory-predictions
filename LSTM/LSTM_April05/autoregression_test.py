import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from tqdm import tqdm
import numpy as np
import pytorch_lightning as pl
from lstm_lightning import LSTMTimeSeries
from lstm_lightning import lstm_lightning
import matplotlib.pyplot as plt
import torch.optim as optim

def plot_mse_vs_time(step_losses, sequences_per_second=400,save_path='mse_vs_time.png'):
    """
    Plots MSE loss per step versus time in seconds.

    Args:
        step_losses (list or numpy array): MSE losses calculated at each prediction step.
        sequences_per_second (int): Number of sequences corresponding to 1 second (default: 400).
    """
    # Convert steps to time in seconds
    total_steps = len(step_losses)
    time_in_seconds = np.arange(total_steps) / sequences_per_second

    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(time_in_seconds, step_losses, label='MSE Loss', color='b')
    plt.xlabel('Time (seconds)')
    plt.ylabel('MSE Loss')
    plt.title('MSE Loss per Step vs Time (in seconds)')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        fname=save_path,
        bbox_inches='tight',  # Remove extra whitespace
        transparent=False,     # White background
        facecolor='white',     # Ensure non-transparent background
        edgecolor='none'       # Remove borders
    )
    # Show the plot
    plt.show()
    plt.close()

# Example usage:
# Assuming `step_losses` is a list of MSE losses from the autoregressive_test function
# plot_mse_vs_time(step_losses, sequences_per_second=400)

def autoregressive_test(model, initial_sequence, ground_truth, seq_length, pred_horizon=400):
    """
    Autoregressive testing with last-element prediction
    Args:
        model: Trained LSTM model (input/output shape: [1, 150, 17])
        initial_sequence: Initial ground truth sequence (shape: [1, seq_length, 17])
        ground_truth: Full ground truth tensor (shape: [total_length, 17])
        seq_length: Window size (150)
        pred_horizon: Number of steps to predict (400)
    Returns:
        predictions: All predicted trajectories (shape: [pred_horizon, 17])
        step_losses: MSE loss for each prediction step
    """
    model.eval()
    device = next(model.parameters()).device
    criterion = nn.MSELoss()
    
    current_seq = initial_sequence.clone().to(device)
    predictions = torch.zeros(pred_horizon, current_seq.size(-1)).to(device)
    step_losses = []
    
    with torch.no_grad():
        for step in range(pred_horizon):
            # Forward pass through model
            output = model(current_seq)  # output shape: [1, 150, 17]
            
            # Extract last element of sequence as prediction
            y_pred_last = output[:, -1, :]  # shape: [1, 17]
            
            # Get ground truth for this step
            gt_idx = step # + seq_length
            y_true = ground_truth[gt_idx].unsqueeze(0).to(device)  # shape: [1, 17]
            
            # Calculate and store loss
            loss = criterion(y_pred_last, y_true)
            step_losses.append(loss.item())
            
            # Store prediction
            predictions[step] = y_pred_last.squeeze()
            
            # Update input sequence: remove oldest, add new prediction
            current_seq = torch.cat([
                current_seq[:, 1:], 
                y_pred_last.unsqueeze(1)  # reshape to [1, 1, 17]
            ], dim=1)  # new shape: [1, 150, 17]

            # print(current_seq.shape)
    
    return predictions, step_losses

def test_autoReg(root,output,model,sequence_length,prediction_horizon):
    all_files = [os.path.join(root, f) for f in os.listdir(root) if f.endswith(".npz")]
    all_files.sort()

    # Calculate split sizes
    n_files = len(all_files)
    train_end = int(0.7 * n_files)
    val_end = train_end + int(0.2 * n_files)

    test_dataset=all_files[val_end:]

    
    for f in tqdm(test_dataset, desc="Loading NPZ files", unit="file"):
        with np.load(f) as data:
                state = data['state']  # 3-5列 (假设有3列)
                obs = data['obs']  # 6-26列 (假设有21列)
                input_seq = np.concatenate((data['state'][0: sequence_length], data['obs'][0: sequence_length]),axis=1)
                target_seq = np.concatenate((data['state'][sequence_length : sequence_length+prediction_horizon], data['obs'][sequence_length:sequence_length+prediction_horizon]),axis=1)
                input_seq=torch.tensor(input_seq,dtype=torch.float32)
                target_seq=torch.tensor(target_seq,dtype=torch.float32)
                input_seq=input_seq.unsqueeze(0)
                # target_seq=target_seq.unsqueeze(0)
                print(input_seq.shape)
                print(target_seq.shape)

                predictions,step_losses=autoregressive_test(model,input_seq,target_seq,seq_length=sequence_length,pred_horizon=prediction_horizon)
                plot_mse_vs_time(step_losses=step_losses,sequences_per_second=400,save_path=output+os.path.basename(f)[:-4]+".png")



if __name__ == "__main__":
    model_path="/blue/iruchkin/vbhole/Seq_length_model_data/lstm-epoch=59-val_mse=0.0000.ckpt"
    root="/blue/iruchkin/vbhole/npz_norm_attacked_random_97/"
    output="/blue/iruchkin/vbhole/Seq_length_model_data/test_autoregression/"

    model = lstm_lightning.load_from_checkpoint(
    checkpoint_path=model_path,
    input_size=17,
    hidden_size=123,
    num_layers=2,
    output_size=17,
    learning_rate=0.0009203920659334729,
    map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
)

    test_autoReg(root,output,model,154,2000)