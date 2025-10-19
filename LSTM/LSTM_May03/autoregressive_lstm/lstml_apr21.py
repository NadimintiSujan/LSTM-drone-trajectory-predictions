import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"
import numpy as np
import pandas as pd
import pickle
import argparse
import torch
strategy = 'ddp' if torch.cuda.device_count() > 1 else 'auto'
print(f"[INFO] Using strategy: {strategy} with {torch.cuda.device_count()} GPU(s)")
torch.set_float32_matmul_precision('medium')  # or 'high'
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
from tqdm import tqdm
from bisect import bisect
import math
import optuna
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint,EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger

root="/blue/iruchkin/snadiminti/APRIL_21/ninput2000_1/1_DOS_ATTACK_ASD_NPZ/"
output_dir="/blue/iruchkin/snadiminti/APRIL_21/ninput2000_1/Train_500_nofd/"

# -------------- 数据加载 --------------
class _NPZDataset(torch.utils.data.Dataset):
    def __init__(self, root, sequence_length=50, prediction_horizon=2000, use_subset=False): #line26
        """
        读取 .npz 文件，并构建用于训练的 Dataset。

        Args:
            root (str): .npz 文件所在目录
            sequence_length (int): 输入的时间序列长度
        """
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self._files = [os.path.join(root, f) for f in os.listdir(root) if f.endswith(".npz")]
        self._files.sort()
        
        if use_subset:  # ✅ truncate early here
            original_len = len(self._files)
            self._files = self._files[:int(0.2 * original_len)]
            print(f"[DEBUG] Using only 20% of files: {len(self._files)} / {original_len}")

        self._buffer = []
        self._cum_size = [0]
        self.load_next_buffer()

    def load_next_buffer(self):
        """ 加载文件到 buffer """
        self._buffer = []
        self._cum_size = [0]

        for f in tqdm(self._files, desc="Loading NPZ files", unit="file"):
            with np.load(f) as data:
                state = data['state']  # 3-5列 (假设有3列)
                obs = data['obs']  # 6-26列 (假设有21列)
                #

                self._buffer.append({'state': state, 'obs': obs})
                self._cum_size.append(self._cum_size[-1] + len(obs) - self.sequence_length - self.prediction_horizon + 1)

        print(self._cum_size)

    def __len__(self):
        return self._cum_size[-1]

    def __getitem__(self, idx):
        file_index = bisect(self._cum_size, idx) - 1
        seq_index = idx - self._cum_size[file_index]
        data = self._buffer[file_index]
    
        if seq_index + self.sequence_length + self.prediction_horizon > len(data['obs']):
            raise IndexError("Sequence + horizon exceeds data bounds")
        
        input_state = data['state'][seq_index: seq_index + self.sequence_length, :6]  # first 6 columns are state + delta_state
        input_obs = data['obs'][seq_index: seq_index + self.sequence_length, :]       # all 15 obs features
        input_seq = np.concatenate((input_state, input_obs), axis=1)  # shape: (seq_len, 21)

        # Target: state[0:3] + obs (15 features)
        target_state = data['state'][seq_index + self.sequence_length: seq_index + self.sequence_length + self.prediction_horizon, :3]
        target_obs = data['obs'][seq_index + self.sequence_length: seq_index + self.sequence_length + self.prediction_horizon, :]
        target_seq = np.concatenate((target_state, target_obs), axis=1)  # shape: (horizon, 18)

        return torch.tensor(input_seq, dtype=torch.float32), torch.tensor(target_seq, dtype=torch.float32)




class LSTMTimeSeries(nn.Module):
    def __init__(self, input_size=21, hidden_size=64, num_layers=2, output_size=18):
        """
        input_size: 输入维度 (14)
        hidden_size: LSTM 隐藏层大小
        num_layers: LSTM 层数
        output_size: 输出维度 (10)
        """
        super(LSTMTimeSeries, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM 层
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)

        # 全连接层
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """
        x: [batch_size, sequence_length, input_size]
        输出: [batch_size, sequence_length, output_size]
        """
        batch_size = x.shape[0]

        # 初始化 LSTM 的隐藏状态
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)

        # LSTM 计算
        out, _ = self.lstm(x, (h0, c0))

        # 通过全连接层
        out = self.fc(out)

        return out
    
#--------------- Lightning PyTorch Model -------------
class lstm_lightning(pl.LightningModule):
    def __init__(self,input_size,hidden_size,num_layers,output_size,learning_rate=1e-3):
        super(lstm_lightning,self).__init__()

        # Add this line to save hyperparameters
        self.save_hyperparameters()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.learning_rate = learning_rate

        self.lstm=LSTMTimeSeries(input_size,hidden_size,num_layers,output_size)

        self.mse_loss=nn.MSELoss()
    
    def map_true_to_input(self, true_next, last_sequence_pos):
        """
        Map true_next (18 features) + last position -> 21 features input (with true delta)
        true_next: true [position_n/e/d + obs (15)] from dataset
        last_sequence_pos: [B, 3] position_n/e/d at previous step
        """
        true_current_pos = true_next[:, :3]
        delta_pos = true_current_pos - last_sequence_pos  # true delta
        obs = true_next[:, 3:]
        return torch.cat([true_current_pos, delta_pos, obs], dim=1)  # [B, 21]

    
    def map_output_to_input(self, predicted_output, last_sequence_pos):
        """
        During inference: map predicted output (18 features) to input (21 features).
        - predicted_output: [position_n/e/d + obs (15)]
        - last_sequence_pos: previous predicted position to calculate delta
        Returns: [B, 21] input for next step
        """
        predicted_current_pos = predicted_output[:, :3]          # [position_n/e/d]
        delta_pos = predicted_current_pos - last_sequence_pos    # calculate delta from predicted positions
        obs = predicted_output[:, 3:]                            # [15 obs]

        return torch.cat([predicted_current_pos, delta_pos, obs], dim=1)  # [B, 21]

    
    def training_step(self, batch, batch_idx):
        inputs, targets = batch  # inputs: [B, seq_len, 21], targets: [B, horizon, 18]
        sequence = inputs.clone()
        prediction_horizon = targets.size(1)
        loss = 0.0

        for t in range(prediction_horizon):
            output = self.lstm(sequence)           # output: [B, seq_len, 18]
            next_pred = output[:, -1, :]           # predicted [B, 18]
            true_next = targets[:, t, :]           # true value [B, 18]
            loss += self.mse_loss(next_pred, true_next)

            # Teacher Forcing: Use true_next to build 21-dim next input
            last_pos = sequence[:, -1, :3]  # [B, 3]
            next_input = self.map_true_to_input(true_next, last_pos)  # [B, 21]
            next_input_expanded = next_input.unsqueeze(1)  # [B, 1, 21]
            sequence = torch.cat([sequence[:, 1:, :], next_input_expanded], dim=1)

        loss = loss / prediction_horizon  # average loss over time
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        return loss


    
    def validation_step(self, batch, batch_idx):
        inputs, targets = batch  # inputs: [B, 100, 21], targets: [B, 2000, 18]
        sequence = inputs.clone()
        prediction_horizon = targets.size(1)
        predictions = []

        for t in range(prediction_horizon):
            output = self.lstm(sequence)           # [B, 100, 18]
            next_pred = output[:, -1, :]           # [B, 18]
            predictions.append(next_pred)

            # Calculate delta from predicted positions
            last_pos = sequence[:, -1, :3]  # [B, 3] last position_n/e/d
            next_input = self.map_output_to_input(next_pred, last_pos)  # [B, 21]
            next_pred_expanded = next_input.unsqueeze(1)  # [B, 1, 21]
            sequence = torch.cat([sequence[:, 1:, :], next_pred_expanded], dim=1)

        predictions = torch.stack(predictions, dim=1)  # [B, 2000, 18]
        mse = self.mse_loss(predictions, targets)
        mae = torch.mean(torch.abs(predictions - targets))

        self.log('val_mse', mse, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.log('val_mae', mae, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

        return {'val_mse': mse, 'val_mae': mae}


    
    def test_step(self, batch, batch_idx):
        inputs, targets = batch  # inputs: [B, seq_len, 21], targets: [B, horizon, 18]
        sequence = inputs.clone()
        prediction_horizon = targets.size(1)
        predictions = []

        for t in range(prediction_horizon):
            output = self.lstm(sequence)           # output: [B, seq_len, 18]
            next_pred = output[:, -1, :]           # [B, 18]
            predictions.append(next_pred)

            # Calculate delta from predicted positions
            last_pos = sequence[:, -1, :3]  # last known position [B, 3]
            next_input = self.map_output_to_input(next_pred, last_pos)  # [B, 21]
            next_pred_expanded = next_input.unsqueeze(1)  # [B, 1, 21]
            sequence = torch.cat([sequence[:, 1:, :], next_pred_expanded], dim=1)

        predictions = torch.stack(predictions, dim=1)  # [B, prediction_horizon, 18]
        mse = self.mse_loss(predictions, targets)
        mae = torch.mean(torch.abs(predictions - targets))

        self.log('test_mse', mse, on_epoch=True, logger=True, sync_dist=True)
        self.log('test_mae', mae, on_epoch=True, logger=True, sync_dist=True)

        return {
            'test_mse': mse,
            'test_mae': mae,
            'inputs': inputs.cpu().numpy(),
            'predictions': predictions.cpu().numpy(),
            'targets': targets.cpu().numpy()
        }


    
    def configure_optimizers(self):
        return optim.Adam(self.lstm.parameters(),lr=self.learning_rate)



def autoregressive_forecast(model, initial_input, prediction_steps):
    model.eval()
    device = next(model.parameters()).device
    current_input = initial_input.clone().to(device)
    predictions = []

    for _ in range(prediction_steps):
        with torch.no_grad():
            output = model.lstm(current_input)
            next_step = output[:, -1, :]  # [B, 18]
        predictions.append(next_step.squeeze(0))

        last_pos = current_input[:, -1, :3]  # [1, 3]
        #next_input = model.map_output_to_input(next_step, last_pos.unsqueeze(0))  # [1, 21]
        next_input = model.map_output_to_input(next_step, last_pos)  # <-- Correct version
        current_input = torch.cat([current_input[:, 1:], next_input.unsqueeze(1)], dim=1)

    return torch.stack(predictions)




# --------------- Data Module ---------------
class TimeSeriesDataModule(pl.LightningDataModule):
    def __init__(self, root, sequence_length=50, batch_size=32, num_workers=4, prediction_horizon=2000, use_subset=False):
        
        """
        PyTorch Lightning data module for time series data.
        
        Args:
            root: Directory containing .npz files
            sequence_length: Length of input time series
            batch_size: Batch size
            num_workers: Number of worker processes for data loading
        """
        super(TimeSeriesDataModule, self).__init__()
        self.root = root
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prediction_horizon = prediction_horizon
        self.use_subset = use_subset
        
    def setup(self, stage=None):
        """
        Load dataset and create train/val/test splits.
        """
        self.dataset = _NPZDataset(
            self.root,
            self.sequence_length,
            prediction_horizon=self.prediction_horizon,
            use_subset=self.use_subset
        )

        # ✅ Apply subset to 10% of sequence data, not just files
        if getattr(self, "use_subset", False):
            original_len = len(self.dataset)
            new_len = int(0.1 * original_len)
            print(f"[DEBUG] Subsetting full dataset of {original_len} to {new_len} samples (10%)")
            self.dataset = torch.utils.data.Subset(self.dataset, torch.arange(0, new_len))
            len_dataset = new_len  # ✅ correct value after subsetting
        else:
            len_dataset = len(self.dataset)

        # Split ratios
        self.train_split = math.floor(len_dataset * 0.7)
        self.val_split = math.floor(len_dataset * 0.2)

        # Debug info
        print(f"[DEBUG] Total dataset size: {len_dataset}")
        print(f"[DEBUG] Train size: {self.train_split}")
        print(f"[DEBUG] Validation size: {self.val_split}")
        print(f"[DEBUG] Test size: {len_dataset - (self.train_split + self.val_split)}")
        print(f"[DEBUG] Batch size: {self.batch_size}")
        print(f"[DEBUG] Train steps per epoch: {self.train_split // self.batch_size}")

        # Create dataset splits
        self.train_dataset = torch.utils.data.Subset(self.dataset, torch.arange(0, self.train_split))
        self.val_dataset = torch.utils.data.Subset(self.dataset, torch.arange(self.train_split, self.train_split + self.val_split))
        self.test_dataset = torch.utils.data.Subset(self.dataset, torch.arange(self.train_split + self.val_split, len_dataset))

    
    def train_dataloader(self):
        """
        Create training dataloader.
        
        Returns:
            Training dataloader
        """
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True
        )
    
    def val_dataloader(self):
        """
        Create validation dataloader.
        
        Returns:
            Validation dataloader
        """
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True
        )
    
    def test_dataloader(self):
        """
        Create test dataloader.
        
        Returns:
            Test dataloader
        """
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True
        )

class OptunaCallback(pl.Callback):
    def __init__(self,trial,monitor='val_mse'):
        """
        PyTorch Lightning callback for Optuna integration.
        
        Args:
            trial: Optuna trial object
            monitor: Metric to monitor for pruning
        """
        super(OptunaCallback,self).__init__()
        self.trial=trial
        self.monitor=monitor
    
    def on_validation_end(self, trainer, pl_module):
        """
        Report metrics to Optuna at the end of validation.
        
        Args:
            trainer: PyTorch Lightning trainer
            pl_module: PyTorch Lightning module
        """

        # get current epoch
        epoch=trainer.current_epoch

        # get monitored metric
        metrics=trainer.callback_metrics
        metric_value=metrics.get(self.monitor)

        if metric_value is not None:
            # report to optuna
            self.trial.report(metric_value.item(),step=epoch)

            # check if trial should be pruned
            if self.trial.should_prune():
                raise optuna.TrialPruned()
            

def objective(trial):
    global output_dir,root
    """
    Objective function for Optuna optimization.
    
    Args:
        trial: Optuna trial object
        
    Returns:
        Validation MSE
    """

    # Suggest hyperparameters
    sequence_length=trial.suggest_int("sequence_length",50,120)
    batch_size=trial.suggest_int("batch_size",16,48)
    num_epochs=trial.suggest_int("num_epochs",10,20)
    learning_rate=trial.suggest_float("learning_rate",1e-5 * math.sqrt(3),1e-2 * math.sqrt(3),log=True)
    hidden_size=trial.suggest_int("hidden_size",32,96)
    num_layers=trial.suggest_int("num_layers",1,3)

    # Define root directory and output directory
    #root="/blue/iruchkin//npz_norm_attacked_random_97/"
    #output_dir="/blue/iruchkin/Seq_length_model_data/"

    # create data module
    data_module=TimeSeriesDataModule(root=root,sequence_length=sequence_length,batch_size=batch_size,num_workers=4,prediction_horizon=500,use_subset=True)  #line415!!!

    # create model
    model=lstm_lightning(input_size=21,hidden_size=hidden_size,num_layers=num_layers,output_size=18,learning_rate=learning_rate)

    # create pytorch lightning callbacks
    early_stopping=EarlyStopping(monitor='val_mse',patience=15,mode='min')

    checkpoint_callback=ModelCheckpoint(dirpath=output_dir,filename='lstm-{epoch:02d}-{val_mse:.9f}',monitor='val_mse',mode='min',save_top_k=1)

    optuna_callback=OptunaCallback(trial,monitor='val_mse')

    # create logger
    logger = TensorBoardLogger(output_dir, name="optuna_logs", default_hp_metric=False)

    #create trainer
    trainer=pl.Trainer(max_epochs=num_epochs,accelerator='gpu',devices=-1,strategy=strategy,precision=16,callbacks=[early_stopping,checkpoint_callback,optuna_callback],logger=logger,log_every_n_steps=10,deterministic=True) #devices=1,strategy='auto' ##line415

    print(f"[Trial {trial.number}] Trying: SL={sequence_length}, BS={batch_size}, LR={learning_rate:.2e}, HS={hidden_size}, NL={num_layers}")

    # train model
    try:
        trainer.fit(model, data_module)
    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            print(f"[Trial {trial.number}] OOM error. Skipping trial.")
            raise optuna.exceptions.TrialPruned()
        else:
            raise

    # get best validation mse
    best_val_mse=checkpoint_callback.best_model_score.item()

    # Store hyperparameters and MSE for each trial
    trial.set_user_attr("batch_size", batch_size)
    trial.set_user_attr("num_epochs", num_epochs)
    trial.set_user_attr("learning_rate", learning_rate)
    trial.set_user_attr("hidden_size", hidden_size)
    trial.set_user_attr("num_layers", num_layers)
    trial.set_user_attr("mse", best_val_mse)

    return best_val_mse

# Callback to save the study after every trial is done
def save_study_callback(study, trial):
    global output_dir

    checkpoint_dir = os.path.join(output_dir, "lstm_lightning_study_ckpt/")
    os.makedirs(checkpoint_dir, exist_ok=True)  # ✅ Ensures directory exists

    checkpoint_path = os.path.join(checkpoint_dir, f"study_checkpoint_{trial.number}.pkl")
    with open(checkpoint_path, "wb") as f:
        pickle.dump(study, f)

def optimize():
    global output_dir
    """
    Run Optuna optimization.
    
    Returns:
        Best hyperparameters
    """
    # create optuna study
    study=optuna.create_study(direction="minimize")
    study.optimize(objective,n_trials=10,callbacks=[save_study_callback])

    #define a threshold for convergence
    threshold = 1e-6


    # extract the best values from completed trials
    best_values=[trial.value for trial in study.trials if trial.state==optuna.trial.TrialState.COMPLETE]
    print(f"Best values so far: {best_values}")

    # Check for convergence based on small variance in recent trials
    if len(best_values) >= 5 and np.std(best_values[-5:]) < threshold:
        print("Convergence detected.")
    else:
        print("No convergence detected. Extending trials.")
        study.optimize(objective, n_trials=3)  # Extend by another set of trials

    print("Best Hyperparameters:", study.best_params)

    # Save study results
    #output_dir = "/blue/iruchkin/snadimtinti/Seq_length_model_data/"

    with open(output_dir + "lightning_trial_study.pkl", "wb") as f:
        pickle.dump(study, f)

    # Extract trial results
    trial_results = []
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            trial_results.append({
                "trial_number": trial.number,
                "sequence_length": trial.params.get("sequence_length"),
                "batch_size": trial.params.get("batch_size"),
                "num_epochs": trial.params.get("num_epochs"),
                "learning_rate": trial.params.get("learning_rate"),
                "hidden_size": trial.params.get("hidden_size"),
                "num_layers": trial.params.get("num_layers"),
                "mse": trial.value
            })
    
    with open(output_dir + "lightning_trial_results.pkl", "wb") as f:
        pickle.dump(trial_results, f)
    
    print("Trial results saved.")
    
    return study.best_params

def main():
    
    """
    Main function to run training with best hyperparameters or optimization.
    """
    parser = argparse.ArgumentParser(description='PyTorch Lightning LSTM Training')
    parser.add_argument('--root', type=str, default="/blue/iruchkin/snadiminti/APRIL_21/ninput2000_1/1_DOS_ATTACK_ASD_NPZ/",
                        help='Directory containing .npz files')
    parser.add_argument('--output_dir', type=str, default="/blue/iruchkin/snadiminti/APRIL_21/ninput2000_1/Train_500_nofd/",
                        help='Output directory for model and results')

    parser.add_argument('--sequence_length', type=int, default=100,
                        help='Length of input time series')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=15,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate for optimizer')
    parser.add_argument('--hidden_size', type=int, default=52,
                        help='LSTM hidden layer size')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='Number of LSTM layers')
    parser.add_argument('--optimize', action='store_true',
                        help='Run hyperparameter optimization')
    parser.add_argument('--test', action='store_true',
                        help='Run testing on best model')
    parser.add_argument('--prediction_horizon', type=int, default=2000,
                    help='Number of timesteps to predict into the future')
    parser.add_argument('--fast_debug', action='store_true', help='Use 20% of files for quick testing')



    args = parser.parse_args()
    
    if args.optimize:
        # Run hyperparameter optimization
        best_params = optimize()
        print("Optimization completed. Best parameters:", best_params)
    else:
        # Create data module
        data_module = TimeSeriesDataModule(
            root=args.root,
            sequence_length=args.sequence_length,
            batch_size=args.batch_size,
            num_workers=4,
            prediction_horizon=args.prediction_horizon,
            use_subset=args.fast_debug
        )
        
        # Create model
        model = lstm_lightning(
            input_size=21,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            output_size=18,
            learning_rate=args.learning_rate
        )
        
        # Create callbacks
        checkpoint_callback = ModelCheckpoint(
            dirpath=args.output_dir,
            filename='lstm-{epoch:02d}-{val_mse:.9f}',
            monitor='val_mse',
            mode='min',
            save_top_k=1
        )
        
        early_stopping = EarlyStopping(
            monitor='val_mse',
            patience=10,
            mode='min'
        )
        
        # Create logger
        logger = TensorBoardLogger(args.output_dir, name="lstm_lightning")
        
        # Create trainer
        trainer = pl.Trainer(
            max_epochs=args.num_epochs,
            accelerator='gpu',
            devices=-1,  # Use all available GPUs #1 ##line578
            strategy=strategy,  #auto #line579 
            callbacks=[early_stopping, checkpoint_callback],
            logger=logger,
            log_every_n_steps=10,
            deterministic=True
        )
        
        #model_path="/blue/iruchkin/snadiminti/APRIL_07/lstm-epoch=01-val_mse=0.048848227.ckpt"
        
        if args.test and os.path.exists(model_path):
            print("testing")
    
            # Test best model (optional)
            trainer.test(model=model, datamodule=data_module, ckpt_path=model_path) #ckpt_path=model_path #line592

            # Run autoregressive inference on a sample
            sample_batch = next(iter(data_module.test_dataloader()))
            sample_input = sample_batch[0][0:1]  # shape: [1, seq_len, input_size]

            predicted_steps = args.prediction_horizon
            predicted_2000 = autoregressive_forecast(model, sample_input, prediction_steps=predicted_steps)
            print(f"Autoregressive forecast ({predicted_steps} steps) shape: {predicted_2000.shape}")
            
            # Compute MSE against ground truth
            sample_target = sample_batch[1][0:1, -predicted_steps:, :]  # last 2000 ground-truth timesteps
            true_2000 = sample_target.squeeze(0)
            mse_autoreg = F.mse_loss(predicted_2000, true_2000)
            print(f"Autoregressive 2000-step MSE: {mse_autoreg.item():.6f}")
            
            mae_autoreg = torch.mean(torch.abs(predicted_2000 - true_2000))
            print(f"Autoregressive 2000-step MAE: {mae_autoreg.item():.6f}")
            
        else:
            # Train model
            trainer.fit(model, data_module)
            
            # Test model
            # trainer.test(model=model, datamodule=data_module, ckpt_path=checkpoint_callback.best_model_path)
            print(f"Training and validation completed. Model saved to {checkpoint_callback.best_model_path}")

if __name__=="__main__":
    main()