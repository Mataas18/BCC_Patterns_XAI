"""
Functions to train and validate a PyTorch model.
"""
import torch
import torchvision
import numpy as np
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from utils import normalize_config

# Helper functions to move the terminal cursor
def move_cursor_up(lines=1):
    print(f"\033[{lines}A", end='\r')

def move_cursor_down(lines=1):
    print(f"\033[{lines}B", end='\r')
    
def train_step(model: torch.nn.Module, 
               dataloader: torch.utils.data.DataLoader, 
               loss_fn: torch.nn.Module, 
               optimizer: torch.optim.Optimizer,
               device: torch.device,
               transforms:torchvision.transforms,
               config: dict = None,
               pattern: str = None) -> Tuple[float, float]:
    """Trains a PyTorch model for one epoch.

    Sets the model to training mode and runs the typical training loop
    (forward pass, loss computation, backward pass, optimizer step).

    Args:
        model: PyTorch model to train.
        dataloader: Training `DataLoader`.
        loss_fn: Loss function.
        optimizer: Optimizer.
        device: Compute device (e.g., `"cuda"` or `"cpu"`).

    Returns:
        Tuple `(train_loss, train_accuracy)` averaged over batches.
    """
    # Set model to train mode
    model.train()
    optimizer.train()
    # Initialize accumulators
    train_loss, train_acc = 0, 0
    
    # Iterate over batches
    for batch, batch_data in enumerate(dataloader):
        config = normalize_config(config)
        if not config or 'KFold' not in config.get('Mode', ''):
            X, y = batch_data
        else:
            X, y, name, flag = batch_data

        # Optionally select a single pattern/column (multi-label)
        if pattern is not None:
            y = y[:, np.int8(pattern)]
        
        X = transforms(X)
        
        X, y = X.to(device), y.to(device).to(torch.long)
        
        # 1. Forward pass
        y_pred = model(X)

        # 2. Compute loss
        loss = loss_fn(y_pred, y)
        train_loss += loss.item() 

        # 3. Zero gradients
        optimizer.zero_grad()

        # 4. Backward pass
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

        # Accuracy
        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
        train_acc += (y_pred_class == y).sum().item()/len(y_pred)
        
    # Average per batch
    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    return train_loss, train_acc

def val_step(model: torch.nn.Module, 
              dataloader: torch.utils.data.DataLoader, 
              loss_fn: torch.nn.Module,
              device: torch.device,
              config: dict = None,
              pattern:str = None) -> Tuple[float, float]:
    """Validates a PyTorch model for one epoch.

    Sets the model to eval mode and runs a forward pass over the validation set.

    Args:
        model: PyTorch model to evaluate.
        dataloader: Validation `DataLoader`.
        loss_fn: Loss function.
        device: Compute device (e.g., `"cuda"` or `"cpu"`).

    Returns:
        Tuple `(val_loss, val_accuracy)` averaged over batches.
    """
    # Set model to eval mode
    model.eval() 

    # Initialize accumulators
    val_loss, val_acc = 0, 0
    
    # Inference context
    with torch.inference_mode():
        # Iterate over batches
        for batch, batch_data in enumerate(dataloader):
            
            config = normalize_config(config)
            if not config or 'KFold' not in config.get('Mode', ''):
                X, y = batch_data
            else:
                X, y, name, flag = batch_data
            
            if pattern is not None:
                y = y[:, np.int8(pattern)]

            # Send data to target device
            X, y = X.to(device), y.to(device)

            # 1. Forward pass
            val_pred_logits = model(X)

            # 2. Compute loss
            loss = loss_fn(val_pred_logits, y)
            val_loss += loss.item()

            # Accuracy
            val_pred_labels = val_pred_logits.softmax(1).argmax(dim=1)
            val_acc += ((val_pred_labels == y).sum().item()/len(val_pred_labels))
        

    # Average per batch
    val_loss = val_loss / len(dataloader)
    val_acc = val_acc / len(dataloader)

    return val_loss, val_acc

def train(model: torch.nn.Module, 
          train_dataloader: torch.utils.data.DataLoader, 
          val_dataloader: torch.utils.data.DataLoader, 
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module,
          fine_tuning: bool,
          transforms_train:torchvision.transforms,
          config: dict,
          pattern: str = None) -> Dict[str, List]:
    """Trains and validates a PyTorch model.

    Runs `train_step()` and `val_step()` for the configured number of epochs.

    Args:
        model: PyTorch model to train/validate.
        train_dataloader: Training `DataLoader`.
        val_dataloader: Validation `DataLoader`.
        optimizer: Optimizer.
        loss_fn: Loss function.
        fine_tuning: If `True`, uses fine-tuning epochs.
        transforms_train: Transforms applied to inputs during training.
        config: Configuration dict (includes `epoch`, `Fine_tuning_epochs` and `Device`).
        pattern: Optional pattern index (multi-label case).

    Returns:
        Dict with metric lists per epoch: `train_loss`, `train_acc`, `val_loss`, `val_acc`.
    """
    # Results dictionary
    results = {"train_loss": [],
               "train_acc": [],
               "val_loss": [],
               "val_acc": []
    }
    
    config = normalize_config(config)

    # Make sure model on target device
    model.to(config['Device'])
    if not fine_tuning:
        with tqdm(total=config['epoch'], desc="Training progress", position=0) as tepoch:
            for epoch in range(tepoch.total):
                # Training and validation steps
                train_loss, train_acc = train_step(model=model,
                                                   dataloader=train_dataloader,
                                                   loss_fn=loss_fn,
                                                   optimizer=optimizer,
                                                   device=config['Device'],
                                                   transforms=transforms_train,
                                                   config=config,
                                                   pattern=pattern)
                
                val_loss, val_acc = val_step(model=model,
                                             dataloader=val_dataloader,
                                             loss_fn=loss_fn,
                                             device=config['Device'], 
                                             config=config,
                                             pattern=pattern)
                
                # Update results dictionary
                results["train_loss"].append(train_loss)
                results["train_acc"].append(train_acc)
                results["val_loss"].append(val_loss)
                results["val_acc"].append(val_acc)
                
                # Update progress bar with epoch information
                tepoch.set_postfix(epoch=epoch+1, train_loss=train_loss, train_acc=train_acc, 
                                    val_loss=val_loss, val_acc=val_acc)

                # Move to next epoch
                tepoch.update(1)
    elif fine_tuning:
        with tqdm(total=config['Fine_tuning_epochs'], desc="Training progress", position=0) as tepoch:
            for epoch in range(tepoch.total):
                # Training and validation steps
                train_loss, train_acc = train_step(model=model,
                                                   dataloader=train_dataloader,
                                                   loss_fn=loss_fn,
                                                   optimizer=optimizer,
                                                   device=config['Device'],
                                                   transforms=transforms_train, 
                                                   config=config,
                                                   pattern=pattern)
                
                val_loss, val_acc = val_step(model=model,
                                             dataloader=val_dataloader,
                                             loss_fn=loss_fn,
                                             device=config['Device'],
                                             config=config, 
                                             pattern=pattern)
                
                # Update results dictionary
                results["train_loss"].append(train_loss)
                results["train_acc"].append(train_acc)
                results["val_loss"].append(val_loss)
                results["val_acc"].append(val_acc)
                
                # Update progress bar with epoch information
                tepoch.set_postfix(epoch=epoch+1, train_loss=train_loss, train_acc=train_acc, 
                                    val_loss=val_loss, val_acc=val_acc)

                # Move to next epoch
                tepoch.update(1)
    return results
