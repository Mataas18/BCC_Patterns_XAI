import os
import cv2
import json
import torch
import shutil
import asyncio
import filecmp
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import seaborn as sns
import torch.nn as nn
from torch import Tensor
from itertools import chain
from datetime import datetime
import matplotlib.pyplot as plt
import torch.nn.functional as F
from openpyxl import load_workbook
from typing import Optional, Sequence
from torch.nn._reduction import get_enum
from torch.utils.data import ConcatDataset
from torch.nn.functional import interpolate
from sklearn.metrics import confusion_matrix
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule
from sklearn.model_selection import StratifiedKFold
from torchvision.transforms import v2 as transforms
from torchvision.transforms.functional import to_pil_image
from torch.utils.data import Dataset, DataLoader, random_split

"""
Project helper classes and utilities.
"""

def normalize_config(config: Optional[dict]) -> dict:
    """
    Returns a shallow copy of the configuration dictionary.

    All code in this repository expects English configuration keys.
    """
    if config is None:
        return {}
    return dict(config)


def get_env(*names: str, default: Optional[str] = None) -> Optional[str]:
    """
    Returns the first environment variable value found among `names`.
    """
    for name in names:
        value = os.getenv(name)
        if value is not None:
            return value
    return default

class MultiLabelDataset(Dataset):
    def __init__(self, csv_file, image_path, transform=None, config=None, column_index=None):
        self.data_frame = pd.read_csv(csv_file)
        self.transform = transform
        self.image_path = image_path
        self.config = normalize_config(config)
        self.class_weights = self.calculate_class_weights()
        self.column_index = column_index
        
    def __len__(self):
        return len(self.data_frame)

    def parse_labels(self, labels_str):
        """
        Converts a label string into an integer (`long`) tensor.

        Args:
            labels_str (str): Label string to convert.

        Returns:
            torch.Tensor: Converted labels as `torch.long`.
        """
        labels_str = labels_str.strip('[] ')  # Remove brackets and spaces
        labels_list = [float(label) for label in labels_str.split()]  # Split on whitespace
        return torch.tensor(labels_list, dtype=torch.long)

    def calculate_class_weights(self):
        """
        Computes per-class weights for the dataset.

        Returns:
            torch.Tensor: Tensor containing per-class weights.
        """
        # Count class occurrences
        class_counts = {}

        # Iterate over the dataset and count classes
        for idx in range(len(self)):
            labels_str = self.data_frame.iloc[idx, 1]
            if type(labels_str) == str:
                labels = self.parse_labels(labels_str)
            elif type(labels_str) == np.int64:
                labels = torch.tensor(labels_str, dtype=torch.long)
            
                if labels.item() in class_counts:
                    class_counts[labels.item()] += 1
                else:
                    class_counts[labels.item()] = 1

        # Inverse-frequency weights
        total_samples = len(self)
        class_weights = [total_samples / (class_counts[label] * len(class_counts)) for label in range(len(class_counts))]

        # Convert weights to a PyTorch tensor
        class_weights_tensor = torch.tensor(class_weights)

        return class_weights_tensor

    def get_all_labels(self):
        """
        Returns an array with all labels from the `DataFrame`.

        Returns:
            torch.Tensor: Tensor with the labels.
        """
        labels = []
        for idx in range(len(self)):
            labels_str = self.data_frame.iloc[idx, 1]
            if type(labels_str) == str:
                labels.append(self.parse_labels(labels_str))
            elif type(labels_str) == np.int64:
                labels.append(labels_str)
        labels = torch.stack(labels, dim=0).numpy()
        return torch.tensor(labels)

    def get_pattern_labels(self, pattern):
        """
        Returns an array with the labels associated with a given pattern (column).
        
        Args:
            pattern (int): Column index (pattern).
            
        Returns:
            torch.Tensor: Tensor with the pattern labels.
        """
        labels = []
        for idx in range(len(self)):
            labels_str = self.data_frame.iloc[idx, 1]
            if type(labels_str) == str:
                labels.append(self.parse_labels(labels_str))
            elif type(labels_str) == np.int64:
                labels.append(labels_str)
        
        labels = torch.tensor(np.array(labels)[:, pattern])
        
        if labels.dtype != torch.long:
            labels = labels.to(torch.long)
        
        if len(labels.shape) != 1:
            raise ValueError('Labels is not in the correct shape')
        
        return labels
    
    def get_image_names(self):
        # Return all image names in the dataset
        return self.data_frame['Image'].tolist()
    
    def get_image_by_name(self, image_name):
        # Find the image index in the DataFrame
        idx = self.data_frame.index[self.data_frame['Image'] == image_name].tolist()
        if not idx:
            return None, None  # Not found

        # Use __getitem__ to retrieve and return the image and labels
        return self.__getitem__(idx[0], flag=True)

    def __getitem__(self, idx, flag=False):
        """
        Retrieves the image and labels at the given index.

        Args:
            idx (int): The index of the image and labels to retrieve.

        Returns:
            tuple: A tuple containing the preprocessed image and labels.

        Raises:
            FileNotFoundError: If the image file cannot be found.
        """
        img_name = self.data_frame['Image'][idx]
        try:
            image = Image.open(self.image_path + '/' + img_name)
        except:
            error = f'Error loading image {img_name}'
            print(error)
            return error, error
        labels_str = self.data_frame.iloc[idx, 1]

        flag = self.data_frame['Flag'][idx]
        
        device = self.config.get('Device', 'cpu')
        mode = self.config.get('Mode', '')

        if type(labels_str) == np.int64:
            labels = torch.tensor(labels_str, device=device, dtype=torch.long)
        elif type(labels_str) == str:
            labels = self.parse_labels(labels_str)  # Parse label string

        basic_transforms = transforms.Compose([
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
        ])

        image = basic_transforms(image).to(device)

        if self.transform and (flag == 0 or flag == False):
            image = self.transform(image)

        if 'Binary' in mode:
            if labels.dtype != torch.long:
                labels = labels.to(torch.long)  # Convert to long if not for the criterion
            if labels.shape != 1:
                labels = labels.squeeze()
        
        # For the Multilabel -- binary classification we need to take only the correct pattern-column 
        if self.column_index is not None:
            labels = labels[self.column_index]
            
        if 'KFold' in mode:
            return image.to(device), labels.to(device), img_name, flag
        else: 
            return image.to(device), labels.to(device)
        
#Class for implementing the Squeeze-and-Excitation (SE) block
class SEBlock(nn.Module):
    """
    Class for the Squeeze-and-Excitation (SE) block.
    """
    def __init__(self, in_channels, reduction_ratio=16):
        """
        Initializes the SEBlock module.

        Args:
            in_channels (int): Number of input channels.
            reduction_ratio (int, optional): Reduction ratio for the fully connected layers. Defaults to 16.
        """
        super().__init__()

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, in_channels // reduction_ratio)
        self.fc2 = nn.Linear(in_channels // reduction_ratio, in_channels)
        self.relu = nn.ReLU()
        self.sig = nn.Sigmoid()

    def forward(self, x):
        """
        Forward pass of the SEBlock module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        x = self.gap(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sig(x)

        return x
    
#Class for implementing the spatial and channel-wise attention for CNN
class SCSEBlock(nn.Module):
    """
    Class for the Spatial and Channel-wise Squeeze-and-Excitation (SCSE) block.
    """
    def __init__(self, in_channels, reduction_ratio=16):
        """
        Initializes the SCSEBlock module.

        Args:
            in_channels (int): Number of input channels.
            reduction_ratio (int, optional): Reduction ratio for the fully connected layers. Defaults to 16.
        """
        super().__init__()

        self.spatial_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction_ratio, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

        self.channel_gate = nn.Sequential(
            nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Forward pass of the SCSEBlock module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor.
        """
        spatial_gate = self.spatial_gate(x)
        channel_gate = self.channel_gate(x)

        return x * spatial_gate * channel_gate

#Class for implementing the Spatial attention
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        
        return self.sigmoid(x)

# Channel attention block
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1   = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        
        # avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        # max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        
        attention = self.fc2(self.relu1(self.fc1(self.avg_pool(x)) + self.fc1(self.max_pool(x))))
        
        
        return self.sigmoid(attention)


from xai_utils import GradCAM, visualize_cam, Evaluate_GradCAM                


from focal import FocalLoss, FocalLossWithSmoothing
class LayerNorm2d(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        x = x.permute(0, 3, 1, 2)
        return x

class ApiTelegram:
    """
    Optional Telegram notifications client.

    To enable it, set the following environment variables:
      - TELEGRAM_ENABLED=1
      - TELEGRAM_BOT_TOKEN=...
      - TELEGRAM_CHAT_ID=...

    If not configured, methods are *no-op*.
    """

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        enabled: Optional[bool] = None,
    ):
        enabled_env = os.getenv("TELEGRAM_ENABLED", "0").strip().lower()
        self.enabled = enabled if enabled is not None else enabled_env in {"1", "true", "yes"}

        self.bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID")
        self.bot = None

        if not (self.enabled and self.bot_token and self.chat_id):
            self.enabled = False
            return

        try:
            from telegram import Bot
        except Exception:
            # Dependency not installed or import failed: disable silently.
            self.enabled = False
            return

        self.bot = Bot(token=self.bot_token)

    async def send_message(self, text):
        if not self.enabled or self.bot is None:
            return None
        now = datetime.now()
        timestamp = now.strftime("%d/%m/%Y %H:%M:%S")
        message = f"{timestamp}: \n \n {text} "
        await self.bot.send_message(chat_id=self.chat_id, text=message)

    async def send_image_telegram(self, photo_path, info=None, disable_notifi=False):
        if not self.enabled or self.bot is None:
            return None
        now = datetime.now()
        timestamp = now.strftime("%d/%m/%Y %H:%M:%S")
        caption = f"{timestamp}: {info}" if info else timestamp
        with open(photo_path, 'rb') as photo:
            await self.bot.send_photo(chat_id=self.chat_id, photo=photo, caption=caption, disable_notification=disable_notifi)

    def dict_to_message(self, data, title=None):
        """
        Converts a dictionary to a Telegram text message with an optional title.

        Args:
            data (dict): Data to render.
            title (str, optional): Message title.

        Returns:
            str: Formatted text message.
        """
        message_lines = []
        if title:
            message_lines.append(f"*{title}*")
        message_lines.extend([f"{key}: {value}" for key, value in data.items()])
        return "\n".join(message_lines)
    
    def send_message_sync(self, text):
        if not self.enabled or self.bot is None:
            return None
        loop = asyncio.get_event_loop()
        if loop.is_running():
            return loop.create_task(self.send_message(text))
        else:
            return loop.run_until_complete(self.send_message(text))

                               
"""
Project helper utilities.
"""

def read_json_to_dict(file_path):
    try:
        with open(file_path, 'r') as json_file:
            data = json.load(json_file)
        print(f"JSON file at {file_path} was read successfully.")
        return data
    except FileNotFoundError:
        print(f"JSON file at {file_path} was not found.")
        return None
    except json.JSONDecodeError:
        print(f"JSON file at {file_path} appears to be corrupted or empty.")
        return None
# Convert multi-label CSV to binary labels
def Multilabel2Binary(csv):
    """
    Loads a CSV and converts labels to a binary target.
    
    Args:
        csv (str): Path to the original CSV.
        
    Returns:
        str: Path to the generated CSV with binary labels.
    """
    
    # Load the original CSV
    df = pd.read_csv(csv)
    
    # Extract labels
    labels = df['Label']
    
    # Reformat labels into integer vectors
    labels = labels.apply(lambda x: np.array(x.replace('.', '').strip('[]').split(), dtype=int))
    # Convert multi-label to a single binary label:
    # if the first position is 1 or the sum is 0 -> label=0; otherwise -> label=1
    binary_labels = labels.apply(lambda x: np.array([0 if x[0] == 1 or np.sum(x) == 0 else 1]))
    # Create a new DataFrame with binary labels
    df2 = pd.DataFrame(columns=['Image', 'Label'])
    # Keep image names
    df2['Image'] = df['Image']
    # Create binary label column
    df2['Label'] = binary_labels
    # Save the new CSV
    df2.to_csv(csv.replace('.csv', '_Binary.csv'), index=False)
        
## Binary to categorical (one-hot)
def to_categorical(y, num_classes):
    """Encodes a tensor as one-hot.
    
    Args: 
        y (tensor): tensor to encode
        num_classes (int): number of classes
    
    Returns:
        tensor: one-hot encoded tensor:
            - 0 -> [0, 1]
            - 1 -> [1, 0]
    """
    # Convert y to an index tensor if needed
    if y.dtype != torch.int64:
        y = y.to(torch.int64)
        
    y_one_hot = F.one_hot(y, num_classes=num_classes)
    y_one_hot = y_one_hot.flip(2).squeeze() # Permutamos las col para obtener [1, 0] y [0, 1] en 1 y 0 respectivamente

    return y_one_hot.to(torch.float)

# Compute metrics (unused)
def calculate_metrics(model, data_loader, loss_criterion, device='cuda'):
    """
    Computes accuracy and loss for a `DataLoader` (train/val/test).

    Args:
        model: Neural network model.
        data_loader: `DataLoader` (training or validation).
        loss_criterion: Loss function.
        device (str): Device ('cuda' or 'cpu').

    Returns:
        Tuple (accuracy, loss) for the data.
    """
    model.eval()  # Set model to eval mode
    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():  # No gradients needed
        for data in data_loader:
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device) 

            outputs = model(inputs)  # Forward pass
            loss = loss_criterion(outputs, labels)  # Compute loss
            total_loss += loss.item()  # Accumulate batch loss

            _, predicted = torch.softmax(outputs, dim=0).max(0)
            # Select class with highest score
            total += labels.size(0)  # Accumulate number of samples
            correct += (predicted == labels).sum().item()

    accuracy = correct / total  # Accuracy
    average_loss = total_loss / len(data_loader)  # Average loss

    return accuracy, average_loss

# Display training progress (unused)
def display_training_progress(epoch, total_epochs, train_acc, train_loss, val_acc, val_loss):
    """
    Displays training progress in the terminal for the current epoch.

    Args:
        epoch (int): Current epoch.
        total_epochs (int): Total number of epochs.
        train_acc (list): Training accuracy per epoch.
        train_loss (list): Training loss per epoch.
        val_acc (list): Validation accuracy per epoch.
        val_loss (list): Validation loss per epoch.
    """
    # Initialize progress bar on the first epoch
    if epoch == 1:
        global pbar
        pbar = tqdm(total=total_epochs, desc='Training progress', position=0)

    # Update progress bar
    pbar.update(1)
    pbar.set_postfix_str(f"Epoch: {epoch}/{total_epochs}, "
                         f"Acc. train: {train_acc[-1]:.4f}, "
                         f"Loss train: {train_loss[-1]:.4f}, "
                         f"Acc. val: {val_acc[-1]:.4f}, "
                         f"Loss val: {val_loss[-1]:.4f}")

    # Close progress bar at the end
    if epoch == total_epochs:
        pbar.close()

# Plot training curves
def plot_loss_curves(results, path = None, results_fino = None):
    """Plots training curves from a results dictionary.

    Args:
        results (dict): diccionario con listas de valores, por ejemplo:
            {"train_loss": [...],
             "train_acc": [...],
             "val_loss": [...],
             "val_acc": [...]}
    """
    if results_fino == None:
        loss = results["train_loss"]
        val_loss = results["val_loss"]

        accuracy = results["train_acc"]
        val_accuracy = results["val_acc"]

        epochs = range(len(results["train_loss"]))

        plt.figure(figsize=(15, 7))

        # Plot loss
        plt.subplot(1, 2, 1)
        plt.plot(epochs, loss, label="train_loss")
        plt.plot(epochs, val_loss, label="val_loss")
        plt.title("Loss")
        plt.xlabel("Epochs")
        plt.legend()

        # Plot accuracy
        plt.subplot(1, 2, 2)
        plt.plot(epochs, accuracy, label="train_accuracy")
        plt.plot(epochs, val_accuracy, label="val_accuracy")
        plt.title("Accuracy")
        plt.xlabel("Epochs")
        plt.legend()
        plt.savefig(path+'/Training_Curves.png')
        plt.close()
    else:
        loss = results["train_loss"]
        val_loss = results["val_loss"]

        accuracy = results["train_acc"]
        val_accuracy = results["val_acc"]

        loss_fino = results_fino["train_loss"]
        val_loss_fino = results_fino["val_loss"]

        accuracy_fino = results_fino["train_acc"]
        val_accuracy_fino = results_fino["val_acc"]

        epochs = range(len(results["train_loss"])+len(results_fino["train_loss"]))

        loss_total = loss + loss_fino
        val_loss_total = val_loss + val_loss_fino
        
        acc_total = accuracy + accuracy_fino
        val_acc_total = val_accuracy + val_accuracy_fino
        
        plt.figure(figsize=(15, 7))

        # Plot loss
        plt.subplot(1, 2, 1)
        plt.axvline(x=len(results["train_loss"]), color='r', linestyle='--')
        plt.plot(epochs, loss_total, label="train_loss")
        plt.plot(epochs, val_loss_total, label="val_loss")
        plt.title("Loss")
        plt.xlabel("Epochs")
        plt.legend()

        # Plot accuracy
        plt.subplot(1, 2, 2)
        plt.axvline(x=len(results["train_loss"]), color='r', linestyle='--')
        plt.plot(epochs, acc_total, label="train_accuracy")
        plt.plot(epochs, val_acc_total, label="val_accuracy")
        plt.title("Accuracy")
        plt.xlabel("Epochs")
        plt.legend()
        plt.savefig(path+'/Training_Curves.png')
        plt.close()

# Plot confusion matrix
def plot_confusion_matrix(TP, TN, FN, FP, class_names, path_out, name=None):
    """
    Plots a confusion matrix from TP, TN, FN and FP.

    Args:
        TP (int): True positives.
        TN (int): True negatives.
        FN (int): False negatives.
        FP (int): False positives.
        class_names (list): Class names (2 elements for binary classification).
        path_out (str): Output directory.

    Returns:
        None
    """
    # Build confusion matrix
    cm = np.array([[TP, FN],
                   [FP, TN]])
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    # Compute per-row percentages and overlay them
    percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    percentage = np.round(percentage, 2)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j+0.5, i+0.6, str(percentage[i, j]*100) + '%', ha='center', va='center', color='red')

    
    plt.xlabel('Predicted labels')
    plt.ylabel('True labels')
    plt.title('Confusion matrix')
    if name == None:
        plt.savefig(path_out+'/Confusion_Matrix.png')
    elif name != None:
        plt.savefig(path_out+f'/Confusion_Matrix_{name}.png')
    # plt.show()
    plt.close()
 
# Compute metrics: Acc, Spec, Recall, PPV
def calculate_metrics(model, dataloader, device='cuda', test=False):
    """
    Computes several metrics for a model over a dataset.

    Args:
        model (torch.nn.Module): Model to evaluate.
        dataloader (torch.utils.data.DataLoader): Dataset dataloader.
        device (str, optional): Evaluation device. Defaults to `'cuda'`.

    Returns:
        tuple: Tuple with computed metrics:
            - accuracy (float): Accuracy.
            - specificity (float): Specificity.
            - recall (float): Sensitivity/recall.
            - precision (float): Precision.
    """
    # Set model to eval mode and move to the device
    model.eval()
    model.to(device)

    epsilon = 1e-10

    # Global metrics
    total_samples = 0
    correct_predictions = 0
    TP = FP = TN = FN = 0

    # Subset metrics (flag == 1), if available
    total_samples_sub = 0
    correct_predictions_sub = 0
    TP_sub = FP_sub = TN_sub = FN_sub = 0

    names = []
    incluye_flag = False

    all_outputs = None
    all_predicted = None
    all_labels = None

    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 2:
                images, labels = batch
                name = None
                flag = None
            elif len(batch) == 4:
                images, labels, name, flag = batch
                names.append(name)
                incluye_flag = True
            else:
                raise ValueError(
                    f"Expected a batch of length 2 or 4, but received {len(batch)}."
                )

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            if outputs.ndim == 2:
                predicted = outputs.argmax(dim=1)
            else:
                predicted = outputs.argmax().view(1)
                if outputs.ndim == 1:
                    outputs = outputs.view(1, -1)

            if labels.ndim == 0:
                labels = labels.view(1)
            elif labels.ndim > 1:
                labels = labels.view(-1)

            # Accumulate outputs/predictions/labels for the `Results` dict
            if all_outputs is None:
                all_outputs = outputs.detach()
                all_predicted = predicted.detach()
                all_labels = labels.detach()
            else:
                all_outputs = torch.cat((all_outputs, outputs.detach()), dim=0)
                all_predicted = torch.cat((all_predicted, predicted.detach()), dim=0)
                all_labels = torch.cat((all_labels, labels.detach()), dim=0)

            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
            TP += ((predicted == 1) & (labels == 1)).sum().item()
            FP += ((predicted == 1) & (labels == 0)).sum().item()
            TN += ((predicted == 0) & (labels == 0)).sum().item()
            FN += ((predicted == 0) & (labels == 1)).sum().item()

            if flag is not None:
                flag_tensor = flag if isinstance(flag, torch.Tensor) else torch.tensor(flag)
                flag_tensor = flag_tensor.to(device)
                mask = flag_tensor == 1
                if mask.any():
                    labels_sub = labels[mask]
                    predicted_sub = predicted[mask]
                    total_samples_sub += labels_sub.size(0)
                    correct_predictions_sub += (predicted_sub == labels_sub).sum().item()
                    TP_sub += ((predicted_sub == 1) & (labels_sub == 1)).sum().item()
                    FP_sub += ((predicted_sub == 1) & (labels_sub == 0)).sum().item()
                    TN_sub += ((predicted_sub == 0) & (labels_sub == 0)).sum().item()
                    FN_sub += ((predicted_sub == 0) & (labels_sub == 1)).sum().item()

    accuracy = correct_predictions / total_samples if total_samples else 0.0
    specificity = TN / (TN + FP + epsilon)
    recall = TP / (TP + FN + epsilon)
    precision = TP / (TP + FP + epsilon)

    Metric_Results = {
        "Recall": round(recall, 3),
        "Precision": round(precision, 3),
        "Specificity": round(specificity, 3),
        "Accuracy": round(accuracy, 3),
        "TP": TP,
        "FP": FP,
        "TN": TN,
        "FN": FN,
    }

    Results = {
        "Names": names if incluye_flag else None,
        "Logits": (all_outputs if all_outputs is not None else torch.tensor([])).cpu(),
        "Predicted": (all_predicted if all_predicted is not None else torch.tensor([])).cpu(),
        "Labels": (all_labels if all_labels is not None else torch.tensor([])).cpu(),
    }

    print('\nMetric results:')
    print('\nAccuracy: {:.3f}                   Specificity: {:.3f}\n'.format(accuracy, specificity))
    print('\nRecall: {:.3f}                     Precision: {:.3f}\n'.format(recall, precision))

    if not incluye_flag:
        return Metric_Results, Results

    accuracy_sub = correct_predictions_sub / total_samples_sub if total_samples_sub else 0.0
    specificity_sub = TN_sub / (TN_sub + FP_sub + epsilon)
    recall_sub = TP_sub / (TP_sub + FN_sub + epsilon)
    precision_sub = TP_sub / (TP_sub + FP_sub + epsilon)

    Metric_Results_sub = {
        "Recall": round(recall_sub, 3),
        "Precision": round(precision_sub, 3),
        "Specificity": round(specificity_sub, 3),
        "Accuracy": round(accuracy_sub, 3),
        "TP": TP_sub,
        "FP": FP_sub,
        "TN": TN_sub,
        "FN": FN_sub,
    }

    return Metric_Results, Metric_Results_sub, Results

def calculate_metrics_KFold(model, dataloader, device='cuda', test=False):
    """
    Computes metrics for a model over a dataset in K-Fold mode.

    The `DataLoader` must return 4 items per batch: `(images, labels, name, flag)`,
    where `flag == 1` identifies the crop subset (if applicable).

    Args:
        model (torch.nn.Module): Model to evaluate.
        dataloader (torch.utils.data.DataLoader): Dataloader (with 4 outputs in this case).
        device (str, optional): Evaluation device. Defaults to `'cuda'`.
        test (bool, optional): If `True`, also returns `Results` with logits/pred/labels.

    Returns:
        tuple:
            - If `test=False`: `(Metric_Results, Metric_Results_Subset)`
            - If `test=True`: `(Metric_Results, Metric_Results_Subset, Results)`
    """
    model.eval()
    model.to(device)

    epsilon = 1e-10

    total_samples = 0
    correct_predictions = 0
    TP = FP = TN = FN = 0

    total_samples_sub = 0
    correct_predictions_sub = 0
    TP_sub = FP_sub = TN_sub = FN_sub = 0

    names = []

    all_outputs = torch.tensor([], dtype=torch.float32, device=device) if test else None
    all_predicted = torch.tensor([], dtype=torch.long, device=device) if test else None
    all_labels = torch.tensor([], dtype=torch.long, device=device) if test else None

    with torch.no_grad():
        for images, labels, name, flag in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            names.append(name)

            outputs = model(images)
            if outputs.ndim == 2:
                predicted = torch.argmax(outputs, dim=1)
            else:
                predicted = torch.argmax(outputs).view(1)
                if outputs.ndim == 1:
                    outputs = outputs.view(1, -1)

            if labels.ndim == 0:
                labels = labels.view(1)
            elif labels.ndim > 1:
                labels = labels.view(-1)

            if test:
                all_outputs = torch.cat((all_outputs, outputs.detach()), dim=0)
                all_predicted = torch.cat((all_predicted, predicted.detach()), dim=0)
                all_labels = torch.cat((all_labels, labels.detach()), dim=0)

            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
            TP += ((predicted == 1) & (labels == 1)).sum().item()
            FP += ((predicted == 1) & (labels == 0)).sum().item()
            TN += ((predicted == 0) & (labels == 0)).sum().item()
            FN += ((predicted == 0) & (labels == 1)).sum().item()

            flag_tensor = flag if isinstance(flag, torch.Tensor) else torch.tensor(flag)
            flag_tensor = flag_tensor.to(device)
            mask = flag_tensor == 1
            if mask.any():
                labels_sub = labels[mask]
                predicted_sub = predicted[mask]
                total_samples_sub += labels_sub.size(0)
                correct_predictions_sub += (predicted_sub == labels_sub).sum().item()
                TP_sub += ((predicted_sub == 1) & (labels_sub == 1)).sum().item()
                FP_sub += ((predicted_sub == 1) & (labels_sub == 0)).sum().item()
                TN_sub += ((predicted_sub == 0) & (labels_sub == 0)).sum().item()
                FN_sub += ((predicted_sub == 0) & (labels_sub == 1)).sum().item()

    accuracy = correct_predictions / total_samples if total_samples else 0.0
    specificity = TN / (TN + FP + epsilon)
    recall = TP / (TP + FN + epsilon)
    precision = TP / (TP + FP + epsilon)

    Metric_Results = {
        "Recall": round(recall, 3),
        "Precision": round(precision, 3),
        "Specificity": round(specificity, 3),
        "Accuracy": round(accuracy, 3),
        "TP": TP,
        "FP": FP,
        "TN": TN,
        "FN": FN,
    }

    accuracy_sub = correct_predictions_sub / total_samples_sub if total_samples_sub else 0.0
    specificity_sub = TN_sub / (TN_sub + FP_sub + epsilon)
    recall_sub = TP_sub / (TP_sub + FN_sub + epsilon)
    precision_sub = TP_sub / (TP_sub + FP_sub + epsilon)

    Metric_Results_sub = {
        "Recall": round(recall_sub, 3),
        "Precision": round(precision_sub, 3),
        "Specificity": round(specificity_sub, 3),
        "Accuracy": round(accuracy_sub, 3),
        "TP": TP_sub,
        "FP": FP_sub,
        "TN": TN_sub,
        "FN": FN_sub,
    }

    if not test:
        return Metric_Results, Metric_Results_sub

    Results = {
        "Names": names,
        "Logits": all_outputs.cpu(),
        "Predicted": all_predicted.cpu(),
        "Labels": all_labels.cpu(),
    }

    return Metric_Results, Metric_Results_sub, Results

# Write a text summary file from a dictionary
def write_text_report(output_path: str, data: dict) -> None:
    """
    Creates a text file at the specified path and writes the dictionary contents.

    Args:
        output_path (str): Output file path.
        data (dict): Dictionary with values to write (e.g., training config/metrics).

    Returns:
        None
    """
    run_date = datetime.now().strftime("%Y-%m-%d")
    run_time = datetime.now().strftime("%H:%M")
    with open(output_path, "w") as f:
        f.write(f'Run date: {run_date} at {run_time}\n\n')
        for key, value in data.items():
            f.write(f"{key}: {value}\n")
                  
# Load data
def Load_data(
    path_images_train: str,
    path_csv_train: str,
    path_images_test: str,
    path_csv_test: str,
    config: dict,
):
    """
    Loads data and returns train/val/test dataloaders.

    Args:
        path_images_train (str): Path to training images.
        path_csv_train (str): Path to the training CSV.
        path_images_test (str): Path to test images.
        path_csv_test (str): Path to the test CSV.
        config (dict): Hyperparameters/config dictionary.

    Returns:
        tuple: (Loaders, Datasets, transforms_train) or (Loaders, Datasets, weights, transforms_train)
    """

    config = normalize_config(config)
    mode = config.get('Mode', '')

    # If binary/KFold mode and a binary CSV exists, use it; otherwise create it.
    if ('Binary' in mode or 'KFold' in mode):
        if os.path.exists(path_csv_train.replace('.csv', '_Binary.csv')):
            path_csv_train = path_csv_train.replace('.csv', '_Binary.csv')
        else:
            Multilabel2Binary(csv=path_csv_train)
            path_csv_train = path_csv_train.replace('.csv', '_Binary.csv')

        if os.path.exists(path_csv_test.replace('.csv', '_Binary.csv')):
            path_csv_test = path_csv_test.replace('.csv', '_Binary.csv')
        else:
            Multilabel2Binary(csv=path_csv_test)
            path_csv_test = path_csv_test.replace('.csv', '_Binary.csv')

    # Image transforms (base preprocessing and training augmentation)
    base_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize((0.0,), (1.0,)),  # Normalize to [0, 1]
    ])

    transforms_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),  # p=0.5
        transforms.RandomVerticalFlip(),  # p=0.5
        transforms.RandomAffine(degrees=0, translate=(0.25, 0.25), shear=15),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 5.0)),
    ])

    Full_dataset = MultiLabelDataset(
        path_csv_train,
        path_images_train,
        transform=base_transforms,
        config=config,
    )

    test_dataset = MultiLabelDataset(
        path_csv_test,
        path_images_test,
        transform=base_transforms,
        config=config,
    )

    from torch.utils.data import ConcatDataset, DataLoader

    combined_dataset = ConcatDataset([Full_dataset, test_dataset])
    total_size = len(combined_dataset)
    batch_size = int(config.get('Batch', 32))

    if 'KFold' in mode:
        train_size = int(total_size * 0.7)
        val_size = total_size - train_size

        # Use validation as test (temporary)
        train_dataset, val_dataset = random_split(combined_dataset, [train_size, val_size])
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)
    else:
        split = float(config['TrainVal_Split'])
        train_size = int(total_size * split)
        val_size = int(total_size * (1 - split))
        test_size = total_size - train_size - val_size

        if test_size == 0:
            train_dataset, val_dataset = random_split(combined_dataset, [train_size, val_size])
            test_dataset_split = val_dataset
        else:
            train_dataset, val_dataset, test_dataset_split = random_split(
                combined_dataset, [train_size, val_size, test_size]
            )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset_split, batch_size=batch_size, shuffle=True)

    Loaders = {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
    }

    Datasets = {
        "Full_dataset": Full_dataset,
        "test_dataset": test_dataset,
    }

    if config['weight_loss']:
        weights = Full_dataset.calculate_class_weights()
        return Loaders, Datasets, weights, transforms_train

    return Loaders, Datasets, transforms_train

def Load_Data_KFold(
    path_images_train: str,
    path_csv_train: str,
    config: dict,
    column_index: int = None,
):
    """
    Loads data and prepares the dataset for K-Fold training.

    Args:
        path_images_train (str): Path to training images.
        path_csv_train (str): Path to training CSV.
        config (dict): Hyperparameters/config dictionary.
        column_index (int, optional): Column index (multi-label case).

    Returns:
        tuple: `(dataset, labels, skf, transforms_train)`.
    """
    
    config = normalize_config(config)

    # Image transforms (base preprocessing and training augmentation)
    transforms_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),  # p=0.5
        transforms.RandomVerticalFlip(),  # p=0.5
        transforms.RandomAffine(degrees=0, translate=(0.25, 0.25), shear=15),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 5.0)),
    ])

    base_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize((0.0,), (1.0,)),  # Normalize to [0, 1]
    ])

    Full_dataset = MultiLabelDataset(
        path_csv_train,
        path_images_train,
        transform=base_transforms,
        config=config,
        column_index=column_index if column_index is not None else None,
    )
      
    labels = Full_dataset.get_all_labels()
    
    skf = StratifiedKFold(n_splits=config['KFold'], shuffle=True, random_state=42)
    
    return Full_dataset, labels, skf, transforms_train

# Save results to an Excel file
def to_excel(results, path):
    """
    Saves results to an Excel file and adjusts column widths.
    
    If the file exists, it appends a new row; otherwise it creates the file.
    
    Args:
        results (list | dict): Results to save (aligned with existing columns).
        path (str): Excel file path (created if missing).
    """
    # Try to read the Excel; if missing, create a new DataFrame
    try:
        df = pd.read_excel(path)
    except FileNotFoundError:
        columns = ['Directory','Recall_val', 'Precision_val', 'Specificity_val', 'Accuracy_val', 'TP_val', 'FP_val', 'TN_val', 'FN_val', 'Recall_test', 'Precision_test', 'Specificity_test', \
                   'Accuracy_test',	'TP_test', 'FP_test','TN_test',	'FN_test']
    
        df = pd.DataFrame(columns=columns)
        df.to_excel(path, index=False)
        
    # Convert results to a DataFrame and append to existing
    nuevos_datos_df = pd.DataFrame([results[:len(df.columns)]], columns=df.columns)
    if df.empty:
        df_out = nuevos_datos_df
    else:
        df_out = pd.concat([df, nuevos_datos_df], ignore_index=True)
    
    # Write the resulting DataFrame to the Excel file


    with pd.ExcelWriter(path, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
        df_out.to_excel(writer, index=False)


    # Adjust column widths in the Excel file
    libro = load_workbook(path)
    hoja = libro.active

    for columna in hoja.columns:
        max_length = 0
        
        columna_letra = get_column_letter(columna[0].column)
        if columna_letra in "BCDEJKLM":
            rule = ColorScaleRule(start_type='num', start_value=0.5, start_color='FF0000',
                                  mid_type='num', mid_value=0.75, mid_color='FFF700',
                                  end_type='num', end_value=1, end_color='00FF26')
 
            hoja.conditional_formatting.add(columna_letra + '2:' + columna_letra + str(len(hoja[columna_letra])+1), rule)
        for celda in columna:
            try:
                if len(str(celda.value)) > max_length:
                    max_length = len(str(celda.value))
            except:
                pass

        ajuste = 1.2  # Adjustment factor to avoid making the cells too tight
        hoja.column_dimensions[columna_letra].width = max_length * ajuste

    libro.save(path)

# Plot spatial attention
def plot_spatial_attention(model, original_image, path_out):
    """
    Plots the spatial attention map overlaid on the original image.

    Args:
        model (torch.nn.Module): Model used to generate the attention map.
        original_image (torch.Tensor): Original image.
        path_out (dict): Output dict with path/name.

    Returns:
        None
    """
    
    path_out_aux = path_out['Path'] + '/XAI/Spatial_Attention'
    if not os.path.exists(path_out_aux):
        os.makedirs(path_out_aux)
    name_image = path_out['Name']
    
    # Forward pass
    input_tensor = original_image
    input_tensor = input_tensor.to('cuda')
    model.to('cuda')
    model.eval()
    output = model(input_tensor)
    
    attention_map = model.spatial_attention.conv1.weight.data  # Example: use weights as an attention map
    attention_map = attention_map.squeeze(0)  # Remove batch dimension if needed

    # Average over channels if needed to obtain a single attention map
    if attention_map.size(0) > 1:
        attention_map = torch.mean(attention_map, dim=0, keepdim=True)

    # Resize attention map to the original image size
    scaled_attention_map = F.interpolate(attention_map.unsqueeze(0), size=(224,224), mode='bilinear', align_corners=False)
    scaled_attention_map = scaled_attention_map.squeeze().cpu().detach().numpy()

    # Normalize attention map for visualization
    scaled_attention_map = (scaled_attention_map - np.min(scaled_attention_map)) / (np.max(scaled_attention_map) - np.min(scaled_attention_map))
    original_image = original_image.squeeze()
    # Convert original image for visualization (assuming a PyTorch tensor)
    original_image_vis = original_image.permute(1, 2, 0).cpu().detach().numpy()

    # Overlay attention map on top of the original image
    matplotlib.use('AGG')
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(original_image_vis)
    plt.title("Original image")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(original_image_vis)
    plt.imshow(scaled_attention_map, cmap='jet', alpha=0.5)  # `alpha` controls opacity
    plt.title("Attention overlay")
    plt.axis('off')
    # plt.show() 
    plt.savefig(os.path.join(path_out_aux, f"{name_image}_spatial_attention.png"))
    plt.close()
    


def Json2Dict(file_path):
    try:
        with open(file_path, 'r') as json_file:
            data = json.load(json_file)
        print(f"JSON file at {file_path} was read successfully.")
        return data
    except FileNotFoundError:
        print(f"JSON file at {file_path} was not found.")
        return None
    except json.JSONDecodeError:
        print(f"JSON file at {file_path} appears to be corrupted or empty.")
        return None

def Dict2Json(file_path, dictionary):
    try:
        with open(file_path, 'w') as json_file:
            json.dump(dictionary, json_file, indent=4)
        print(f"Dictionary saved as JSON to: {file_path}")
    except Exception as e:
        print(f"Error saving dictionary as JSON: {e}")

# Save dataloader images to a folder
def save_dataloader_images(dataloader, destination_folder):
    """
    Saves the original images from a dataloader into a folder.

    Args:
        dataloader (DataLoader): Dataloader containing the images.
        destination_folder (str): Destination folder.
    """
    # Create destination folder if needed
    if not os.path.exists(destination_folder):
        os.makedirs(destination_folder)
    
    # Iterate over dataloader batches
    for i, (images, _) in enumerate(dataloader):
        # Iterate over images in the batch
        for j, image in enumerate(images):
            # Save image to destination folder
            filename = f"image_{i * dataloader.batch_size + j}.jpg"
            filepath = os.path.join(destination_folder, filename)
            # Convert tensor to PIL image
            image_pil = transforms.ToPILImage()(image)
            # Save PIL image
            image_pil.save(filepath)

# Compare images across two directories and copy duplicates to a third directory
def find_duplicate_images(path1, path2, path_repetidas):
    """
    Compares images in two directories and copies duplicates into a third directory.

    Args:
        path1 (str): Path to the first directory.
        path2 (str): Path to the second directory.
        path_repetidas (str): Path where duplicated images will be copied.
    """
    # Create duplicates directory if needed
    if not os.path.exists(path_repetidas):
        os.makedirs(path_repetidas)
    
    # Iterate over files in the first directory
    for file1 in os.listdir(path1):
        file1_path = os.path.join(path1, file1)
        # Check if the file is an image
        if os.path.isfile(file1_path) and file1.lower().endswith(('.png', '.jpg', '.jpeg')):
            # Iterate over files in the second directory
            for file2 in os.listdir(path2):
                file2_path = os.path.join(path2, file2)
                # Check if it's a duplicate image
                if os.path.isfile(file2_path) and filecmp.cmp(file1_path, file2_path):
                    # Copy duplicate image to the duplicates directory
                    shutil.copy2(file1_path, path_repetidas)
                    
# Compute Dice and Jaccard similarity coefficients
def similarity_coefficients(A, B):
    """
    Computes Dice and Jaccard similarity coefficients between two arrays.

    Args:
        A (ndarray): First array.
        B (ndarray): Second array.

    Returns:
        tuple: (dice, jaccard)
    """
    intersection = np.sum(A * B)
    union = np.sum(A) + np.sum(B) - intersection  # Union = |A| + |B| - Intersection
    dice = (2.0 * intersection) / (np.sum(A) + np.sum(B))
    jaccard = intersection / union
    return dice, jaccard

def Segmentation_GradCAM(paths: dict) -> None:
    path_aux = paths['path_aux']
    path_GRADCAM = paths['path_GRADCAM']
    path_segmentacion = paths['path_segmentacion']
    path_out = paths['path_out']
    
    # Load cases
    case_names = os.listdir(path_segmentacion)
    names, dices, jaccards = [], [], []
    threshold = 0.5

    for i, case_name in enumerate(case_names):
        print(f'Processing {i+1}/{len(case_names)}')

        mask_path = os.path.join(path_segmentacion, case_name, 'Full_Segmentation.npy')
        if not os.path.isfile(mask_path):
            continue

        mask = np.load(mask_path)[:, :, 0]
        if np.max(mask) != 0:
            mask = mask / np.max(mask)
        mask[mask > 0] = 1
        mask_rgb = np.repeat(mask[:, :, np.newaxis], 3, axis=2)

        heatmap_path = os.path.join(path_GRADCAM, case_name + '_heatmap.png')
        if not os.path.exists(heatmap_path):
            continue

        gradcam_heatmap = Image.open(heatmap_path)
        gradcam_array = np.array(gradcam_heatmap).astype(np.float32)

        segmentation_gradcam = (mask_rgb * gradcam_array).astype(np.uint8)
        os.makedirs(path_out, exist_ok=True)

        Image.fromarray(segmentation_gradcam).save(os.path.join(path_out, case_name + '.png'))

        gradcam_image = np.load(os.path.join(path_aux, 'GradCAM_Arrays', case_name + '.npy'))

        # Plot the mask, GradCAM and the combination
        import matplotlib
        matplotlib.use('Agg')
        fig, ax = plt.subplots(1, 4, figsize=(20, 10))
        ax[0].imshow(mask_rgb)
        ax[0].set_title('Mask')
        ax[1].imshow(gradcam_heatmap)
        ax[1].set_title('GradCAM')
        ax[2].imshow(segmentation_gradcam)
        ax[2].set_title('Segmentation + GradCAM')
        ax[3].imshow(gradcam_image)
        ax[3].set_title('Image + GradCAM')
        subplots_dir = os.path.join(path_aux, 'FullSubplots')
        os.makedirs(subplots_dir, exist_ok=True)
        plt.savefig(os.path.join(subplots_dir, case_name + '.png'))
        plt.close()

        # Dice and Jaccard coefficients
        gradcam_gray = np.asarray(gradcam_heatmap.convert('L'))
        gradcam_gray = gradcam_gray / np.max(gradcam_gray)

        gradcam_threshold = np.copy(gradcam_gray)
        gradcam_threshold[gradcam_threshold < threshold] = 0
        gradcam_threshold[gradcam_threshold >= threshold] = 1

        dice, jaccard = similarity_coefficients(mask, gradcam_threshold)
        names.append(case_name)
        dices.append(dice)
        jaccards.append(jaccard)

    df = pd.DataFrame({'Name': names, 'Dice': dices, 'Jaccard': jaccards})
    dice_mean, jaccard_mean = np.mean(dices), np.mean(jaccards)
    dice_std, jaccard_std = np.std(dices), np.std(jaccards)
    print(
        f'Dice mean: {dice_mean} +/- {dice_std}\n'
        f'Jaccard mean: {jaccard_mean} +/- {jaccard_std}'
    )
    df.to_excel(os.path.join(path_aux, 'Dice_Jaccard.xlsx'), index=False)
    
# Class weights for focal loss
def calculate_class_weights(labels):
    """
    Computes per-class weights as the inverse class frequency.

    Args:
        labels (array-like): Class labels structure.

    Returns:
        dict: Mapping class -> weight.
    """

    # Convert to numpy if needed
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    else:
        labels = np.asarray(labels)
    
    # Count class frequencies
    classes, frequencies = np.unique(labels, return_counts=True)
    
    # Compute weights as inverse frequency
    weights = 1 / frequencies
    
    # Normalize weights
    weights = weights / np.sum(weights) * len(classes)
    
    # Build class -> weight dictionary
    class_weights = dict(zip(classes, weights))
    
    return class_weights


def ResultsToCsv(data:dict, 
              path_out:str):
    """
    Saves a dictionary to a CSV file.
    Dictionary keys are used as columns.
    
    Args:
        data (dict): Data to save.
        path_out (str): Output CSV path.
    """
    if not os.path.exists(os.path.dirname(path_out)):
        os.makedirs(os.path.dirname(path_out))
        
    # Convert tensors to NumPy (if needed) before creating the DataFrame
    for key in data:
        # Convert tensors to NumPy; if 2D, preserve structure as nested lists.
        if isinstance(data[key], torch.Tensor):
            if data[key].ndim > 1:
                data[key] = [list(item) for item in data[key].numpy()]
            else:
                data[key] = data[key].numpy().tolist()
        # If it is a list of simple values, convert items to strings.
        if isinstance(data[key], list) and all(isinstance(item, (str, int, float)) for item in data[key]):
            data[key] = [str(item) for item in data[key]]
    if 'Names' in data.keys():
        Names = list(chain.from_iterable(data['Names']))

    # Create DataFrame
    df = pd.DataFrame({
        'Names': Names,
        'Logit_1': [logit[0] for logit in data['Logits']],
        'Logit_2': [logit[1] for logit in data['Logits']],
        'Predicted': data['Predicted'],
        'Labels': data['Labels']
        })

    df.to_csv(path_out, index=False)
    
    
def get_next_run_dir(base_path: str):
    """
    Generates the next sequential directory inside `base_path`.

    Directories follow the `RunX` format, where `X` is a number.

    Args:
        base_path (str): Base path where the directories live.

    Returns:
        tuple: `(directory_name, directory_path)`.
    """
    # List directories in the base path
    directories = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
    
    # Filter directories that follow the 'RunX_...' format
    run_directories = []
    for d in directories:
        prefix = d.split('_')[0]
        if prefix.startswith('Run') and prefix[3:].isdigit():
            run_directories.append(d)
    
    if not run_directories:
        next_number = 1
    else:
        # Extract numbers from directory names
        numbers = []
        for d in run_directories:
            prefix = d.split('_')[0]
            numbers.append(int(prefix[3:]))
        
        # Compute next number
        next_number = max(numbers) + 1
    
    # Create new directory name
    new_directory = f'Run{next_number:03d}'
    new_path = os.path.join(base_path, new_directory)
    
    return new_directory, new_path



def has_duplicate_config(directory: str, config_id: str) -> bool:
    """
    Checks whether a configuration already exists in the given directory.

    Args:
        directory (str): Directory path to check.
        config_id (str): Configuration identifier to check.

    Returns:
        bool: `True` if a duplicate is found, otherwise `False`.
    """
    # Iterate over directory names
    for name in os.listdir(directory):
        # Check if it's a directory
        if os.path.isdir(os.path.join(directory, name)):
            if not name.startswith('Run'):
                continue
            # Split name from the first underscore
            parts = name.split('_', 1)
            # If there is a suffix after the underscore, compare config
            if len(parts) > 1 and len(parts) > 4:
                existing_config = parts[1]
                if existing_config.split('_')[-4] == 'False':
                    existing_config = '_'.join(existing_config.split('_')[:-3])
                # Compare existing config with current config
                if config_id.lstrip('_') in existing_config:
                    return True

    return False


def calculate_means_from_csv(file_path, test_index):
    """
    Computes the mean of selected columns from an Excel file.

    Args:
        file_path (str): Path to the Excel file.
        test_index (int): Substring used to filter rows based on the first column.

    Returns:
        dict: Dictionary with means for the selected columns.
    """
    # Read Excel into a DataFrame
    df = pd.read_excel(file_path)
    
    # Filter rows whose first column contains `test_index`
    filtered_df = df[df.iloc[:, 0].astype(str).str.contains(test_index)]

    
    # Columns of interest
    columns_of_interest = [
        'Recall_val', 'Precision_val', 'Specificity_val', 'Accuracy_val', 
        'TP_val', 'FP_val', 'TN_val', 'FN_val', 'Recall_test', 
        'Precision_test', 'Specificity_test', 'Accuracy_test', 
        'TP_test', 'FP_test', 'TN_test', 'FN_test'
    ]
    
    # Compute means
    means = filtered_df[columns_of_interest].mean().round(3)
    
    return means.to_dict()
