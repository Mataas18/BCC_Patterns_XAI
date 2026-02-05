import os
from train_Fold_Binary import train_fold_binary
from utils import *

if __name__ == '__main__':
    # Configurable via environment: 'local' or 'remote'
    run_env = os.getenv("RUN_ENV", "local").strip().lower()
    data_dir = os.getenv("DATA_DIR", "data").strip()
    experiments_dir = os.getenv("EXPERIMENTS_DIR", "experiments").strip()
    paths = {
        'path_images': os.path.join(data_dir, 'DDBB_KFold'),
        'path_csv': os.path.join(data_dir, 'CSVs', 'FullDDBB_KFold_Binary.csv'),
        'path_in': os.path.join(experiments_dir, 'binary') + os.sep,
    }    
    
    
    # Dictionary with hyperparameters
    img_size=224
    input_shape=(img_size,img_size,3)
    
    config = {
        'input_shape': input_shape, 
        'Mode': 'KFold Binary',
        'TrainVal_Split': 0.9,
        'KFold': 5, 
        'Drop_classes': None,
        'Model': 'ViT_B_16', # ConvNext_Tiny + channel attention, ViT_B_16, ConvNext_Tiny, MobileNetV2
        'label_smoothing': 0.4,
        'optimizer': 'AdamWScheduleFree',
        'Loss': 'FocalLoss',
        'gamma': 10.0,
        'Trainable': False,
        'Trainable_blocks': 3,
        'Dense_units_1': 128, # 256
        'Dense_units_2': 64, # 128
        'Dropout': 0.3, 
        'epoch': 100,
        'Batch': 32,
        'lr': 1e-4,
        'weight_loss': True,
        'Fine_tuning': True,
        'Fine_tuning_epochs': 50,
        'Fine_tuning_lr': 1e-4,
        'Device': 'cuda:0',
        'Notes': 'Binary training with K-Fold=5'
    }
    
    model_name = config['Model']
    optimizer = config['optimizer']
    label_smoothing = config['label_smoothing']
    batch = config['Batch']
    gamma = config['gamma']
    epoch = config['epoch']
    fine_tuning = config['Fine_tuning']
    fine_tuning_epochs = config['Fine_tuning_epochs']
    fine_tuning_lr = config['Fine_tuning_lr']
    trainable_blocks = config['Trainable_blocks']
    
    config_suffix = f"_{model_name}_{optimizer}_{label_smoothing}_{batch}_{gamma}_{epoch}_{fine_tuning}_{fine_tuning_epochs}_{fine_tuning_lr}_{trainable_blocks}"
    
    if run_env == 'local':
        run_dir_name, _ = get_next_run_dir(paths['path_in'])
        paths['path_out'] = paths['path_in'] + run_dir_name + config_suffix
        
    if has_duplicate_config(paths['path_in'], config_suffix):
        print('This experiment has already been run')
        apitelegram = ApiTelegram()
        apitelegram.send_message_sync('This experiment has already been run')

    train_fold_binary(config, paths)
