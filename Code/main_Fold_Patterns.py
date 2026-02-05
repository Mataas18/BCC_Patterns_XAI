"""
Main script to run K-Fold for the BCC project (pattern-level evaluation).
"""
import os 
import time 
import torch
import engine 
import numpy as np
import schedulefree
import pandas as pd
import torch.optim as optim
from torch.utils.data import random_split, DataLoader, Subset
import matplotlib 
# matplotlib.use('Agg')
import matplotlib.pyplot as plt 
from get_models import SimpleBinaryModel, SimpleBinaryModel_Attention
from utils import (MultiLabelDataset, Multilabel2Binary, plot_loss_curves,
                   calculate_metrics, write_text_report, Load_data, to_excel,
                   Json2Dict, Dict2Json, plot_confusion_matrix,
                   save_dataloader_images, Load_Data_KFold, calculate_metrics_KFold, 
                   calculate_class_weights, get_next_run_dir, normalize_config)
from focal import FocalLoss
from xai_utils import Evaluate_GradCAM

if __name__ == '__main__':
    ## Dictionary with hyperparameters
    img_size=224
    input_shape=(img_size,img_size,3)
        
    config = {
        'input_shape': input_shape,
        'Mode': 'KFold Multilabel',
        'TrainVal_Split': 0.7,
        'KFold': 5, 
        'Drop_classes': None,
        'Model': 'ConvNext_Tiny', # MobileNetV2, MobileNetV3_Small, MobileNetV2_Attention, ConvNext_Tiny
        'label_smoothing': 0.4,
        'optimizer': 'AdamWScheduleFree', #Adam, AdamWScheduleFree
        'Loss': 'FocalLoss', # 'CrossEntropyLoss', 'FocalLoss
        'gamma': 10.0,
        'Trainable': False,
        'Trainable_blocks': 3,
        'Dense_units_1': 128,
        'Dense_units_2': 64,
        'Dropout': 0.3,
        'epoch': 100,
        'Batch': 32, 
        'lr': 1e-4,
        'weight_loss': True,
        'Fine_tuning': True,
        'Fine_tuning_epochs': 50,
        'Fine_tuning_lr': 1e-8,
        'Device': 'cuda:0',
        'Notes': 'No softmax'
    }
    config = normalize_config(config)
    
    GradCAM = True
    indices_totales_train = {}
    indices_totales_test = {}
    patterns = ['PigmentNetwork','Ulceration','Large_B_G_OvoidNests','Multi_B_G_Globules','MapleLeaflike','SpokeWheel','ArborizingTelangiectasia']
    
    # Data/output directories (not included in the repo)
    data_dir = os.getenv("DATA_DIR", "data").strip()
    experiments_dir = os.getenv("EXPERIMENTS_DIR", "experiments").strip()

    path_images = os.path.join(data_dir, 'DDBB_KFold')
    if not os.path.exists(path_images):
        raise Exception(f'Path {path_images} does not exist')
    path_csv = os.path.join(data_dir, 'CSVs', 'FullDDBB_KFold.csv')

    base_experiment_dir = os.path.join(experiments_dir, 'multilabel')
    os.makedirs(base_experiment_dir, exist_ok=True)
    run_dir_name, _ = get_next_run_dir(base_experiment_dir)
    path_in = os.path.join(base_experiment_dir, run_dir_name)
    os.makedirs(path_in, exist_ok=True)
    
    for p, pattern in enumerate(patterns):
        if pattern == 'PigmentNetwork' or pattern == 'ArborizingTelangiectasia' or pattern == 'Ulceration':
            print(f'Pattern: {pattern} skipped')
            continue
        
        path_out_pattern = f'{path_in}/{pattern}'
        if not os.path.exists(path_out_pattern): os.makedirs(path_out_pattern)

        if 'KFold' in config['Mode']:
            combined_dataset, all_labels, skf, transforms_train = Load_Data_KFold(
                path_images_train=path_images,
                path_csv_train=path_csv,
                config=config,
                column_index=p,
            )

        # For each pattern, use the corresponding column
        labels = all_labels[:, p]
        if config['weight_loss']:
            weights = calculate_class_weights(labels)
        # K-Fold iterator
        for fold, (train_index, test_index) in enumerate(skf.split(np.zeros(labels.shape), labels)):
            path_out_pattern_kfold = f'{path_out_pattern}/Fold_{fold+1}'
            if not os.path.exists(path_out_pattern_kfold): os.makedirs(path_out_pattern_kfold)
            
            print(f'{"-"*50} Pattern: {pattern} Fold {fold+1} {"-"*50}')
            # Save indices for each fold
            train_index_set = set(train_index)
            test_index_set = set(test_index)
            
            path_index = os.path.join(path_out_pattern_kfold, f'Index_Fold_{fold+1}.txt')
            
            indices_totales_train[fold+1] = train_index
            indices_totales_test[fold+1] = test_index
            
            train_subset = Subset(combined_dataset, train_index)
            test_subset = Subset(combined_dataset, test_index)
            
            # Count ones and zeros in train/test
            ones_train = sum([1 for i in train_subset.indices if combined_dataset[i][1] == 1])
            zeros_train = sum([1 for i in train_subset.indices if combined_dataset[i][1] == 0])
            ones_test = sum([1 for i in test_subset.indices if combined_dataset[i][1] == 1])
            zeros_test = sum([1 for i in test_subset.indices if combined_dataset[i][1] == 0])
            if len(train_subset) != ones_train + zeros_train:
                raise Exception('Error in the training subset')
            if len(test_subset) != ones_test + zeros_test:
                raise Exception('Error in the test subset')
            
            with open(path_index, 'a') as f:
                f.write(f'Training samples: {len(train_subset)}\n')
                f.write(f'Training ones: {ones_train}\n')
                f.write(f'Training zeros: {zeros_train}\n')
                f.write(f'Test samples: {len(test_index)}\n')
                f.write(f'Test ones: {ones_test}\n')
                f.write(f'Test zeros: {zeros_test}\n')
                if config['weight_loss']: f.write(f'Weights: {weights}\n')
                
            train_loader = DataLoader(train_subset, batch_size=config['Batch'], shuffle=True)
            test_loader = DataLoader(test_subset, config['Batch'], shuffle=False)
            val_loader = test_loader  # Validation uses the test set (temporary)
            
            # Load the pretrained weights (set MODEL_PATH to a .pth file).
            model_path = os.getenv("MODEL_PATH")
            if not model_path:
                raise Exception('Set MODEL_PATH to the pretrained weights file (e.g., a .pth checkpoint).')

            if 'Attention' in config['Model']: model = SimpleBinaryModel_Attention(config=config).to(config['Device'])
            elif 'Attention' not in config['Model']: model = SimpleBinaryModel(config=config).to(config['Device'])

            model.load_state_dict(torch.load(model_path, map_location=config['Device']))
            
            if config['Loss'] == 'CrossEntropyLoss':
                criterion = torch.nn.CrossEntropyLoss(
                    label_smoothing=config['label_smoothing'],
                    weight=weights.to(config['Device']) if config['weight_loss'] else None,
                )
            elif config['Loss'] == 'FocalLoss':
                alpha = torch.tensor(
                    list(weights.values()) if config['weight_loss'] else [1, 1],
                    device=config['Device'],
                ).to(torch.float32)
                criterion = FocalLoss(alpha=alpha, gamma=config['gamma'])
            
            if config['optimizer'] == 'Adam': optimizer = optim.Adam(model.parameters(), lr=config['lr'])
            elif config['optimizer'] == 'AdamWScheduleFree': optimizer = schedulefree.AdamWScheduleFree(model.parameters(), lr=config['lr'])

            torch.manual_seed(0)
            torch.cuda.manual_seed(0)

            results = engine.train(model=model, 
                                   train_dataloader=train_loader,
                                   val_dataloader=val_loader,
                                   optimizer=optimizer,
                                   loss_fn=criterion,
                                   fine_tuning=False,
                                   transforms_train = transforms_train,
                                   config=config,
                                   )

            # Plot the training curves
            plot_loss_curves(results, path_out_pattern_kfold)

            if config['Fine_tuning']:
                config['Trainable'] = True
                
                # Copy the weights into model_fino
                if 'Attention' in config['Model']: model_fino = SimpleBinaryModel_Attention(config=config, fine_tuning=True).to(config['Device'])
                elif 'Attention' not in config['Model']: model_fino = SimpleBinaryModel(config=config, fine_tuning=True).to(config['Device'])
            
                model_fino.load_state_dict(model.state_dict())
                del model
                # AdamWScheduleFree is not used for fine-tuning here.
                optimizer_fino = optim.Adam(model_fino.parameters(), lr=config['Fine_tuning_lr'])
                
                results_fino = engine.train(model=model_fino, 
                                            train_dataloader=train_loader,
                                            val_dataloader=val_loader,
                                            optimizer=optimizer_fino,
                                            loss_fn=criterion,
                                            fine_tuning=config['Fine_tuning'],
                                            transforms_train = transforms_train,
                                            config=config,
                                            )
                # Plot the training curves
                plot_loss_curves(results=results, path=path_out_pattern_kfold, results_fino=results_fino)
                
                # Recreate model instance
                if 'Attention' in config['Model']: model = SimpleBinaryModel_Attention(config=config).to(config['Device'])
                elif 'Attention' not in config['Model']: model = SimpleBinaryModel(config=config).to(config['Device'])
                model.load_state_dict(model_fino.state_dict())
            
            # Save model configuration only once.
            # Accumulate crop-subset metrics across folds.
            if fold == 0:
                # Accumulator for the crop-subset metrics
                metrics_crops_subset_accumulator = {
                                "Recall": 0,
                                "Precision": 0,
                                "Specificity": 0,
                                "Accuracy": 0,
                                "TP": 0,
                                "FP": 0,
                                "TN": 0,
                                "FN": 0
                                }
            
            path_config = os.path.join(path_in, 'Config.txt')
            if not os.path.exists(path_config):
                write_text_report(path_config, config)
                Dict2Json(os.path.join(path_in, 'Config.json'), config)
            
            ## Calculate metrics and save the results
            # Validation metrics
            Metrics, _ = calculate_metrics_KFold(model=model, dataloader=val_loader, device=config['Device'])
            path_metrics = os.path.join(path_out_pattern_kfold, 'Metrics_Val.txt') 
            write_text_report(path_metrics, Metrics)

            ## Test metrics
            # Compute the test data
            Metrics_Test, metrics_crops_subset_fold = calculate_metrics_KFold(model=model, dataloader=test_loader, device=config['Device'])
            path_metrics_Test = os.path.join(path_out_pattern_kfold, 'Metrics_Test.txt')
            write_text_report(output_path=path_metrics_Test, data=Metrics_Test)
            path_metrics_crops_subset = os.path.join(path_out_pattern_kfold, 'Metrics_CropsSubset.txt')
            write_text_report(output_path=path_metrics_crops_subset, data=metrics_crops_subset_fold)
            
            # Update the accumulator dictionary with crop-subset metrics
            for key, value in metrics_crops_subset_fold.items():
                metrics_crops_subset_accumulator[key] = metrics_crops_subset_accumulator.get(key, 0) + value
            
            class_names = ['BCC', 'No_BCC']
            plot_confusion_matrix(TP=Metrics_Test['TP'], TN=Metrics_Test['TN'],FP=Metrics_Test['FP'],FN=Metrics_Test['FN'], class_names=class_names, path_out=path_out_pattern_kfold)
            
            plot_confusion_matrix(TP=metrics_crops_subset_fold['TP'], TN=metrics_crops_subset_fold['TN'],FP=metrics_crops_subset_fold['FP'],FN=metrics_crops_subset_fold['FN'], class_names=class_names, path_out=path_out_pattern_kfold, name='CropsSubset')
                            
            # Update the DataFrame with the results
            if 'Attention' in config['Model']: path_excel = f'{path_out_pattern.split("/")[0]}/{path_out_pattern.split("/")[1]}/Results_KFold_Attention.xlsx'
            elif 'Attention' not in config['Model']: path_excel = f'{path_out_pattern.split("/")[0]}/{path_out_pattern.split("/")[1]}/Results_KFold.xlsx'
        
            results_row = [path_out_pattern.split('/')[-2] + ' ' + path_out_pattern.split('/')[-1]+f'_Fold{fold+1}']
            results_row = results_row + list(Metrics.values()) + list(Metrics_Test.values())
            to_excel(results_row, path_excel)
            
            # Save the trained model
            torch.save(model.state_dict(), os.path.join(path_out_pattern_kfold, 'Model.pth'))
            
            paths = {'path_out': path_out_pattern,
                    'path_csv_test': path_csv}
            
            if GradCAM: Evaluate_GradCAM(Test_loader=test_loader, model=model, paths=paths, config=config, Dataset=combined_dataset)

    print('End of program')