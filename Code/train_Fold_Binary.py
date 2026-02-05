"""
Main script to run K-Fold for the BCC project.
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
                   calculate_class_weights, ResultsToCsv,
                   calculate_means_from_csv, ApiTelegram, normalize_config)
from focal import FocalLoss, FocalLossWithSmoothing
from xai_utils import Evaluate_GradCAM

def train_fold_binary(config: dict, 
                      paths: dict):
    
    config = normalize_config(config)
    print(
        f"""
           Training summary:
           -----------------
           Input shape: {config['input_shape']}
           Mode: {config['Mode']}
           Train/val split: {config['TrainVal_Split']}
           K-Fold: {config['KFold']}
           Dropped classes: {config['Drop_classes']}
           Model: {config['Model']}
           Label smoothing: {config['label_smoothing']}
           Optimizer: {config['optimizer']}
           Loss function: {config['Loss']}
           Gamma: {config['gamma']}
           Trainable: {config['Trainable']}
           Trainable blocks: {config['Trainable_blocks']}
           Dense layer 1 units: {config['Dense_units_1']}
           Dense layer 2 units: {config['Dense_units_2']}
           Dropout: {config['Dropout']}
           Epochs: {config['epoch']}
           Batch size: {config['Batch']}
           Learning rate: {config['lr']}
           Weighted loss: {config['weight_loss']}
           Fine-tuning: {config['Fine_tuning']}
           Fine-tuning epochs: {config['Fine_tuning_epochs']}
           Fine-tuning LR: {config['Fine_tuning_lr']}
           Device: {config['Device']}
           Extra info: {config['Notes']}
           Output (path_out): {paths['path_out']}
        """)

    
    GradCAM = False
    indices_totales_train = {}
    indices_totales_test = {}
    
    # Data directories
    path_images = paths['path_images']
    if not os.path.exists(path_images):
        raise Exception(f'The path {path_images} does not exist')
    path_csv = paths['path_csv']
    path_out = paths['path_out']
    if not os.path.exists(path_out): os.makedirs(path_out) 
    
    if 'KFold' in config['Mode']:
        combined_dataset, labels, skf, transforms_train = Load_Data_KFold(
                                                                          path_images_train=path_images,
                                                                          path_csv_train=path_csv,
                                                                          config=config
                                                                         )
        
        if config['weight_loss']:
            weights = calculate_class_weights(labels)

        # K-Fold iterator
        for fold, (train_index, test_index) in enumerate(skf.split(np.zeros(labels.shape), labels)):
            print(f'{"-"*50} Fold {fold+1} {"-"*50}')
            # Save indices for each fold
            train_index_set = set(train_index)
            test_index_set = set(test_index)
            
            path_index = os.path.join(path_out, f'Index_Fold_{fold+1}.txt')
            
            indices_totales_train[fold+1] = train_index
            indices_totales_test[fold+1] = test_index
            
            train_subset = Subset(combined_dataset, train_index)
            test_subset = Subset(combined_dataset, test_index)
            
            # Count ones and zeros in train and test
            unos_entrenamiento = sum([1 for i in train_subset.indices if combined_dataset[i][1] == 1])
            ceros_entrenamiento = sum([1 for i in train_subset.indices if combined_dataset[i][1] == 0])
            unos_test = sum([1 for i in test_subset.indices if combined_dataset[i][1] == 1])
            ceros_test = sum([1 for i in test_subset.indices if combined_dataset[i][1] == 0])
            if len(train_subset) != unos_entrenamiento + ceros_entrenamiento: raise Exception('Error in the training subset')
            if len(test_subset) != unos_test + ceros_test: raise Exception('Error in the test subset')
            
            with open(path_index, 'a') as f:
                f.write(f'Training samples: {len(train_subset)}\n')
                f.write(f'Training ones: {unos_entrenamiento}\n')
                f.write(f'Training zeros: {ceros_entrenamiento}\n')
                f.write(f'Test samples: {len(test_index)}\n')
                f.write(f'Test ones: {unos_test}\n')
                f.write(f'Test zeros: {ceros_test}\n')
                
            train_loader = DataLoader(train_subset, batch_size=config['Batch'], shuffle=True)
            test_loader = DataLoader(test_subset, config['Batch'], shuffle=False)
            val_loader = test_loader  # Validation uses the test set (temporary)
            
            ## Load the model
            if 'Attention' in config['Model']: model = SimpleBinaryModel_Attention(config=config, 
                                                                                   fine_tuning=False).to(config['Device'])
            elif 'Attention' not in config['Model']: model = SimpleBinaryModel(config=config,
                                                                               fine_tuning=False).to(config['Device'])
            
            ## Define loss function and optimizer
            if config['Loss'] == 'CrossEntropyLoss':
                config['gamma'] = 0

            alpha = torch.tensor(list(weights.values()) if config['weight_loss'] else [1, 1], device=config['Device']).to(torch.float32)
            criterion = FocalLossWithSmoothing(alpha=alpha,
                                                gamma=config['gamma'],
                                                label_smoothing=config['label_smoothing']
                                                )
            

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
                                   config=config)
            
            path_out_kfold = f'{path_out}/Fold_{fold+1}'
            if not os.path.exists(path_out_kfold): os.makedirs(path_out_kfold)

            # Plot training curves
            plot_loss_curves(results, path_out_kfold)

            if config['Fine_tuning']:
                config['Trainable'] = True
                
                # Copy model weights into `model_fino`
                if 'Attention' in config['Model']: model_fino = SimpleBinaryModel_Attention(config=config, fine_tuning=True).to(config['Device'])
                elif 'Attention' not in config['Model']: model_fino = SimpleBinaryModel(config=config, fine_tuning=True).to(config['Device'])
            
                model_fino.load_state_dict(model.state_dict())
                del model
                
                if config['optimizer'] == 'Adam': 
                    optimizer_fino = optim.Adam(model_fino.parameters(), lr=config['lr'])
                elif config['optimizer'] == 'AdamWScheduleFree': 
                    optimizer_fino = schedulefree.AdamWScheduleFree(model_fino.parameters(), lr=config['lr'])
                
                results_fino = engine.train(model=model_fino, 
                                            train_dataloader=train_loader,
                                            val_dataloader=val_loader,
                                            optimizer=optimizer_fino,
                                            loss_fn=criterion,
                                            fine_tuning=config['Fine_tuning'],
                                            transforms_train = transforms_train,
                                            config=config
                                            )
                # Plot training curves
                plot_loss_curves(results=results, path=path_out_kfold, results_fino=results_fino)
                
                if 'Attention' in config['Model']: model = SimpleBinaryModel_Attention(config=config).to(config['Device'])
                elif 'Attention' not in config['Model']: model = SimpleBinaryModel(config=config).to(config['Device'])
                model.load_state_dict(model_fino.state_dict())
            
            # Save model configuration only once
            # Update the crop-subset metrics for each fold.
            if fold == 0:
                # This dictionary accumulates metrics for the crop subset
                metrics_crops_subset_accumulator = {
                                "Accuracy": 0,
                                "Specificity": 0,
                                "Recall": 0,
                                "Precision": 0,
                                "TP": 0,
                                "FP": 0,
                                "TN": 0,
                                "FN": 0
                                }
            
                path_config = os.path.join(path_out, 'Config.txt')
                write_text_report(path_config, config)
                Dict2Json(os.path.join(path_out,'Config.json'), config)
            
            ## Compute metrics and save results
            # Validation metrics
            Metrics, _ = calculate_metrics_KFold(model=model, dataloader=val_loader, device=config['Device'])
            path_metrics = os.path.join(path_out_kfold, 'Metrics_Val.txt') 
            write_text_report(path_metrics, Metrics)

            ## Test metrics
            # Compute test metrics (and results)
            Metrics_Test, metrics_crops_subset_fold, Results = calculate_metrics_KFold(
                model=model, dataloader=test_loader, device=config['Device'], test=True
            )
            path_metrics_Test = os.path.join(path_out_kfold, 'Metrics_Test.txt')
            write_text_report(output_path=path_metrics_Test, data=Metrics_Test)
            path_metrics_crops_subset = os.path.join(path_out_kfold, 'Metrics_CropsSubset.txt')
            write_text_report(output_path=path_metrics_crops_subset, data=metrics_crops_subset_fold)
            
            ## Save logits, predictions and labels
            path_out_results = os.path.join(path_out_kfold, 'Results.csv')
            
            data = {
                'Names': Results['Names'],
                'Logits': Results['Logits'],
                'Predicted': Results['Predicted'],
                'Labels': Results['Labels']
            }
            
            ResultsToCsv(data=data, path_out=path_out_results)
            
            # Update the accumulator dictionary with the crop-subset metrics
            for key, value in metrics_crops_subset_fold.items():
                metrics_crops_subset_accumulator[key] = metrics_crops_subset_accumulator.get(key, 0) + value
            
            class_names = ['BCC', 'No_BCC']
            plot_confusion_matrix(TP=Metrics_Test['TP'], TN=Metrics_Test['TN'],FP=Metrics_Test['FP'],FN=Metrics_Test['FN'], class_names=class_names, path_out=path_out_kfold)
            
            plot_confusion_matrix(TP=metrics_crops_subset_fold['TP'], TN=metrics_crops_subset_fold['TN'],FP=metrics_crops_subset_fold['FP'],FN=metrics_crops_subset_fold['FN'], class_names=class_names, path_out=path_out_kfold, name='CropsSubset')
            
            # Update the DataFrame with the results
            if 'Attention' in config['Model']: path_excel = f'{path_out.split("/")[0]}/{path_out.split("/")[1]}/Results_KFold_Attention.xlsx'
            elif 'Attention' not in config['Model']: path_excel = f'{path_out.split("/")[0]}/{path_out.split("/")[1]}/Results_KFold.xlsx'

            results_row = [path_out.split('/')[-1]+f'_Fold{fold+1}']
            results_row = results_row + list(Metrics.values()) + list(Metrics_Test.values())
            to_excel(results_row, path_excel)
            
            # Save the trained model
            torch.save(model.state_dict(), os.path.join(path_out_kfold, 'Model.pth'))

            if fold+1 == config['KFold']:
                means_dict = calculate_means_from_csv(path_excel, path_out.split('/')[-1])
                means_row = [path_out.split('/')[-1] + ' Mean'] + list(means_dict.values())
                to_excel(means_row, path_excel)
                
                api_telegram = ApiTelegram()
                message = api_telegram.dict_to_message(means_dict, title=path_out.split('/')[-1])
                api_telegram.send_message_sync(message)
                
            paths = {'path_out': path_out,
                     'path_csv_test': path_csv}
            
            if GradCAM: Evaluate_GradCAM(Test_loader=test_loader, model=model, paths=paths, config=config, Dataset=combined_dataset)
            
    print('End of program')