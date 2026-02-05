import os
import cv2
import torch
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2 as transforms
from get_models import SimpleBinaryModel, SimpleBinaryModel_Attention
from utils import MultiLabelDataset, plot_GradCAM, plot_spatial_attention, Multilabel2Binary, Json2Dict, Segmentation_GradCAM

data_dir = os.getenv("DATA_DIR", "data").strip()
experiment_dir = os.getenv("EXPERIMENT_DIR")
if not experiment_dir:
    raise Exception("Set EXPERIMENT_DIR to the experiment output directory (containing Config.json and model weights).")

path_out_aux = experiment_dir

path_images_test = os.getenv("TEST_IMAGES_DIR")
path_csv_test = os.getenv("TEST_CSV_PATH")
if not path_images_test or not path_csv_test:
    raise Exception("Set TEST_IMAGES_DIR and TEST_CSV_PATH to run this script.")

model_path = os.getenv("MODEL_PATH", os.path.join(experiment_dir, "Model.pth"))
config_path = os.getenv("CONFIG_PATH", os.path.join(experiment_dir, "Config.json"))
config = Json2Dict(config_path)

Seg_GradCAM = True
if Seg_GradCAM and not os.getenv("SEGMENTATION_MASKS_DIR"):
    raise Exception("Set SEGMENTATION_MASKS_DIR to the directory containing segmentation masks.")

if 'Binary' in config['Mode'] and not os.path.exists(path_csv_test.replace('.csv', '_Binary.csv')): 
    Multilabel2Binary(csv=path_csv_test)
    path_csv_test = path_csv_test.replace('.csv', '_Binary.csv')
elif 'Binary' in config['Mode'] and os.path.exists(path_csv_test.replace('.csv', '_Binary.csv')):
    path_csv_test = path_csv_test.replace('.csv', '_Binary.csv')

df = pd.read_csv(path_csv_test)     

from xai_utils import GradCAM, visualize_cam
        
transforms_test = transforms.Compose([
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize((0.0,), (1.0,)), # Normalization to [0, 1]
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


Test_dataset = MultiLabelDataset(path_csv_test, path_images_test, transform=transforms_test, config=config)
Test_loader = DataLoader(Test_dataset, batch_size=1, shuffle=False)

for i, (image, label) in enumerate(Test_loader):
    
    image, label = image.to(config['Device']), label.to(config['Device'])
    if isinstance(image[0], str) or isinstance(label[0],str): continue
    
    print(f'Processing image {i+1}/{len(Test_loader)}')
    
    name_image = df['Image'][i].replace('.jpg', '')
    input_tensor = image.to(config['Device'])
    target_class = label.to(config['Device'])
    input = (input_tensor, target_class)
    path_out = {
        'Path' : path_out_aux,
        'Name' : name_image
    }
        
    if config['Model'] == 'MobileNetV2_Attention': model = SimpleBinaryModel_Attention(config=config).to(config['Device'])
    elif config['Model'] == 'MobileNetV2': model = SimpleBinaryModel(config=config).to(config['Device'])

    # Load saved weights into the model
    model.load_state_dict(torch.load(model_path))
    model.eval()
    last_layer = model.mobilenet.features[-1]
    model_dict = dict(model_type='mobilenet', arch=model, layer_name=last_layer, input_size=(224, 224))
    gradcam = GradCAM(model_dict)
    mask, logit = gradcam(image)
    heatmap, cam_result, img = visualize_cam(mask, image)
    # Min-max normalization of cam_result
    cam_result = (cam_result - cam_result.min()) / (cam_result.max() - cam_result.min())
    
    original_image = (image.cpu().squeeze().permute(1, 2, 0).numpy())
    original_image = (original_image*255).astype(np.uint8)
    _, label_pred = torch.softmax(logit, dim=0).max(0)

    # Save the Grad-CAM result
    if not os.path.exists(f'{path_out_aux}/XAI/GradCAM/GradCAM_Arrays'): os.makedirs(f'{path_out_aux}/XAI/GradCAM/GradCAM_Arrays/')
        
    np.save(f'{path_out_aux}/XAI/GradCAM/GradCAM_Arrays/{name_image}.npy', cam_result.permute(1,2,0).cpu().numpy())
    
    matplotlib.use('AGG')
    # Prepare visualization canvas
    fig, axs = plt.subplots(1, 2, figsize=(12, 12))  # 2 rows, 2 columns

    # Adjust spacing between images
    plt.subplots_adjust(hspace=0.1)

    # Show original image
    axs[0].imshow(img.permute(1, 2, 0))
    if label.device.type == 'cuda':
        label = label.cpu()
    axs[0].set_title('Original image' + '\n' + 'Label: ' + str(int(label.__array__())))
    axs[0].axis('off')  # Hide axes

    axs[1].imshow(cam_result.permute(1,2,0))  
    if label_pred.device.type == 'cuda':
        label_pred = label_pred.cpu().detach()
    axs[1].set_title('Grad-CAM image' + '\n' + 'Prediction: ' + str(int(label_pred.__array__())))
    axs[1].axis('off')  # Hide axes

    plt.tight_layout()
    
    if int(label.__array__()) == int(label_pred.cpu().__array__()):
        path_out = f'{path_out_aux}/XAI/GradCAM/Correct'
    else:
        path_out = f'{path_out_aux}/XAI/GradCAM/Incorrect'

    if not os.path.exists(path_out):
        os.makedirs(path_out)
    
    plt.savefig(f'{path_out}/{name_image}.png')
    plt.close()
    
    # Also save the heatmap with PIL
    heatmap = (heatmap.permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
    heatmap = Image.fromarray(heatmap)
    path_heatmaps = f'{path_out}/HeatMaps/'
    if not os.path.exists(path_heatmaps):
        os.makedirs(path_heatmaps)
    heatmap.save(f'{path_out}/HeatMaps/{name_image}_heatmap.png')
    
    if not os.path.exists(f'{path_out_aux}/XAI/GradCAM/Heatmaps'): os.makedirs(f'{path_out_aux}/XAI/GradCAM/Heatmaps')
    heatmap.save(f'{path_out_aux}/XAI/GradCAM/Heatmaps/{name_image}_heatmap.png')

    # Also save the mask with PIL
    mask = mask.squeeze().cpu().numpy()
    mask = (mask*255).astype(np.uint8)
    mask = Image.fromarray(mask)
    if not os.path.exists(f'{path_out_aux}/XAI/GradCAM/Masks'): os.makedirs(f'{path_out_aux}/XAI/GradCAM/Masks')
    mask.save(f'{path_out_aux}/XAI/GradCAM/Masks/{name_image}_mask.png')
    
# Create the dictionary for the Segmentation_GradCAM function
paths = {
    'path_aux' : f'{path_out_aux}/XAI/GradCAM',
    'path_GRADCAM' : f'{path_out_aux}/XAI/GradCAM/Heatmaps',
    'path_segmentacion' : os.getenv("SEGMENTATION_MASKS_DIR"),
    'path_out' : f'{path_out_aux}/XAI/GradCAM/Segmentation_GradCAM'
}

if Seg_GradCAM == True:
    # Run the function Segmentation_GradCAM
    Segmentation_GradCAM(paths)
    
