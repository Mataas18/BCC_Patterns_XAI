import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn.functional as F
from PIL import Image
import os
from torchvision import models

class GradCAM(object):
    """Computes a GradCAM saliency map."""
    def __init__(self, model_dict, verbose=False):
        model_type = model_dict['model_type']
        layer_name = model_dict['layer_name']
        self.model_arch = model_dict['arch']

        self.gradients = dict()
        self.activations = dict()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients['value'] = grad_output[0]
            return None
        def forward_hook(module, input, output):
            self.activations['value'] = output
            return None

        if 'mobilenet' in model_type.lower():
            target_layer = self.model_arch.mobilenet.features[-1]
        else:
             # Default fallback or logic for other models if needed
             pass
        
        if 'target_layer' in locals():
            target_layer.register_forward_hook(forward_hook)
            target_layer.register_backward_hook(backward_hook)

        if verbose:
            try:
                input_size = model_dict['input_size']
            except KeyError:
                print("Please specify input_size in model_dict, e.g. {'input_size': (224, 224)}")
                pass
            else:
                device = 'cuda' if next(self.model_arch.parameters()).is_cuda else 'cpu'
                self.model_arch(torch.zeros(1, 3, *(input_size), device=device))
                print('saliency map size:', self.activations['value'].shape[2:])


    def forward(self, input, class_idx=None, retain_graph=False):
        b, c, h, w = input.size()
        
        # input = input.requires_grad_() # Ensure gradients if needed
        logit = self.model_arch(input).squeeze()
        if class_idx is None:
            if len(logit.shape) > 0:
                 score = logit[logit.max(0)[-1]].squeeze()
            else:
                 score = logit
        else:
            score = logit[:, class_idx].squeeze()

        self.model_arch.zero_grad()
        score.backward(retain_graph=retain_graph)
        gradients = self.gradients['value']
        activations = self.activations['value']
        b, k, u, v = gradients.size()

        alpha = gradients.view(b, k, -1).mean(2)
        weights = alpha.view(b, k, 1, 1)

        saliency_map = (weights*activations).sum(1, keepdim=True)
        saliency_map = F.relu(saliency_map)
        saliency_map = F.upsample(saliency_map, size=(h, w), mode='bilinear', align_corners=False)
        saliency_map_min, saliency_map_max = saliency_map.min(), saliency_map.max()
        saliency_map = (saliency_map - saliency_map_min).div(saliency_map_max - saliency_map_min).data

        return saliency_map, logit

    def __call__(self, input, class_idx=None, retain_graph=False):
        return self.forward(input, class_idx, retain_graph)

def visualize_cam(mask, img):
    """Make heatmap from mask and synthesize GradCAM result image using heatmap and img."""
    heatmap = cv2.applyColorMap(np.uint8(255 * mask.cpu().squeeze()), cv2.COLORMAP_JET)
    heatmap = torch.from_numpy(heatmap).permute(2, 0, 1).float().div(255)
    b, g, r = heatmap.split(1)
    heatmap = torch.cat([r, g, b])
    
    result = heatmap+img.cpu()
    result = result.div(result.max()).squeeze()
    
    return heatmap, result, img.cpu().squeeze()

def plot_GradCAM(model, input, path_out):
    """Plots Grad-CAM for an input image and saves it to the output path."""
    input_tensor, label = input
    target_class = label
    path_out_aux = path_out['Path'] 
    name_image = path_out['Name']
    
    last_layer = model.mobilenet.features[-1]
    model_dict = dict(model_type='mobilenet', arch=model, layer_name=last_layer, input_size=(224, 224))
    
    gradcam = GradCAM(model_dict)
    
    mask, logit = gradcam(input_tensor)
    heatmap, cam_result, img = visualize_cam(mask, input_tensor)
    # Min-max normalization of cam_result
    cam_result = (cam_result - cam_result.min()) / (cam_result.max() - cam_result.min())
    
    original_image = (input_tensor.cpu().squeeze().permute(1, 2, 0).numpy())
    original_image = (original_image*255).astype(np.uint8)
    
    if len(logit.shape) > 1:
        _, label_pred = torch.max(logit, 1)
    elif len(logit.shape) == 1:
        # _, label_pred = torch.max(logit, 0)
        label_pred = torch.argmax(logit, dim=0)
        
    import matplotlib
    matplotlib.use('AGG')
    # Prepare visualization canvas
    fig, axs = plt.subplots(1, 2, figsize=(12, 12))  # 2 rows, 2 columns

    # Adjust spacing between images
    plt.subplots_adjust(hspace=0.1)

    # Show original image
    axs[0].imshow(img.permute(1, 2, 0))
    if label.device.type == 'cuda':
        label = label.cpu()
    axs[0].set_title('Original image' + '
' + 'Label: ' + str(int(label.__array__())))
    axs[0].axis('off')  # Hide axes

    axs[1].imshow(cam_result.permute(1,2,0))  
    if label_pred.device.type == 'cuda':
        label_pred = label_pred.cpu().detach()
    axs[1].set_title('Grad-CAM image' + '
' + 'Prediction: ' + str(int(label_pred.__array__())))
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

def Evaluate_GradCAM(Test_loader, model, paths, config, Dataset=None):
    from utils import normalize_config 
    
    def eval(model, image, label, path_save):
        
        path_out_aux = path_save['path_out_aux']
        name_image = path_save['name_image']
        
        # Run model in evaluation mode.
        model.eval()
        last_layer = model.mobilenet.features[-1]
        model_dict = dict(model_type='mobilenet', arch=model, layer_name=last_layer, input_size=(224, 224))
        gradcam = GradCAM(model_dict)
        mask, logit = gradcam(image)
        heatmap, cam_result, img = visualize_cam(mask, image)
        img = img.detach()
        cam_result = cam_result.detach()
        #Min max normalization of cam_result
        cam_result = (cam_result - cam_result.min()) / (cam_result.max() - cam_result.min())
        
        original_image = (image.cpu().squeeze().permute(1, 2, 0).detach().numpy())
        original_image = (original_image*255).astype(np.uint8)
        # _, label_pred = torch.softmax(logit, dim=0).max(0)
        label_pred = torch.argmax(logit, dim=0)

        import matplotlib
        matplotlib.use('AGG')

        # Prepare visualization canvas
        fig, axs = plt.subplots(1, 2, figsize=(12, 12))

        # Adjust spacing between images
        plt.subplots_adjust(hspace=0.1)

        # Show original image
        axs[0].imshow(img.permute(1, 2, 0))
        if label.device.type == 'cuda':
            label = label.cpu()
        axs[0].set_title('Original image' + '
' + 'Label: ' + str(int(label.__array__())))
        axs[0].axis('off')

        axs[1].imshow(cam_result.permute(1, 2, 0))
        if label_pred.device.type == 'cuda':
            label_pred = label_pred.cpu().detach()
        axs[1].set_title('Grad-CAM image' + '
' + 'Prediction: ' + str(int(label_pred.__array__())))
        axs[1].axis('off')

        plt.tight_layout()
        
        if int(label.__array__()) == int(label_pred.cpu().__array__()):
            path_out = f'{path_out_aux}/XAI/GradCAM/Correct'
        else:
            path_out = f'{path_out_aux}/XAI/GradCAM/Incorrect'

        if not os.path.exists(path_out):
            os.makedirs(path_out)
        
        plt.savefig(f'{path_out}/{name_image.replace(".jpg","")}.png')
        plt.close()
        
        # Also save the heatmap with PIL
        heatmap = (heatmap.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        heatmap = Image.fromarray(heatmap)
        path_heatmaps = f'{path_out}/HeatMaps/'
        if not os.path.exists(path_heatmaps):
            os.makedirs(path_heatmaps)
        heatmap.save(f'{path_out}/HeatMaps/{name_image.replace(".jpg","")}_heatmap.png')  
                    
    path_out_aux = paths['path_out']
    path_csv_test = paths['path_csv_test']
    
    config = normalize_config(config)
    mode = config.get('Mode', '')
    device = config.get('Device', 'cpu')

    if 'KFold' not in mode:
        if 'Binary' in mode:
            path_csv_test = path_csv_test.replace('.csv', '_Binary.csv')
        df = pd.read_csv(path_csv_test)
        name_images = [name_images.replace('.jpg', '') for name_images in df['Image']]
        contador = 0
        for i, (images, labeles) in enumerate(Test_loader):
            for image, label in zip(images, labeles):
                contador += 1
                image, label = image.unsqueeze(0).to(device), label.unsqueeze(0).to(device)
                if isinstance(image[0], str) or isinstance(label[0],str): continue

                print(f'Processing batch {i+1}/{len(Test_loader)}')

                name_image = name_images[contador-1]
                
                path_save = {
                    'path_out_aux': path_out_aux,
                    'name_image': name_image
                }
                
                eval(model=model, image=image, label=label, path_save=path_save)                
                
    elif 'KFold' in mode:
        for idx ,(images, labels, names, flags) in enumerate(Test_loader):
            for _, _, name, flag in zip(images, labels, names, flags):
                if flag == 1:
                    # Extract image and label from the dataset without transforms
                    image, label, name_image, _ = Dataset.get_image_by_name(name) 
                    image, label = image.unsqueeze(0).to(device), label.unsqueeze(0).to(device)
                    
                    path_save = {
                        'path_out_aux': path_out_aux,
                        'name_image': name_image
                    }
                    
                    eval(model=model, image=image, label=label, path_save=path_save) 
