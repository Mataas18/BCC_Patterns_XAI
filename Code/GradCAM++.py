import os
import torch
import matplotlib
import pandas as pd
import matplotlib.pyplot as plt
from torchvision.transforms import v2 as transforms
from utils import MultiLabelDataset, plot_GradCAM, plot_spatial_attention, Multilabel2Binary, Json2Dict
import torch.nn.functional as F
from get_models import SimpleBinaryModel, SimpleBinaryModel_Attention
from torch.utils.data import DataLoader
import cv2
import numpy as np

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
df = pd.read_csv(path_csv_test)

if 'Binary' in config['Mode'] and not os.path.exists(path_csv_test.replace('.csv', '_Binary.csv')): 
    Multilabel2Binary(csv=path_csv_test)
    path_csv_test = path_csv_test.replace('.csv', '_Binary.csv')
elif 'Binary' in config['Mode'] and os.path.exists(path_csv_test.replace('.csv', '_Binary.csv')):
    path_csv_test = path_csv_test.replace('.csv', '_Binary.csv')
        
class GradCAM(object):
    """Computes a GradCAM saliency map.

    Simple example:

        # initialize a model, model_dict and gradcam
        resnet = torchvision.models.resnet101(pretrained=True)
        resnet.eval()
        model_dict = dict(model_type='resnet', arch=resnet, layer_name='layer4', input_size=(224, 224))
        gradcam = GradCAM(model_dict)

        # load an image and normalize with mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        img = load_img()
        normed_img = normalizer(img)

        # get a GradCAM saliency map for class index 10
        mask, logit = gradcam(normed_img, class_idx=10)

        # create a heatmap and synthesize the result using heatmap and image
        heatmap, cam_result = visualize_cam(mask, img)


    Args:
        model_dict (dict): dictionary with 'model_type', 'arch', 'layer_name' and (optional) 'input_size'.
        verbose (bool): whether to print the saliency map size given 'layer_name' and 'input_size'.
    """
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

        if 'vgg' in model_type.lower():
            # target_layer = find_vgg_layer(self.model_arch, layer_name)
            pass
        elif 'resnet' in model_type.lower():
            # target_layer = find_resnet_layer(self.model_arch, layer_name)
            pass
        elif 'densenet' in model_type.lower():
            # target_layer = find_densenet_layer(self.model_arch, layer_name)
            pass
        elif 'alexnet' in model_type.lower():
            # target_layer = find_alexnet_layer(self.model_arch, layer_name)
            pass
        elif 'squeezenet' in model_type.lower():
            # target_layer = find_squeezenet_layer(self.model_arch, layer_name)
            pass
        elif 'mobilenet' in model_type.lower():
            target_layer = self.model_arch.mobilenet.features[-1]
        

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)

        if verbose:
            try:
                input_size = model_dict['input_size']
            except KeyError:
                print("Please specify the input size in model_dict, e.g. {'input_size': (224, 224)}")
                pass
            else:
                device = 'cuda' if next(self.model_arch.parameters()).is_cuda else 'cpu'
                self.model_arch(torch.zeros(1, 3, *(input_size), device=device))
                print('saliency map size:', self.activations['value'].shape[2:])


    def forward(self, input, class_idx=None, retain_graph=False):
        """
        Args:
            input: input image of shape (1, 3, H, W).
            class_idx (int): class index to compute GradCAM for. If not provided,
                the class with the highest prediction score is used.

        Return:
            mask: saliency map with the same spatial size as the input.
            logit: model output.
        """
        b, c, h, w = input.size()

        logit = self.model_arch(input)
        if class_idx is None:
            # score = logit[:, logit.max(1)[-1]].squeeze()
            score = logit[logit.max(0)[-1]].squeeze() # max(1) si es multilabel--multiclass
            
        else:
            score = logit[:, class_idx].squeeze()

        self.model_arch.zero_grad()
        score.backward(retain_graph=retain_graph)
        gradients = self.gradients['value']
        activations = self.activations['value']
        b, k, u, v = gradients.size()

        alpha = gradients.view(b, k, -1).mean(2)
        #alpha = F.relu(gradients.view(b, k, -1)).mean(2)
        weights = alpha.view(b, k, 1, 1)

        saliency_map = (weights*activations).sum(1, keepdim=True)
        saliency_map = F.relu(saliency_map)
        saliency_map = F.upsample(saliency_map, size=(h, w), mode='bilinear', align_corners=False)
        saliency_map_min, saliency_map_max = saliency_map.min(), saliency_map.max()
        saliency_map = (saliency_map - saliency_map_min).div(saliency_map_max - saliency_map_min).data

        return saliency_map, logit
    
class GradCAMpp(GradCAM):
    """Computes a GradCAM++ saliency map.

    Simple example:

        # initialize a model, model_dict and gradcampp
        resnet = torchvision.models.resnet101(pretrained=True)
        resnet.eval()
        model_dict = dict(model_type='resnet', arch=resnet, layer_name='layer4', input_size=(224, 224))
        gradcampp = GradCAMpp(model_dict)

        # load an image and normalize with mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        img = load_img()
        normed_img = normalizer(img)

        # get a GradCAM++ saliency map for class index 10
        mask, logit = gradcampp(normed_img, class_idx=10)

        # create a heatmap and synthesize the result using heatmap and image
        heatmap, cam_result = visualize_cam(mask, img)


    Args:
        model_dict (dict): dictionary with 'model_type', 'arch', 'layer_name' and (optional) 'input_size'.
        verbose (bool): whether to print the saliency map size given 'layer_name' and 'input_size'.
    """
    def __init__(self, model_dict, verbose=False):
        super(GradCAMpp, self).__init__(model_dict, verbose)

    def forward(self, input, class_idx=None, retain_graph=False):
        """
        Args:
            input: input image of shape (1, 3, H, W).
            class_idx (int): class index to compute GradCAM++ for. If not provided,
                the class with the highest prediction score is used.

        Return:
            mask: saliency map with the same spatial size as the input.
            logit: model output.
        """
        b, c, h, w = input.size()

        logit = self.model_arch(input).squeeze()
        if class_idx is None:
            score = logit[logit.max(0)[-1]].squeeze() # max(1) si es multilabel--multiclass
        else:
            score = logit[class_idx].squeeze() 
            
        self.model_arch.zero_grad()
        score.backward(retain_graph=retain_graph)
        gradients = self.gradients['value'] # dS/dA
        activations = self.activations['value'] # A
        b, k, u, v = gradients.size()

        alpha_num = gradients.pow(2)
        alpha_denom = gradients.pow(2).mul(2) + \
                      activations.mul(gradients.pow(3)).view(b, k, u*v).sum(-1, keepdim=True).view(b, k, 1, 1)
        alpha_denom = torch.where(alpha_denom != 0.0, alpha_denom, torch.ones_like(alpha_denom))

        alpha = alpha_num.div(alpha_denom+1e-7)
        positive_gradients = F.relu(score.exp()*gradients) # ReLU(dY/dA) == ReLU(exp(S)*dS/dA))
        weights = (alpha*positive_gradients).view(b, k, u*v).sum(-1).view(b, k, 1, 1)

        saliency_map = (weights*activations).sum(1, keepdim=True)
        saliency_map = F.relu(saliency_map)
        saliency_map = F.upsample(saliency_map, size=(224, 224), mode='bilinear', align_corners=False)
        saliency_map_min, saliency_map_max = saliency_map.min(), saliency_map.max()
        saliency_map = (saliency_map-saliency_map_min).div(saliency_map_max-saliency_map_min).data

        return saliency_map, logit

    def __call__(self, input, class_idx=None, retain_graph=False):
        return self.forward(input, class_idx, retain_graph)

def visualize_cam(mask, img):
    """Builds a heatmap from the mask and synthesizes the GradCAM result.

    Args:
        mask (torch.tensor): mask of shape (1, 1, H, W), values in [0, 1].
        img (torch.tensor): image of shape (1, 3, H, W), values in [0, 1].

    Return:
        heatmap (torch.tensor): heatmap of shape (3, H, W).
        result (torch.tensor): GradCAM result synthesized with the heatmap.
    """
    heatmap = cv2.applyColorMap(np.uint8(255 * mask.cpu().squeeze()), cv2.COLORMAP_JET)
    heatmap = torch.from_numpy(heatmap).permute(2, 0, 1).float().div(255)
    b, g, r = heatmap.split(1)
    heatmap = torch.cat([r, g, b])
    
    result = heatmap+img.cpu()
    result = result.div(result.max()).squeeze()
    
    return heatmap, result, img.cpu().squeeze()
        
transforms_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToImage(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)) # Normalization btw 0-1
    # transforms.Normalize((0.0,), (1.0,)) # Normalization btw 0-1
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
    gradcam = GradCAMpp(model_dict)
    mask, logit = gradcam(input=image, class_idx=label)
    heatmap, cam_result, img = visualize_cam(mask, image)
    #Min max normalization of cam_result
    cam_result = (cam_result - cam_result.min()) / (cam_result.max() - cam_result.min())
    
    original_image = (image.cpu().squeeze().permute(1, 2, 0).numpy())
    original_image = (original_image*255).astype(np.uint8)
    _, label_pred = torch.softmax(logit, dim=0).max(0)
    
    matplotlib.use('AGG')
    # Set up the visualization space
    fig, axs = plt.subplots(1, 2, figsize=(12, 12))  # 2 rows, 2 columns

    # Set space between the images
    plt.subplots_adjust(hspace=0.1)

    # Show the original image in the first axis
    axs[0].imshow(img.permute(1, 2, 0))
    if label.device.type == 'cuda':
        label = label.cpu()
    axs[0].set_title('Original image' + '\n' + 'Label: ' + str(int(label.__array__())))
    axs[0].axis('off')  # Hide the axes

    axs[1].imshow(cam_result.permute(1,2,0))  
    if label_pred.device.type == 'cuda':
        label_pred = label_pred.cpu().detach()
    axs[1].set_title('Grad-CAM image' + '\n' + 'Prediction: ' + str(int(label_pred.__array__())))
    axs[1].axis('off')  # Hide the axes

    plt.tight_layout()
    
    if int(label.__array__()) == int(label_pred.cpu().__array__()):
        path_out = f'{path_out_aux}/XAI/GradCAM++/Correct'
    else:
        path_out = f'{path_out_aux}/XAI/GradCAM++/Incorrect'

    if not os.path.exists(path_out):
        os.makedirs(path_out)
    
    plt.savefig(f'{path_out}/{name_image}.png')
    plt.close()


