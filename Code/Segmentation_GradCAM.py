import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from utils import similarity_coefficients

# Paths to GradCAM outputs and segmentation masks
path_aux = os.getenv("GRADCAM_DIR")
if not path_aux:
    raise ValueError("Set the GRADCAM_DIR environment variable to the GradCAM directory path.")

path_GRADCAM = os.path.join(path_aux, "Heatmaps")
path_segmentation_masks = os.getenv("SEGMENTATION_MASKS_DIR")
if not path_segmentation_masks:
    raise ValueError("Set the SEGMENTATION_MASKS_DIR environment variable to the segmentation masks directory path.")
path_out = os.path.join(path_aux, "Segmentation_GradCAM")

# Load data
segmentation_cases = os.listdir(path_segmentation_masks)
names, dices, jaccards = [], [], []
threshold = 0.5

for i, case_name in enumerate(segmentation_cases):
    
    print(f'Processing {i+1}/{len(segmentation_cases)}')
    
    npy_path = os.path.join(path_segmentation_masks, case_name, 'Full_Segmentation.npy')
    png_path = os.path.join(path_segmentation_masks, case_name, 'Full_Segmentation.png')
    if os.path.isfile(npy_path):
        mask = np.load(npy_path)[:, :, 0]
    elif os.path.isfile(png_path):
        mask = np.asarray(Image.open(png_path))
    else:
        continue
        
    if np.max(mask) != 0:
        mask = mask / np.max(mask)
    mask[mask > 0] = 1
    mask = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
    
    heatmap_path = os.path.join(path_GRADCAM, case_name + '_heatmap.png')
    if not os.path.exists(heatmap_path):
        continue
    else:
        gradcam_heatmap = Image.open(heatmap_path)
        gradcam_array = np.array(gradcam_heatmap).astype(np.float32)
    
    segmentation_gradcam = (mask * gradcam_array).astype(np.uint8)
    if not os.path.exists(path_out): os.makedirs(path_out)
    
    Image.fromarray(segmentation_gradcam).save(os.path.join(path_out, case_name + '.png'))
    
    gradcam_image = np.load(os.path.join(path_aux, 'GradCAM_Arrays', case_name + '.npy'))
    
    # Plot mask, GradCAM and the combination
    import matplotlib
    matplotlib.use('Agg')
    fig, ax = plt.subplots(1,4,figsize=(20,10))
    ax[0].imshow(mask)
    ax[0].set_title('Mask')
    ax[1].imshow(gradcam_heatmap)
    ax[1].set_title('GradCAM')
    ax[2].imshow(segmentation_gradcam)
    ax[2].set_title('Segmentation + GradCAM')
    #### Show image without overlay
    ax[3].imshow(gradcam_image)
    ax[3].set_title('Image + GradCAM')
    if not os.path.exists(os.path.join(path_aux,'FullSubplots')): os.makedirs(os.path.join(path_aux,'FullSubplots'))
    plt.savefig(os.path.join(path_aux,'FullSubplots',case_name+'.png'))
    plt.close()
    ## Dice and Jaccard coefficients
    # Prepare data
    mask = mask[:, :, 0]
    gradcam_gray = np.asarray(gradcam_heatmap.convert('L'))
    # GradCAM_GL = np.copy(GradCAM_GL)
    gradcam_gray =  gradcam_gray / np.max(gradcam_gray)
    
    gradcam_threshold = np.copy(gradcam_gray)
    gradcam_threshold[gradcam_threshold < threshold] = 0
    gradcam_threshold[gradcam_threshold >= threshold] = 1
    
    dice, jaccard = similarity_coefficients(mask, gradcam_threshold)
    names.append(case_name)
    dices.append(dice)
    jaccards.append(jaccard)

df = pd.DataFrame({'Name':names, 'Dice':dices, 'Jaccard':jaccards})
dice_mean, jaccard_mean = np.mean(dices), np.mean(jaccards)
dice_std, jaccard_std = np.std(dices), np.std(jaccards)
# Add means and standard deviations
print(f'Mean Dice: {dice_mean} +/- {dice_std}\n'
      f'Mean Jaccard: {jaccard_mean} +/- {jaccard_std}'
)
df.to_excel(os.path.join(path_aux,'Dice_Jaccard.xlsx'),index=False)

    
