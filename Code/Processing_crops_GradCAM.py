import os
import matplotlib
import numpy as np
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Paths are configured via environment variables.
# - EXPERIMENT_DIR: experiment output directory containing `XAI/GradCAM/Masks/`
# - SEGMENTATION_MASKS_ROOT_DIR: directory containing per-case folders (optionally grouped into subfolders)
experiment_dir = os.getenv("EXPERIMENT_DIR")
if not experiment_dir:
    raise ValueError("Set EXPERIMENT_DIR to the experiment output directory.")
gradcam_masks_dir = os.path.join(experiment_dir, "XAI", "GradCAM", "Masks")

data_dir = os.getenv("DATA_DIR", "data").strip()
output_dir = os.path.join(data_dir, "crops_subset", "processing_masks")
os.makedirs(output_dir, exist_ok=True)

segmentation_masks_root = os.getenv("SEGMENTATION_MASKS_ROOT_DIR")
if not segmentation_masks_root:
    raise ValueError("Set SEGMENTATION_MASKS_ROOT_DIR to the directory containing segmentation mask folders.")

mask_filenames = os.listdir(gradcam_masks_dir)

results = {}

# Subfolders are inferred from the masks root directory.
group_folders = [d for d in os.listdir(segmentation_masks_root) if os.path.isdir(os.path.join(segmentation_masks_root, d))]
group_folders = sorted(group_folders)

for image_index, mask_filename in enumerate(mask_filenames):
    for group_index, group_name in enumerate(group_folders):
        print(f'Image {image_index} of {len(mask_filenames)} - Group folder {group_index} of {len(group_folders)}')
        group_path = os.path.join(segmentation_masks_root, group_name)
        case_name = mask_filename.replace('_mask.png', '')
        if case_name in os.listdir(group_path):
            full_segmentation_path = os.path.join(
                group_path,
                case_name,
                'Full_Segmentation.npy',
            )
            full_segmentation = np.load(full_segmentation_path, allow_pickle=True)
            
            if full_segmentation.max() != 1. and full_segmentation.max() != 0 : 
                full_segmentation = full_segmentation / np.float32(full_segmentation.max())
            
            gradcam = plt.imread(os.path.join(gradcam_masks_dir, mask_filename))
            if gradcam.max() != 1. :gradcam = gradcam / np.float32(255)
            
            overlay = np.multiply(full_segmentation[...,0], gradcam, dtype=np.float32)
            # fusion = fusion * np.float32(255)
            # fusion = fusion.astype(np.uint8)
            
            # Compute histogram for the masked region
            masked_values = gradcam[full_segmentation[...,0] > 0]

            # Compute histogram for the region outside the mask
            outside_mask_values = gradcam[full_segmentation[...,0] == 0]

            # Sum values inside the mask
            sum_inside_mask = np.sum(masked_values)

            # Sum values over the full heatmap
            sum_total_heatmap = np.sum(gradcam)

            ratio_inside_mask = sum_inside_mask / sum_total_heatmap
            
            # Plot density estimates
            fig = plt.figure(figsize=(24, 6))
            gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 2])

            ax1 = plt.subplot(gs[0])
            ax2 = plt.subplot(gs[1])
            ax3 = plt.subplot(gs[2])
            ax4 = plt.subplot(gs[3])

            # Show segmentation mask, GradCAM and overlay
            ax1.imshow(full_segmentation[...,0], cmap='gray')
            ax1.set_title('Segmentation')
            ax1.axis('off')

            ax2.imshow(gradcam, cmap='gray')
            ax2.set_title('GradCAM')
            ax2.axis('off')

            im = ax3.imshow(overlay, cmap='gray')
            ax3.set_title('Overlay')
            ax3.axis('off')

            # Add colorbar to the third subplot
            plt.colorbar(im, ax=ax3, orientation='vertical', ticks=np.linspace(0, overlay.max(), 5))

            # Density plot in the fourth subplot
            sns.kdeplot(masked_values.flatten(), fill=True, label='Inside mask', ax=ax4)
            sns.kdeplot(outside_mask_values.flatten(), fill=True, label='Outside mask', ax=ax4)
            ax4.set_title('Intensity density')
            ax4.set_xlabel('Grad-CAM intensity value')
            ax4.set_ylabel('Density')
            ax4.legend()

            plt.tight_layout()
            # plt.title(f'Intensity proportion inside mask: {proporcion_dentro_mascara:.2f}')
            plt.title('Intensity density comparison: inside vs. outside the mask')
            # plt.show()
            analysis_dir = os.path.join(output_dir, 'Mask_GradCAM_Analysis')
            os.makedirs(analysis_dir, exist_ok=True)
            plt.savefig(os.path.join(analysis_dir, case_name))
            plt.close()      
            
            results[case_name] = ratio_inside_mask
            
            plt.figure()
            sns.kdeplot(masked_values.flatten(), fill=True, label='Inside mask')
            sns.kdeplot(outside_mask_values.flatten(), fill=True, label='Outside mask')
            plt.title('Intensity density')
            plt.xlabel('Grad-CAM intensity value')
            plt.ylabel('Density')
            plt.legend()
            densities_dir = os.path.join(output_dir, 'Densities')
            os.makedirs(densities_dir, exist_ok=True)
            plt.savefig(os.path.join(densities_dir, f'{case_name}_density.png'))
            plt.close()
            
            if masked_values.size == 0:
                print("No data inside the mask")
            else:
                # Prepare the plot
                ax = sns.kdeplot(masked_values, color="blue", label="Inside mask")
                ax = sns.kdeplot(outside_mask_values, color="red", label="Outside mask")

                # Extract KDE line data
                lines = ax.get_lines()
                density1_x, density1_y = lines[0].get_data()
                density2_x, density2_y = lines[1].get_data()

                # Compute intersection area over common x-range
                common_x = np.linspace(
                    max(min(density1_x), min(density2_x)),
                    min(max(density1_x), max(density2_x)),
                    1000,
                )
                density1_common_y = np.interp(common_x, density1_x, density1_y)
                density2_common_y = np.interp(common_x, density2_x, density2_y)
                intersection_y = np.minimum(density1_common_y, density2_common_y)

                # Area under the intersection curve
                intersection_area = np.trapz(intersection_y, common_x)

                # Clear lines to avoid duplicates
                ax.clear()

                # Redraw KDE plots on the same axis
                sns.kdeplot(masked_values, color="blue", fill=True, label="Inside mask", ax=ax)
                sns.kdeplot(outside_mask_values, color="red", fill=True, label="Outside mask", ax=ax)

                # Fill intersection area
                ax.fill_between(common_x, intersection_y, color="green", alpha=1, label="Intersection")

                # Save plot with intersection area
                plt.legend()
                plt.title(f"Intersection area: {intersection_area:.4f}")
                intersections_dir = os.path.join(output_dir, 'Intersections')
                os.makedirs(intersections_dir, exist_ok=True)
                plt.savefig(os.path.join(intersections_dir, f'{case_name}_intersection.png'))

        else:
            print(f'Case {case_name} not found in group folder {group_name}')
import pandas as pd
df = pd.DataFrame(results.items(), columns=['Image', 'Proportion'])
df.to_csv(os.path.join(output_dir, 'GradCAM_mask_proportion.csv'), index=False)
