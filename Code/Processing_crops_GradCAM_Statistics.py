"""
GradCAM mask processing with statistical analysis
=================================================

Enhanced version with rigorous statistical tests to compare GradCAM intensity
distributions inside vs. outside segmentation masks.

Implemented tests:
- Z-test (asymptotic)
- Welch's t-test (robust to heteroscedasticity)
- Mann–Whitney U test (non-parametric, robust to non-normality)
- Cohen's d effect size
- Bonferroni and Benjamini–Hochberg FDR corrections
"""

import os
import matplotlib
import numpy as np
import seaborn as sns
import warnings
import pandas as pd
from typing import Dict, List, Any

warnings.filterwarnings("ignore")
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Statistical tests module
from statistical_tests import (
    run_all_tests,
    apply_multiple_comparison_corrections,
    print_test_summary,
    StatisticalTestResult
)


def process_single_image(
    gradcam: np.ndarray,
    segmentation: np.ndarray,
    image_name: str,
    path_out: str,
    save_plots: bool = True
) -> Dict[str, Any]:
    """
    Processes a single image: computes summary statistics and runs all tests.
    
    Parameters
    ----------
    gradcam : np.ndarray
        GradCAM heatmap (normalized to [0, 1])
    segmentation : np.ndarray
        Binary segmentation mask
    image_name : str
        Image identifier
    path_out : str
        Output directory path
    save_plots : bool
        Whether to save figures/plots
    
    Returns
    -------
    dict
        Full results (proportions, statistics and p-values)
    """
    # Extract values inside and outside the mask
    mask = segmentation[..., 0] if segmentation.ndim == 3 else segmentation
    masked_values = gradcam[mask > 0]
    outside_mask_values = gradcam[mask == 0]
    
    # Check for sufficient data
    if masked_values.size < 2:
        print(f"  [WARN] Insufficient inside-mask data for {image_name}")
        return None
    
    # Basic summary statistics
    sum_inside_mask = np.sum(masked_values)
    sum_total = np.sum(gradcam)
    ratio_inside_mask = sum_inside_mask / sum_total if sum_total > 0 else 0
    
    # Overlay (mask × GradCAM)
    overlay = np.multiply(mask, gradcam, dtype=np.float32)
    
    # Run all statistical tests
    test_results = run_all_tests(
        inside_mask=masked_values,
        outside_mask=outside_mask_values,
        alternative='two-sided'
    )
    
    # Compile results
    results = {
        'image_name': image_name,
        'proportion_inside': ratio_inside_mask,
        'n_pixels_inside': len(masked_values),
        'n_pixels_outside': len(outside_mask_values),
        'mean_inside': np.mean(masked_values),
        'mean_outside': np.mean(outside_mask_values),
        'std_inside': np.std(masked_values),
        'std_outside': np.std(outside_mask_values),
        'median_inside': np.median(masked_values),
        'median_outside': np.median(outside_mask_values),
    }
    
    # Add test results
    for test_name, test_result in test_results.items():
        results[f'{test_name}_statistic'] = test_result.statistic
        results[f'{test_name}_p_value'] = test_result.p_value
        results[f'{test_name}_effect_size'] = test_result.effect_size
        results[f'{test_name}_effect_interp'] = test_result.effect_size_interpretation
    
    # Save plots if requested
    if save_plots:
        save_analysis_plots(
            segmentation=mask,
            gradcam=gradcam,
            overlay=overlay,
            masked_values=masked_values,
            outside_mask_values=outside_mask_values,
            test_results=test_results,
            proportion_inside=ratio_inside_mask,
            image_name=image_name,
            path_out=path_out
        )
    
    return results


def save_analysis_plots(
    segmentation: np.ndarray,
    gradcam: np.ndarray,
    overlay: np.ndarray,
    masked_values: np.ndarray,
    outside_mask_values: np.ndarray,
    test_results: Dict[str, StatisticalTestResult],
    proportion_inside: float,
    image_name: str,
    path_out: str
) -> None:
    """
    Saves full visualizations including statistical results.
    """
    # Create output directories
    dirs = ['Mask_GradCAM_Analysis', 'Densities', 'Intersections', 'Statistical_Summary']
    for d in dirs:
        os.makedirs(f'{path_out}/{d}', exist_ok=True)
    
    # =========================================================================
    # Plot 1: Full analysis with statistical annotations
    # =========================================================================
    fig = plt.figure(figsize=(28, 8))
    gs = gridspec.GridSpec(1, 5, width_ratios=[1, 1, 1, 1.5, 1.5])
    
    ax1 = plt.subplot(gs[0])
    ax2 = plt.subplot(gs[1])
    ax3 = plt.subplot(gs[2])
    ax4 = plt.subplot(gs[3])
    ax5 = plt.subplot(gs[4])
    
    # Segmentation
    ax1.imshow(segmentation, cmap='gray')
    ax1.set_title('Segmentation', fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    # GradCAM
    ax2.imshow(gradcam, cmap='jet')
    ax2.set_title('GradCAM', fontsize=12, fontweight='bold')
    ax2.axis('off')
    
    # Overlay
    im = ax3.imshow(overlay, cmap='jet')
    ax3.set_title('Overlay', fontsize=12, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im, ax=ax3, orientation='vertical', fraction=0.046)
    
    # Density plot
    sns.kdeplot(masked_values.flatten(), fill=True, label='Inside mask', 
                ax=ax4, color='#2ecc71', alpha=0.6)
    sns.kdeplot(outside_mask_values.flatten(), fill=True, label='Outside mask', 
                ax=ax4, color='#e74c3c', alpha=0.6)
    ax4.set_title('Intensity density', fontsize=12, fontweight='bold')
    ax4.set_xlabel('GradCAM intensity')
    ax4.set_ylabel('Density')
    ax4.legend(loc='upper right')
    
    # Statistical summary panel
    ax5.axis('off')
    
    # Build summary text
    z_test = test_results.get('z_test')
    welch = test_results.get('welch_t_test')
    mann = test_results.get('mann_whitney')
    
    stats_text = f"""Statistical summary
{'─' * 35}

Proportion inside mask: {proportion_inside:.4f}

Z-test
  z = {z_test.statistic:.4f}
  p = {z_test.p_value:.2e}
  d = {z_test.effect_size:.4f} ({z_test.effect_size_interpretation})

Welch's t-test
  t = {welch.statistic:.4f}
  p = {welch.p_value:.2e}
  d = {welch.effect_size:.4f} ({welch.effect_size_interpretation})

Mann–Whitney U
  U = {mann.statistic:.2e}
  p = {mann.p_value:.2e}
  r = {mann.effect_size:.4f} ({mann.effect_size_interpretation})

{'─' * 35}
n (inside):   {z_test.n_group1:,}
n (outside):  {z_test.n_group2:,}
μ (inside):   {z_test.mean_group1:.4f}
μ (outside):  {z_test.mean_group2:.4f}
"""
    
    ax5.text(0.05, 0.95, stats_text, transform=ax5.transAxes, 
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax5.set_title('Statistical tests', fontsize=12, fontweight='bold')
    
    plt.suptitle(f'GradCAM analysis: {image_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{path_out}/Mask_GradCAM_Analysis/{image_name}', dpi=150, bbox_inches='tight')
    plt.close()
    
    # =========================================================================
    # Plot 2: Density with intersection
    # =========================================================================
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # KDE
    ax = sns.kdeplot(masked_values, color="#2ecc71", label="Inside mask", ax=ax)
    ax = sns.kdeplot(outside_mask_values, color="#e74c3c", label="Outside mask", ax=ax)
    
    # Extract line data for intersection area
    lines = ax.get_lines()
    if len(lines) >= 2:
        density1_x, density1_y = lines[0].get_data()
        density2_x, density2_y = lines[1].get_data()
        
        # Compute intersection
        common_x = np.linspace(
            max(min(density1_x), min(density2_x)),
            min(max(density1_x), max(density2_x)),
            1000
        )
        density1_common_y = np.interp(common_x, density1_x, density1_y)
        density2_common_y = np.interp(common_x, density2_x, density2_y)
        intersection_y = np.minimum(density1_common_y, density2_common_y)
        intersection_area = np.trapz(intersection_y, common_x)
        
        # Clear and redraw with filled intersection
        ax.clear()
        sns.kdeplot(masked_values, color="#2ecc71", fill=True, 
                    label="Inside mask", ax=ax, alpha=0.5)
        sns.kdeplot(outside_mask_values, color="#e74c3c", fill=True, 
                    label="Outside mask", ax=ax, alpha=0.5)
        ax.fill_between(common_x, intersection_y, color="#3498db", 
                        alpha=0.8, label=f"Intersection (A={intersection_area:.4f})")
    
    # Add statistical annotations
    annotation = (f"Cohen's d = {z_test.effect_size:.3f} ({z_test.effect_size_interpretation})\n"
                  f"p(Welch) = {welch.p_value:.2e}")
    ax.annotate(annotation, xy=(0.98, 0.98), xycoords='axes fraction',
                ha='right', va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.set_xlabel('GradCAM intensity', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title(f'Intensity density comparison\n{image_name}', fontsize=12, fontweight='bold')
    ax.legend(loc='upper left')
    
    plt.tight_layout()
    plt.savefig(f'{path_out}/Intersections/{image_name.replace(".png", "")}_intersection.png', 
                dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """Main processing pipeline."""
    
    # Configuration via environment variables
    experiment_dir = os.getenv("EXPERIMENT_DIR")
    if not experiment_dir:
        raise ValueError("Set EXPERIMENT_DIR to the experiment output directory.")
    gradcam_masks_dir = os.path.join(experiment_dir, "XAI", "GradCAM", "Masks")

    data_dir = os.getenv("DATA_DIR", "data").strip()
    path_out = os.path.join(data_dir, "crops_subset", "processing_masks")
    
    # Create output directories
    os.makedirs(path_out, exist_ok=True)
    for subdir in ['Mask_GradCAM_Analysis', 'Densities', 'Intersections', 'Statistical_Summary']:
        os.makedirs(f'{path_out}/{subdir}', exist_ok=True)
    
    mask_filenames = os.listdir(gradcam_masks_dir)
    all_results = []
    
    # Collect p-values for multiple-comparisons correction
    z_test_p_values = []
    welch_p_values = []
    mann_whitney_p_values = []
    image_names = []
    
    segmentation_masks_root = os.getenv("SEGMENTATION_MASKS_ROOT_DIR")
    if not segmentation_masks_root:
        raise ValueError("Set SEGMENTATION_MASKS_ROOT_DIR to the directory containing segmentation mask folders.")

    group_folders = [d for d in os.listdir(segmentation_masks_root) if os.path.isdir(os.path.join(segmentation_masks_root, d))]
    group_folders = sorted(group_folders)

    print(f"Processing {len(mask_filenames)} masks...")
    print("=" * 60)
    
    for mask_index, mask_filename in enumerate(mask_filenames):
        for group_name in group_folders:
            group_path = os.path.join(segmentation_masks_root, group_name)
            case_name = mask_filename.replace('_mask.png', '')
            
            if case_name in os.listdir(group_path):
                print(f"[{mask_index + 1}/{len(mask_filenames)}] {mask_filename} - {group_name}")
                
                # Load segmentation
                segmentation_path = os.path.join(group_path, case_name, 'Full_Segmentation.npy')
                segmentation = np.load(segmentation_path, allow_pickle=True)
                
                # Normalize segmentation
                if segmentation.max() not in [0, 1]:
                    segmentation = segmentation / np.float32(segmentation.max())
                
                # Load GradCAM
                gradcam = plt.imread(os.path.join(gradcam_masks_dir, mask_filename))
                if gradcam.max() != 1.:
                    gradcam = gradcam / np.float32(255)
                
                # Process image
                results = process_single_image(
                    gradcam=gradcam,
                    segmentation=segmentation,
                    image_name=mask_filename.replace('_mask', ''),
                    path_out=path_out,
                    save_plots=True
                )
                
                if results is not None:
                    all_results.append(results)
                    image_names.append(results['image_name'])
                    z_test_p_values.append(results['z_test_p_value'])
                    welch_p_values.append(results['welch_t_test_p_value'])
                    mann_whitney_p_values.append(results['mann_whitney_p_value'])
                
                break  # Image found in this folder; move to next
    
    # Convert results to a DataFrame
    df = pd.DataFrame(all_results)
    
    # Apply multiple-comparisons corrections
    print("\n" + "=" * 60)
    print("Applying multiple-comparisons corrections...")
    print("=" * 60)
    
    for test_name, p_values in [('z_test', z_test_p_values), 
                                  ('welch_t_test', welch_p_values),
                                  ('mann_whitney', mann_whitney_p_values)]:
        if len(p_values) > 0:
            p_array = np.array(p_values)
            corrections = apply_multiple_comparison_corrections(p_array, alpha=0.05)
            
            df[f'{test_name}_bonferroni_p'] = corrections['bonferroni_corrected_p']
            df[f'{test_name}_bonferroni_sig'] = corrections['bonferroni_significant']
            df[f'{test_name}_fdr_p'] = corrections['fdr_corrected_p']
            df[f'{test_name}_fdr_sig'] = corrections['fdr_significant']
            
            print(f"\n{test_name.upper()}:")
            print(f"  Significant (uncorrected, α=0.05): {np.sum(p_array < 0.05)}/{len(p_array)}")
            print(f"  Significant (Bonferroni):          {corrections['bonferroni_n_significant']}/{len(p_array)}")
            print(f"  Significant (FDR):                 {corrections['fdr_n_significant']}/{len(p_array)}")
    
    # Save results
    output_csv = f'{path_out}/Statistical_Summary/statistical_results.csv'
    df.to_csv(output_csv, index=False)
    print(f"\nResults saved to: {output_csv}")
    
    # Generate summary report
    generate_summary_report(df, path_out)
    print(f"\n Report: {path_out}/Statistical_Summary/analysis_report.txt")
    
    return df


def generate_summary_report(df: pd.DataFrame, path_out: str) -> None:
    """Generates a summary report of the statistical findings."""
    
    report_path = f'{path_out}/Statistical_Summary/analysis_report.txt'
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("STATISTICAL ANALYSIS REPORT: GradCAM vs. segmentation masks\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"Total images analyzed: {len(df)}\n\n")
        
        # Proportion statistics
        f.write("PROPORTION OF ACTIVATION INSIDE THE MASK\n")
        f.write("-" * 40 + "\n")
        f.write(f"Mean:     {df['proportion_inside'].mean():.4f}\n")
        f.write(f"Median:   {df['proportion_inside'].median():.4f}\n")
        f.write(f"Std:      {df['proportion_inside'].std():.4f}\n")
        f.write(f"Minimum:  {df['proportion_inside'].min():.4f}\n")
        f.write(f"Maximum:  {df['proportion_inside'].max():.4f}\n\n")
        
        # Effect size summary
        f.write("EFFECT SIZE SUMMARY (Cohen's d from Welch's t-test)\n")
        f.write("-" * 40 + "\n")
        effect_sizes = df['welch_t_test_effect_size']
        f.write(f"Mean |d|:   {effect_sizes.abs().mean():.4f}\n")
        f.write(f"Median |d|: {effect_sizes.abs().median():.4f}\n")
        
        # Count by interpretation label
        interp_counts = df['welch_t_test_effect_interp'].value_counts()
        f.write("\nEffect size distribution:\n")
        for interp, count in interp_counts.items():
            f.write(f"  {interp}: {count} ({100*count/len(df):.1f}%)\n")
        
        f.write("\n\nSIGNIFICANCE SUMMARY (α = 0.05)\n")
        f.write("-" * 40 + "\n")
        
        for test in ['z_test', 'welch_t_test', 'mann_whitney']:
            f.write(f"\n{test.upper()}:\n")
            n_raw = (df[f'{test}_p_value'] < 0.05).sum()
            n_bonf = df[f'{test}_bonferroni_sig'].sum() if f'{test}_bonferroni_sig' in df.columns else 0
            n_fdr = df[f'{test}_fdr_sig'].sum() if f'{test}_fdr_sig' in df.columns else 0
            
            f.write(f"  Uncorrected: {n_raw}/{len(df)} ({100*n_raw/len(df):.1f}%)\n")
            f.write(f"  Bonferroni:  {n_bonf}/{len(df)} ({100*n_bonf/len(df):.1f}%)\n")
            f.write(f"  FDR (BH):    {n_fdr}/{len(df)} ({100*n_fdr/len(df):.1f}%)\n")
        
        f.write("\n\n" + "=" * 70 + "\n")
        f.write("INTERPRETATION NOTES\n")
        f.write("=" * 70 + "\n")
        f.write("""
- Z-test and Welch's t-test assume normality (asymptotically valid for large n).
- Mann–Whitney U is non-parametric; use when distributions are not normal.
- Cohen's d: |d| < 0.2 (negligible), 0.2–0.5 (small), 0.5–0.8 (medium), >0.8 (large).
- Bonferroni: conservative; controls the family-wise error rate (FWER).
- FDR (Benjamini–Hochberg): less conservative; controls the false discovery rate.
- With large n (pixels), small differences can become statistically significant;
  always interpret p-values alongside effect sizes.
""")
    
    print(f"Summary report saved to: {report_path}")


if __name__ == "__main__":
    df_results = main()
