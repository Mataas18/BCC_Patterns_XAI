"""
GradCAM processing with energy-based analysis
=============================================

Full pipeline that integrates linear and energy-based metrics for a more
complete XAI analysis of GradCAM heatmaps.
"""

import os 
import matplotlib
import numpy as np
import seaborn as sns
import warnings
import pandas as pd
from typing import Dict, List, Any, Optional

warnings.filterwarnings("ignore")
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

from statistical_tests import (
    run_all_tests,
    apply_multiple_comparison_corrections,
    compute_cohens_d
)
from energy_analysis import (
    compute_energy_metrics,
    comprehensive_energy_analysis,
    energy_based_statistical_tests
)


def process_image_complete(
    gradcam: np.ndarray,
    segmentation: np.ndarray,
    image_name: str,
    path_out: str,
    save_plots: bool = True
) -> Dict[str, Any]:
    """
    Processes one image with both linear and energy-based analysis.
    
    Parameters
    ----------
    gradcam : np.ndarray
        GradCAM heatmap normalized to [0, 1]
    segmentation : np.ndarray
        Binary segmentation mask
    image_name : str
        Image identifier
    path_out : str
        Output directory
    save_plots : bool
        Whether to save visualizations
    
    Returns
    -------
    dict
        Full results dictionary
    """
    # Ensure 2D
    mask = segmentation[..., 0] if segmentation.ndim == 3 else segmentation
    if gradcam.ndim == 3:
        gradcam = gradcam[..., 0] if gradcam.shape[-1] in [1, 3, 4] else gradcam
    
    mask_binary = mask > 0
    datos_inside = gradcam[mask_binary]
    datos_outside = gradcam[~mask_binary]
    
    if datos_inside.size < 2:
        print(f"  [WARN] Insufficient inside-mask data: {image_name}")
        return None
    
    results = {'image_name': image_name}
    
    # =========================================================================
    # LINEAR ANALYSIS
    # =========================================================================
    sum_inside = np.sum(datos_inside)
    sum_total = np.sum(gradcam)
    results['proportion_linear'] = sum_inside / sum_total if sum_total > 0 else 0
    
    # Linear summary stats
    results['mean_linear_inside'] = np.mean(datos_inside)
    results['mean_linear_outside'] = np.mean(datos_outside)
    results['std_linear_inside'] = np.std(datos_inside)
    results['std_linear_outside'] = np.std(datos_outside)
    
    # Statistical tests in the linear domain
    linear_tests = run_all_tests(datos_inside, datos_outside, alternative='two-sided')
    for test_name, test_result in linear_tests.items():
        results[f'linear_{test_name}_stat'] = test_result.statistic
        results[f'linear_{test_name}_p'] = test_result.p_value
        results[f'linear_{test_name}_d'] = test_result.effect_size
    
    # =========================================================================
    # ENERGY ANALYSIS
    # =========================================================================
    energy_inside = np.sum(datos_inside ** 2)
    energy_outside = np.sum(datos_outside ** 2)
    energy_total = energy_inside + energy_outside
    
    results['proportion_energy'] = energy_inside / energy_total if energy_total > 0 else 0
    results['energy_inside'] = energy_inside
    results['energy_outside'] = energy_outside
    results['energy_total'] = energy_total
    
    # Energy density (area-normalized)
    results['energy_density_inside'] = energy_inside / len(datos_inside)
    results['energy_density_outside'] = energy_outside / len(datos_outside) if len(datos_outside) > 0 else 0
    results['energy_density_ratio'] = (
        results['energy_density_inside'] / results['energy_density_outside']
        if results['energy_density_outside'] > 0 else np.inf
    )
    
    # Energy summary stats
    results['mean_energy_inside'] = np.mean(datos_inside ** 2)
    results['mean_energy_outside'] = np.mean(datos_outside ** 2)
    
    # Energy statistical tests
    energy_tests = energy_based_statistical_tests(datos_inside, datos_outside, alternative='two-sided')
    
    # Z-test energy
    results['energy_ztest_stat'] = energy_tests['z_test_energy']['statistic']
    results['energy_ztest_p'] = energy_tests['z_test_energy']['p_value']
    results['energy_ztest_d'] = energy_tests['z_test_energy']['cohens_d']
    
    # Welch t-test energy
    results['energy_welch_stat'] = energy_tests['welch_energy']['statistic']
    results['energy_welch_p'] = energy_tests['welch_energy']['p_value']
    results['energy_welch_d'] = energy_tests['welch_energy']['cohens_d']
    
    # Mann-Whitney U energy
    results['energy_mannwhitney_stat'] = energy_tests['mann_whitney_energy']['statistic']
    results['energy_mannwhitney_p'] = energy_tests['mann_whitney_energy']['p_value']
    results['energy_mannwhitney_r'] = energy_tests['mann_whitney_energy']['rank_biserial_r']
    
    # =========================================================================
    # TOP PERCENTILE ANALYSIS
    # =========================================================================
    for pct in [90, 95, 99]:
        threshold = np.percentile(gradcam, pct)
        top_mask = gradcam >= threshold
        
        # Energy from top activations
        energy_top = np.sum(gradcam[top_mask] ** 2)
        energy_top_inside = np.sum(gradcam[top_mask & mask_binary] ** 2)
        
        results[f'top{100-pct}pct_threshold'] = threshold
        results[f'top{100-pct}pct_energy_prop_total'] = energy_top / energy_total if energy_total > 0 else 0
        results[f'top{100-pct}pct_energy_inside_prop'] = energy_top_inside / energy_top if energy_top > 0 else 0
        results[f'top{100-pct}pct_count_inside_prop'] = (
            np.sum(top_mask & mask_binary) / np.sum(top_mask) if np.sum(top_mask) > 0 else 0
        )
    
    # =========================================================================
    # SAMPLE SIZES
    # =========================================================================
    results['n_pixels_inside'] = len(datos_inside)
    results['n_pixels_outside'] = len(datos_outside)
    results['n_pixels_total'] = len(datos_inside) + len(datos_outside)
    results['mask_area_proportion'] = len(datos_inside) / results['n_pixels_total']
    
    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    if save_plots:
        save_complete_analysis_plot(
            gradcam=gradcam,
            mask=mask_binary,
            datos_inside=datos_inside,
            datos_outside=datos_outside,
            results=results,
            image_name=image_name,
            path_out=path_out
        )
    
    return results


def save_complete_analysis_plot(
    gradcam: np.ndarray,
    mask: np.ndarray,
    datos_inside: np.ndarray,
    datos_outside: np.ndarray,
    results: Dict[str, Any],
    image_name: str,
    path_out: str
) -> None:
    """Saves a complete visualization with linear and energy analysis."""
    
    os.makedirs(f'{path_out}/Complete_Analysis', exist_ok=True)
    
    fig = plt.figure(figsize=(24, 12))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1, 1], hspace=0.3, wspace=0.3)
    
    # Row 1: Images
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(mask, cmap='gray')
    ax1.set_title('Segmentation', fontsize=11, fontweight='bold')
    ax1.axis('off')
    
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(gradcam, cmap='jet', vmin=0, vmax=gradcam.max())
    ax2.set_title('GradCAM', fontsize=11, fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    
    ax3 = fig.add_subplot(gs[0, 2])
    energy_map = gradcam ** 2
    im3 = ax3.imshow(energy_map, cmap='hot', vmin=0, vmax=energy_map.max())
    ax3.set_title('Energy (GradCAM²)', fontsize=11, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046)
    
    ax4 = fig.add_subplot(gs[0, 3])
    overlay = gradcam * mask
    im4 = ax4.imshow(overlay, cmap='jet', vmin=0, vmax=gradcam.max())
    ax4.set_title('GradCAM × mask', fontsize=11, fontweight='bold')
    ax4.axis('off')
    plt.colorbar(im4, ax=ax4, fraction=0.046)
    
    # Row 2: Distributions and statistics
    ax5 = fig.add_subplot(gs[1, 0])
    sns.kdeplot(datos_inside, fill=True, label='Inside', color='#2ecc71', ax=ax5)
    sns.kdeplot(datos_outside, fill=True, label='Outside', color='#e74c3c', ax=ax5)
    ax5.set_xlabel('Intensity')
    ax5.set_ylabel('Density')
    ax5.set_title('Linear distribution', fontsize=11, fontweight='bold')
    ax5.legend()
    
    ax6 = fig.add_subplot(gs[1, 1])
    sns.kdeplot(datos_inside**2, fill=True, label='Inside', color='#27ae60', ax=ax6)
    sns.kdeplot(datos_outside**2, fill=True, label='Outside', color='#c0392b', ax=ax6)
    ax6.set_xlabel('Energy (I²)')
    ax6.set_ylabel('Density')
    ax6.set_title('Energy distribution', fontsize=11, fontweight='bold')
    ax6.legend()
    
    # Metric comparison (bars)
    ax7 = fig.add_subplot(gs[1, 2])
    metrics = ['Linear', 'Energy', 'Top 10%\nEnergy', 'Top 5%\nEnergy']
    values = [
        results['proportion_linear'],
        results['proportion_energy'],
        results['top10pct_energy_inside_prop'],
        results['top5pct_energy_inside_prop']
    ]
    colors = ['#3498db', '#e74c3c', '#f39c12', '#9b59b6']
    bars = ax7.bar(metrics, values, color=colors, edgecolor='black', linewidth=1.2)
    ax7.set_ylabel('Proportion inside mask')
    ax7.set_title('Metric comparison', fontsize=11, fontweight='bold')
    ax7.set_ylim(0, 1)
    ax7.axhline(y=results['mask_area_proportion'], color='gray', linestyle='--', 
                label=f'Mask area = {results["mask_area_proportion"]:.3f}')
    ax7.legend(loc='upper right')
    
    # Add values above bars
    for bar, val in zip(bars, values):
        ax7.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Statistics panel
    ax8 = fig.add_subplot(gs[1, 3])
    ax8.axis('off')
    
    stats_text = f"""
{'═' * 40}
           STATISTICAL SUMMARY
{'═' * 40}

PROPORTIONS
  Linear:    {results['proportion_linear']:.4f}
  Energy:    {results['proportion_energy']:.4f}
  Δ(E-L):    {results['proportion_energy'] - results['proportion_linear']:+.4f}

ENERGY DENSITY RATIO
  Inside/Outside: {results['energy_density_ratio']:.2f}×

LINEAR TESTS (Welch)
  t = {results['linear_welch_t_test_stat']:.2f}
  p = {results['linear_welch_t_test_p']:.2e}
  d = {results['linear_welch_t_test_d']:.3f}

ENERGY TESTS (Welch)
  t = {results['energy_welch_stat']:.2f}
  p = {results['energy_welch_p']:.2e}
  d = {results['energy_welch_d']:.3f}

TOP ACTIVATIONS (energy)
  Top 10%: {results['top10pct_energy_inside_prop']:.4f} inside
  Top  5%: {results['top5pct_energy_inside_prop']:.4f} inside
  Top  1%: {results['top1pct_energy_inside_prop']:.4f} inside

SAMPLE SIZES
  n_inside:  {results['n_pixels_inside']:,}
  n_outside: {results['n_pixels_outside']:,}
{'═' * 40}
"""
    
    ax8.text(0.05, 0.95, stats_text, transform=ax8.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    plt.suptitle(f'Full GradCAM analysis: {image_name}', fontsize=14, fontweight='bold')
    
    plt.savefig(f'{path_out}/Complete_Analysis/{image_name}', dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """Main pipeline with energy-based analysis."""
    
    # Configuration via environment variables
    experiment_dir = os.getenv("EXPERIMENT_DIR")
    if not experiment_dir:
        raise ValueError("Set EXPERIMENT_DIR to the experiment output directory.")
    gradcam_masks_dir = os.path.join(experiment_dir, "XAI", "GradCAM", "Masks")

    data_dir = os.getenv("DATA_DIR", "data").strip()
    path_out = os.path.join(data_dir, "crops_subset", "processing_masks")
    
    # Create output directories
    for subdir in ['Complete_Analysis', 'Statistical_Summary']:
        os.makedirs(f'{path_out}/{subdir}', exist_ok=True)
    
    mask_filenames = os.listdir(gradcam_masks_dir)
    all_results = []
    
    segmentation_masks_root = os.getenv("SEGMENTATION_MASKS_ROOT_DIR")
    if not segmentation_masks_root:
        raise ValueError("Set SEGMENTATION_MASKS_ROOT_DIR to the directory containing segmentation mask folders.")

    group_folders = [d for d in os.listdir(segmentation_masks_root) if os.path.isdir(os.path.join(segmentation_masks_root, d))]
    group_folders = sorted(group_folders)

    print(f"Processing {len(mask_filenames)} masks with energy analysis...")
    print("=" * 60)
    
    for mask_index, mask_filename in enumerate(mask_filenames):
        for group_name in group_folders:
            group_path = os.path.join(segmentation_masks_root, group_name)
            case_name = mask_filename.replace('_mask.png', '')
            
            if os.path.exists(group_path) and case_name in os.listdir(group_path):
                print(f"[{mask_index + 1}/{len(mask_filenames)}] {mask_filename}")
                
                # Load data
                segmentation = np.load(
                    os.path.join(group_path, case_name, 'Full_Segmentation.npy'),
                    allow_pickle=True
                )
                if segmentation.max() not in [0, 1]:
                    segmentation = segmentation / np.float32(segmentation.max())
                
                gradcam = plt.imread(os.path.join(gradcam_masks_dir, mask_filename))
                if gradcam.max() > 1:
                    gradcam = gradcam / np.float32(255)
                
                # Process
                results = process_image_complete(
                    gradcam=gradcam,
                    segmentation=segmentation,
                    image_name=mask_filename.replace('_mask', ''),
                    path_out=path_out,
                    save_plots=True
                )
                
                if results:
                    all_results.append(results)
                break
    
    # Create DataFrame
    df = pd.DataFrame(all_results)
    
    # Apply multiple-comparisons corrections
    print("\nApplying corrections...")
    
    # List of p-value columns to correct
    p_value_columns = [
        'linear_z_test_p',
        'linear_welch_t_test_p', 
        'linear_mann_whitney_p',
        'energy_ztest_p',
        'energy_welch_p',
        'energy_mannwhitney_p'
    ]
    
    from statistical_tests import apply_bonferroni_correction, apply_fdr_correction
    
    for col in p_value_columns:
        if col in df.columns:
            p_vals = df[col].values
            bonf_p, bonf_sig = apply_bonferroni_correction(p_vals)
            fdr_p, fdr_sig = apply_fdr_correction(p_vals)
            
            df[f'{col}_bonferroni'] = bonf_p
            df[f'{col}_bonf_sig'] = bonf_sig
            df[f'{col}_fdr'] = fdr_p
            df[f'{col}_fdr_sig'] = fdr_sig
    
    # Save results
    df.to_csv(f'{path_out}/Statistical_Summary/complete_results_with_energy.csv', index=False)
    
    # Generate report
    generate_energy_report(df, path_out)
    
    print(f"\nCompleted! Results saved to {path_out}/Statistical_Summary/")
    return df


def generate_energy_report(df: pd.DataFrame, path_out: str) -> None:
    """Generates a report comparing linear and energy-based metrics."""
    
    report_path = f'{path_out}/Statistical_Summary/energy_analysis_report.txt'
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("ENERGY-BASED ANALYSIS REPORT: GradCAM vs. segmentation\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"Total images: {len(df)}\n\n")
        
        f.write("PROPORTION COMPARISON: LINEAR vs ENERGY\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'Metric':<25} {'Mean':>10} {'Median':>10} {'Std':>10}\n")
        f.write("-" * 50 + "\n")
        
        for col, label in [('proportion_linear', 'Linear'),
                           ('proportion_energy', 'Energy'),
                           ('top10pct_energy_inside_prop', 'Top 10% energy'),
                           ('top5pct_energy_inside_prop', 'Top 5% energy'),
                           ('top1pct_energy_inside_prop', 'Top 1% energy')]:
            if col in df.columns:
                f.write(f"{label:<25} {df[col].mean():>10.4f} {df[col].median():>10.4f} {df[col].std():>10.4f}\n")
        
        f.write("\n\nENERGY DENSITY RATIO (inside/outside)\n")
        f.write("-" * 50 + "\n")
        ratio = df['energy_density_ratio']
        ratio_finite = ratio[np.isfinite(ratio)]
        f.write(f"Mean:    {ratio_finite.mean():.2f}×\n")
        f.write(f"Median:  {ratio_finite.median():.2f}×\n")
        f.write(f"Maximum: {ratio_finite.max():.2f}×\n")
        f.write(f"Images with ratio > 1: {(ratio_finite > 1).sum()}/{len(ratio_finite)} ({100*(ratio_finite > 1).mean():.1f}%)\n")
        
        f.write("\n\nEFFECT SIZE COMPARISON\n")
        f.write("-" * 50 + "\n")
        f.write(f"Cohen's d (linear):  Mean={df['linear_welch_t_test_d'].abs().mean():.3f}, "
                f"Median={df['linear_welch_t_test_d'].abs().median():.3f}\n")
        f.write(f"Cohen's d (energy):  Mean={df['energy_welch_d'].abs().mean():.3f}, "
                f"Median={df['energy_welch_d'].abs().median():.3f}\n")
        
        # =====================================================================
        # STATISTICAL TEST SUMMARY
        # =====================================================================
        f.write("\n\n" + "=" * 70 + "\n")
        f.write("STATISTICAL TEST SUMMARY\n")
        f.write("=" * 70 + "\n")
        
        alpha = 0.05
        
        # --- LINEAR DOMAIN TESTS ---
        f.write("\n[LINEAR DOMAIN] Tests on raw GradCAM intensities\n")
        f.write("-" * 50 + "\n")
        
        # Z-test linear
        if 'linear_z_test_p' in df.columns:
            z_p = df['linear_z_test_p']
            z_uncorr = (z_p < alpha).sum()
            f.write(f"\nZ-TEST (linear):\n")
            f.write(f"  Uncorrected (α=0.05):  {z_uncorr}/{len(df)} ({100*z_uncorr/len(df):.1f}%)\n")
            if 'linear_z_test_p_bonferroni' in df.columns:
                z_bonf = df['linear_z_test_p_bonf_sig'].sum()
                f.write(f"  Bonferroni:            {z_bonf}/{len(df)} ({100*z_bonf/len(df):.1f}%)\n")
            if 'linear_z_test_p_fdr' in df.columns:
                z_fdr = df['linear_z_test_p_fdr_sig'].sum()
                f.write(f"  FDR (BH):              {z_fdr}/{len(df)} ({100*z_fdr/len(df):.1f}%)\n")
        
        # Welch t-test linear
        if 'linear_welch_t_test_p' in df.columns:
            w_p = df['linear_welch_t_test_p']
            w_uncorr = (w_p < alpha).sum()
            f.write(f"\nWELCH'S T-TEST (linear):\n")
            f.write(f"  Uncorrected (α=0.05):  {w_uncorr}/{len(df)} ({100*w_uncorr/len(df):.1f}%)\n")
            if 'linear_welch_t_test_p_bonferroni' in df.columns:
                w_bonf = df['linear_welch_t_test_p_bonf_sig'].sum()
                f.write(f"  Bonferroni:            {w_bonf}/{len(df)} ({100*w_bonf/len(df):.1f}%)\n")
            if 'linear_welch_t_test_p_fdr' in df.columns:
                w_fdr = df['linear_welch_t_test_p_fdr_sig'].sum()
                f.write(f"  FDR (BH):              {w_fdr}/{len(df)} ({100*w_fdr/len(df):.1f}%)\n")
        
        # Mann-Whitney linear
        if 'linear_mann_whitney_p' in df.columns:
            mw_p = df['linear_mann_whitney_p']
            mw_uncorr = (mw_p < alpha).sum()
            f.write(f"\nMANN–WHITNEY U (linear):\n")
            f.write(f"  Uncorrected (α=0.05):  {mw_uncorr}/{len(df)} ({100*mw_uncorr/len(df):.1f}%)\n")
        
        # --- ENERGY DOMAIN TESTS ---
        f.write("\n\n[ENERGY DOMAIN] Tests on squared GradCAM intensities (x²)\n")
        f.write("-" * 50 + "\n")
        
        # Z-test energy
        if 'energy_ztest_p' in df.columns:
            ez_p = df['energy_ztest_p']
            ez_uncorr = (ez_p < alpha).sum()
            f.write(f"\nZ-TEST (energy):\n")
            f.write(f"  Uncorrected (α=0.05):  {ez_uncorr}/{len(df)} ({100*ez_uncorr/len(df):.1f}%)\n")
            if 'energy_ztest_p_bonferroni' in df.columns:
                ez_bonf = df['energy_ztest_p_bonf_sig'].sum()
                f.write(f"  Bonferroni:            {ez_bonf}/{len(df)} ({100*ez_bonf/len(df):.1f}%)\n")
            if 'energy_ztest_p_fdr' in df.columns:
                ez_fdr = df['energy_ztest_p_fdr_sig'].sum()
                f.write(f"  FDR (BH):              {ez_fdr}/{len(df)} ({100*ez_fdr/len(df):.1f}%)\n")
        
        # Welch t-test energy
        if 'energy_welch_p' in df.columns:
            ew_p = df['energy_welch_p']
            ew_uncorr = (ew_p < alpha).sum()
            f.write(f"\nWELCH'S T-TEST (energy):\n")
            f.write(f"  Uncorrected (α=0.05):  {ew_uncorr}/{len(df)} ({100*ew_uncorr/len(df):.1f}%)\n")
            if 'energy_welch_p_bonferroni' in df.columns:
                ew_bonf = df['energy_welch_p_bonf_sig'].sum()
                f.write(f"  Bonferroni:            {ew_bonf}/{len(df)} ({100*ew_bonf/len(df):.1f}%)\n")
            if 'energy_welch_p_fdr' in df.columns:
                ew_fdr = df['energy_welch_p_fdr_sig'].sum()
                f.write(f"  FDR (BH):              {ew_fdr}/{len(df)} ({100*ew_fdr/len(df):.1f}%)\n")
        
        # Mann-Whitney energy
        if 'energy_mannwhitney_p' in df.columns:
            emw_p = df['energy_mannwhitney_p']
            emw_uncorr = (emw_p < alpha).sum()
            f.write(f"\nMANN–WHITNEY U (energy):\n")
            f.write(f"  Uncorrected (α=0.05):  {emw_uncorr}/{len(df)} ({100*emw_uncorr/len(df):.1f}%)\n")
        
        # --- TEST INTERPRETATION ---
        f.write("\n\n" + "-" * 50 + "\n")
        f.write("STATISTICAL TEST INTERPRETATION\n")
        f.write("-" * 50 + "\n")
        f.write("""
Z-test / Welch's t-test:
  H₀: μ_inside = μ_outside (no difference in means)
  Significant result → distributions have different means
  
Mann–Whitney U:
  H₀: P(X_inside > X_outside) = 0.5 (stochastic equality)
  Non-parametric; robust to non-normal distributions
  Significant result → one distribution tends to have larger values

Multiple-comparisons corrections:
  - Bonferroni: conservative; controls the family-wise error rate (FWER)
    adjusted α = 0.05 / N_tests
  - FDR (Benjamini–Hochberg): less conservative; controls the false discovery rate
    Often appropriate for exploratory analysis

Note: with large n (thousands of pixels), statistical significance is often expected.
Always interpret p-values alongside effect sizes (Cohen's d).
  - |d| < 0.2: negligible
  - 0.2 ≤ |d| < 0.5: small
  - 0.5 ≤ |d| < 0.8: medium
  - |d| ≥ 0.8: large
""")
        
        f.write("\n\nKEY IDEA: ENERGY GAIN vs LINEAR\n")
        f.write("-" * 50 + "\n")
        gain = df['proportion_energy'] - df['proportion_linear']
        f.write(f"Mean gain (energy - linear): {gain.mean():+.4f}\n")
        f.write(f"Images with Energy > Linear: {(gain > 0).sum()}/{len(gain)} ({100*(gain > 0).mean():.1f}%)\n")
        f.write(f"Maximum gain: {gain.max():+.4f}\n")
        
        f.write("\n\n" + "=" * 70 + "\n")
        f.write("INTERPRETATION\n")
        f.write("=" * 70 + "\n")
        f.write("""
Energy-based metrics quadratically emphasize high-intensity activations:
  - E = Σ x² gives 16× more weight to x=0.8 than to x=0.2

If energy proportion > linear proportion:
  → high activations are concentrated inside the mask
  → the model "attends" to the lesion with stronger activations

If energy proportion ≈ linear proportion:
  → activations are distributed more uniformly
  
Energy density ratio > 1:
  → higher intensity per pixel inside vs. outside
  → the model focuses attention within the segmented region

Percentile analysis:
  → shows where the strongest activations are located (top 1–10%)
  → more robust to diffuse low-intensity noise in GradCAM
""")
    
    print(f"Energy report saved to: {report_path}")


if __name__ == "__main__":
    df = main()
