"""
Energy-based analysis for GradCAM distributions
===============================================

Extends statistical analysis with energy-based metrics that emphasize
high-intensity activations, which are often more relevant for XAI interpretation.

Energy definition: E = Σ x²

This weighting scheme gives quadratic importance to intensity and can better
reflect the model's "attention" on specific regions.
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import warnings


@dataclass
class EnergyMetrics:
    """Container for energy-based metrics."""
    # Energy values (raw)
    energy_inside: float
    energy_outside: float
    energy_total: float
    
    # Proportions
    proportion_energy_inside: float
    proportion_linear_inside: float  # For comparison
    
    # Energy density (energy per pixel)
    energy_density_inside: float
    energy_density_outside: float
    energy_density_ratio: float  # inside/outside
    
    # Sample sizes
    n_pixels_inside: int
    n_pixels_outside: int
    
    # Normalized metrics
    mean_squared_inside: float  # E[X²] inside
    mean_squared_outside: float  # E[X²] outside
    
    def to_dict(self) -> dict:
        return {
            'energy_inside': self.energy_inside,
            'energy_outside': self.energy_outside,
            'energy_total': self.energy_total,
            'proportion_energy_inside': self.proportion_energy_inside,
            'proportion_linear_inside': self.proportion_linear_inside,
            'energy_density_inside': self.energy_density_inside,
            'energy_density_outside': self.energy_density_outside,
            'energy_density_ratio': self.energy_density_ratio,
            'n_pixels_inside': self.n_pixels_inside,
            'n_pixels_outside': self.n_pixels_outside,
            'mean_squared_inside': self.mean_squared_inside,
            'mean_squared_outside': self.mean_squared_outside
        }


def compute_energy_metrics(
    gradcam: np.ndarray,
    mask: np.ndarray
) -> EnergyMetrics:
    """
    Computes energy-based metrics for GradCAM analysis.
    
    Parameters
    ----------
    gradcam : np.ndarray
        GradCAM heatmap (2D, normalized to [0, 1])
    mask : np.ndarray
        Binary segmentation mask (2D)
    
    Returns
    -------
    EnergyMetrics
        Full energy metrics
    
    Notes
    -----
    Energy E = Σ x² quadratically emphasizes high-intensity activations.
    
    Energy density = E / n normalizes by area, allowing fair comparison across
    regions of different sizes.
    
    The density ratio (inside/outside) indicates how much more "concentrated"
    the model's attention is within the mask.
    """
    # Ensure 2D arrays
    if gradcam.ndim == 3:
        gradcam = gradcam[..., 0]
    if mask.ndim == 3:
        mask = mask[..., 0]
    
    # Binary mask
    mask_binary = mask > 0
    
    # Extract values
    values_inside = gradcam[mask_binary]
    values_outside = gradcam[~mask_binary]
    
    n_inside = len(values_inside)
    n_outside = len(values_outside)
    
    # Energy computation (sum of squares)
    energy_inside = np.sum(values_inside ** 2)
    energy_outside = np.sum(values_outside ** 2)
    energy_total = energy_inside + energy_outside
    
    # Linear sum for comparison
    sum_inside = np.sum(values_inside)
    sum_total = np.sum(gradcam)
    
    # Proportions
    prop_energy = energy_inside / energy_total if energy_total > 0 else 0
    prop_linear = sum_inside / sum_total if sum_total > 0 else 0
    
    # Energy density (energy per pixel)
    density_inside = energy_inside / n_inside if n_inside > 0 else 0
    density_outside = energy_outside / n_outside if n_outside > 0 else 0
    density_ratio = density_inside / density_outside if density_outside > 0 else np.inf
    
    # Mean squared values (E[X²])
    mean_sq_inside = np.mean(values_inside ** 2) if n_inside > 0 else 0
    mean_sq_outside = np.mean(values_outside ** 2) if n_outside > 0 else 0
    
    return EnergyMetrics(
        energy_inside=energy_inside,
        energy_outside=energy_outside,
        energy_total=energy_total,
        proportion_energy_inside=prop_energy,
        proportion_linear_inside=prop_linear,
        energy_density_inside=density_inside,
        energy_density_outside=density_outside,
        energy_density_ratio=density_ratio,
        n_pixels_inside=n_inside,
        n_pixels_outside=n_outside,
        mean_squared_inside=mean_sq_inside,
        mean_squared_outside=mean_sq_outside
    )


def energy_based_statistical_tests(
    values_inside: np.ndarray,
    values_outside: np.ndarray,
    alternative: str = 'two-sided'
) -> Dict[str, dict]:
    """
    Runs statistical tests on squared values (energy domain).
    
    Parameters
    ----------
    values_inside : np.ndarray
        GradCAM intensities inside the mask
    values_outside : np.ndarray
        GradCAM intensities outside the mask
    alternative : str
        `'two-sided'`, `'greater'` or `'less'`
    
    Returns
    -------
    dict
        Results in the energy domain
    """
    # Square values for the energy domain
    energy_inside = values_inside ** 2
    energy_outside = values_outside ** 2
    
    n1, n2 = len(energy_inside), len(energy_outside)
    mean1, mean2 = np.mean(energy_inside), np.mean(energy_outside)
    var1, var2 = np.var(energy_inside, ddof=1), np.var(energy_outside, ddof=1)
    
    results = {}
    
    # Z-test on squared values (energy domain)
    se = np.sqrt(var1 / n1 + var2 / n2)
    if se > 0:
        z_stat = (mean1 - mean2) / se
        if alternative == 'two-sided':
            z_p = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        elif alternative == 'greater':
            z_p = 1 - stats.norm.cdf(z_stat)
        else:
            z_p = stats.norm.cdf(z_stat)
    else:
        z_stat, z_p = 0.0, 1.0
    
    # Cohen's d in the energy domain
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    cohens_d = (mean1 - mean2) / pooled_std if pooled_std > 0 else 0
    
    results['z_test_energy'] = {
        'statistic': z_stat,
        'p_value': z_p,
        'cohens_d': cohens_d,
        'mean_energy_inside': mean1,
        'mean_energy_outside': mean2
    }
    
    # Welch's t-test on squared values
    t_stat, p_value = stats.ttest_ind(
        energy_inside, energy_outside, 
        equal_var=False, alternative=alternative
    )
    
    # Effect size (Cohen's d) in the energy domain
    n1, n2 = len(energy_inside), len(energy_outside)
    mean1, mean2 = np.mean(energy_inside), np.mean(energy_outside)
    var1, var2 = np.var(energy_inside, ddof=1), np.var(energy_outside, ddof=1)
    pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
    cohens_d = (mean1 - mean2) / pooled_std if pooled_std > 0 else 0
    
    results['welch_energy'] = {
        'statistic': t_stat,
        'p_value': p_value,
        'cohens_d': cohens_d,
        'mean_energy_inside': mean1,
        'mean_energy_outside': mean2
    }
    
    # Mann–Whitney U test on squared values (non-parametric)
    u_stat, p_mw = stats.mannwhitneyu(
        energy_inside, energy_outside, alternative=alternative
    )
    r_effect = 1 - (2 * u_stat) / (n1 * n2)
    
    results['mann_whitney_energy'] = {
        'statistic': u_stat,
        'p_value': p_mw,
        'rank_biserial_r': r_effect,
        'median_energy_inside': np.median(energy_inside),
        'median_energy_outside': np.median(energy_outside)
    }
    
    # Levene test for equality of variances in the energy domain
    # Relevant because high within-mask variance may indicate heterogeneous attention patterns
    levene_stat, levene_p = stats.levene(energy_inside, energy_outside)
    results['levene_energy_variance'] = {
        'statistic': levene_stat,
        'p_value': levene_p,
        'var_inside': var1,
        'var_outside': var2,
        'var_ratio': var1 / var2 if var2 > 0 else np.inf
    }
    
    return results


def compute_percentile_energy(
    gradcam: np.ndarray,
    mask: np.ndarray,
    percentile: float = 90
) -> Dict[str, float]:
    """
    Computes the energy contribution from the top percentile activations.
    
    Answers: "What fraction of total energy comes from the top X% activations,
    and where are those activations located?"
    
    Parameters
    ----------
    gradcam : np.ndarray
        GradCAM heatmap
    mask : np.ndarray
        Binary segmentation mask
    percentile : float
        Percentile threshold (e.g., 90 for the top 10%)
    
    Returns
    -------
    dict
        Percentile-based energy metrics
    """
    if gradcam.ndim == 3:
        gradcam = gradcam[..., 0]
    if mask.ndim == 3:
        mask = mask[..., 0]
    
    mask_binary = mask > 0
    
    # Threshold for the top percentile
    threshold = np.percentile(gradcam, percentile)
    top_mask = gradcam >= threshold
    
    # Energy of top activations
    top_values = gradcam[top_mask]
    energy_top = np.sum(top_values ** 2)
    energy_total = np.sum(gradcam ** 2)
    
    # How much of that top energy lies within the mask?
    top_inside_mask = top_mask & mask_binary
    energy_top_inside = np.sum(gradcam[top_inside_mask] ** 2)
    
    # Counts
    n_top = np.sum(top_mask)
    n_top_inside = np.sum(top_inside_mask)
    
    return {
        f'energy_top_{100-percentile:.0f}pct': energy_top,
        f'energy_top_{100-percentile:.0f}pct_proportion': energy_top / energy_total if energy_total > 0 else 0,
        f'top_{100-percentile:.0f}pct_inside_mask_energy_prop': energy_top_inside / energy_top if energy_top > 0 else 0,
        f'top_{100-percentile:.0f}pct_inside_mask_count_prop': n_top_inside / n_top if n_top > 0 else 0,
        f'threshold_p{percentile:.0f}': threshold
    }


def comprehensive_energy_analysis(
    gradcam: np.ndarray,
    mask: np.ndarray,
    alternative: str = 'two-sided'
) -> Dict[str, any]:
    """
    Runs a comprehensive energy-based analysis.
    
    Parameters
    ----------
    gradcam : np.ndarray
        GradCAM heatmap
    mask : np.ndarray
        Segmentation mask
    alternative : str
        Alternative hypothesis for the tests
    
    Returns
    -------
    dict
        Complete analysis results
    """
    # Ensure correct dimensions
    if gradcam.ndim == 3:
        gradcam = gradcam[..., 0]
    if mask.ndim == 3:
        mask = mask[..., 0]
    
    mask_binary = mask > 0
    values_inside = gradcam[mask_binary]
    values_outside = gradcam[~mask_binary]
    
    results = {}
    
    # Basic energy metrics
    energy_metrics = compute_energy_metrics(gradcam, mask)
    results.update(energy_metrics.to_dict())
    
    # Statistical tests in the energy domain
    stat_tests = energy_based_statistical_tests(
        values_inside, values_outside, alternative
    )
    
    for test_name, test_results in stat_tests.items():
        for metric_name, value in test_results.items():
            results[f'{test_name}_{metric_name}'] = value
    
    # Percentile analysis (top 10%, 5%, 1%)
    for pct in [90, 95, 99]:
        pct_results = compute_percentile_energy(gradcam, mask, pct)
        results.update(pct_results)
    
    return results


# =============================================================================
# Visualization helpers
# =============================================================================

def plot_energy_comparison(
    gradcam: np.ndarray,
    mask: np.ndarray,
    image_name: str = "",
    save_path: Optional[str] = None
) -> None:
    """
    Creates a visualization comparing linear vs. energy-based analysis.
    """
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    
    if gradcam.ndim == 3:
        gradcam = gradcam[..., 0]
    if mask.ndim == 3:
        mask = mask[..., 0]
    
    mask_binary = mask > 0
    
    # Compute metrics
    metrics = compute_energy_metrics(gradcam, mask)
    
    # Create figure
    fig = plt.figure(figsize=(20, 10))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1, 1])
    
    # Row 1: Images
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(mask_binary, cmap='gray')
    ax1.set_title('Segmentation mask', fontweight='bold')
    ax1.axis('off')
    
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(gradcam, cmap='jet', vmin=0, vmax=1)
    ax2.set_title('GradCAM (linear)', fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    
    ax3 = fig.add_subplot(gs[0, 2])
    energy_map = gradcam ** 2
    im3 = ax3.imshow(energy_map, cmap='hot', vmin=0, vmax=1)
    ax3.set_title('GradCAM² (energy)', fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046)
    
    ax4 = fig.add_subplot(gs[0, 3])
    overlay = np.zeros((*gradcam.shape, 3))
    overlay[..., 0] = energy_map  # Red channel = energy
    overlay[..., 1] = mask_binary * 0.3  # Green channel = mask outline
    ax4.imshow(overlay)
    ax4.set_title('Energy + mask overlay', fontweight='bold')
    ax4.axis('off')
    
    # Row 2: Distributions and metrics
    values_inside = gradcam[mask_binary]
    values_outside = gradcam[~mask_binary]
    
    ax5 = fig.add_subplot(gs[1, 0:2])
    ax5.hist(values_inside, bins=50, alpha=0.6, label='Inside (linear)', 
             color='#2ecc71', density=True)
    ax5.hist(values_outside, bins=50, alpha=0.6, label='Outside (linear)', 
             color='#e74c3c', density=True)
    ax5.set_xlabel('GradCAM intensity')
    ax5.set_ylabel('Density')
    ax5.set_title('Intensity distribution (linear)', fontweight='bold')
    ax5.legend()
    
    ax6 = fig.add_subplot(gs[1, 2:4])
    ax6.hist(values_inside**2, bins=50, alpha=0.6, label='Inside (energy)', 
             color='#27ae60', density=True)
    ax6.hist(values_outside**2, bins=50, alpha=0.6, label='Outside (energy)', 
             color='#c0392b', density=True)
    ax6.set_xlabel('GradCAM² (energy)')
    ax6.set_ylabel('Density')
    ax6.set_title('Energy distribution', fontweight='bold')
    ax6.legend()
    
    # Add metrics textbox
    textstr = (
        f"Inside proportion (linear): {metrics.proportion_linear_inside:.4f}\n"
        f"Inside proportion (energy): {metrics.proportion_energy_inside:.4f}\n"
        f"Energy density ratio: {metrics.energy_density_ratio:.2f}×\n"
        f"n_inside: {metrics.n_pixels_inside:,}\n"
        f"n_outside: {metrics.n_pixels_outside:,}"
    )
    fig.text(0.02, 0.02, textstr, fontsize=10, verticalalignment='bottom',
             fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.suptitle(f'Linear vs. energy analysis: {image_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


# =============================================================================
# Quick test
# =============================================================================
if __name__ == "__main__":
    np.random.seed(42)
    
    # Create synthetic data
    gradcam = np.random.beta(1, 5, size=(224, 224)).astype(np.float32)
    # Add a "hot spot" inside the "lesion"
    mask = np.zeros((224, 224), dtype=np.float32)
    mask[80:150, 80:150] = 1.0
    gradcam[100:130, 100:130] += 0.4  # Hot spot
    gradcam = np.clip(gradcam, 0, 1)
    
    # Run analysis
    results = comprehensive_energy_analysis(gradcam, mask)
    
    print("Energy analysis results")
    print("=" * 50)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")
