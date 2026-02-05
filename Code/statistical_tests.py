"""
Statistical tests for GradCAM distribution analysis
==================================================

This module implements statistical tests to compare distributions of GradCAM
intensities inside vs. outside segmentation masks.

Implemented tests:
- Z-test (asymptotic, suitable for large n)
- Welch's t-test (robust to unequal variances)
- Mann–Whitney U test (non-parametric, robust to non-normality)
- Cohen's d effect size
- Multiple-comparisons corrections (Bonferroni, Benjamini–Hochberg FDR)
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import Optional, List, Tuple
import warnings


@dataclass
class StatisticalTestResult:
    """Container for statistical test results."""
    test_name: str
    statistic: float
    p_value: float
    effect_size: Optional[float] = None
    effect_size_interpretation: Optional[str] = None
    mean_group1: Optional[float] = None
    mean_group2: Optional[float] = None
    std_group1: Optional[float] = None
    std_group2: Optional[float] = None
    n_group1: Optional[int] = None
    n_group2: Optional[int] = None
    degrees_of_freedom: Optional[float] = None
    
    def to_dict(self) -> dict:
        """Converts the result to a dictionary (useful for DataFrame export)."""
        return {
            'test_name': self.test_name,
            'statistic': self.statistic,
            'p_value': self.p_value,
            'effect_size': self.effect_size,
            'effect_size_interpretation': self.effect_size_interpretation,
            'mean_group1': self.mean_group1,
            'mean_group2': self.mean_group2,
            'std_group1': self.std_group1,
            'std_group2': self.std_group2,
            'n_group1': self.n_group1,
            'n_group2': self.n_group2,
            'degrees_of_freedom': self.degrees_of_freedom
        }


def compute_cohens_d(group1: np.ndarray, group2: np.ndarray) -> Tuple[float, str]:
    """
    Computes Cohen's d effect size for two independent samples.
    
    Uses the pooled standard deviation (original Cohen formulation).
    
    Parameters
    ----------
    group1 : np.ndarray
        First sample (inside the mask)
    group2 : np.ndarray
        Second sample (outside the mask)
    
    Returns
    -------
    d : float
        Cohen's d effect size
    interpretation : str
        Qualitative interpretation (Cohen, 1988)
    
    Notes
    -----
    Cohen's d = (μ₁ - μ₂) / s_pooled
    
    where s_pooled = sqrt(((n₁-1)s₁² + (n₂-1)s₂²) / (n₁ + n₂ - 2))
    
    Interpretation thresholds (Cohen, 1988):
    - |d| < 0.2: negligible
    - 0.2 ≤ |d| < 0.5: small
    - 0.5 ≤ |d| < 0.8: medium
    - |d| ≥ 0.8: large
    """
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    # Edge case: zero variance
    if pooled_std == 0:
        warnings.warn("Pooled standard deviation is zero. Returning d=0.")
        return 0.0, "undefined (zero variance)"
    
    d = (mean1 - mean2) / pooled_std
    
    # Interpretation
    abs_d = abs(d)
    if abs_d < 0.2:
        interpretation = "negligible"
    elif abs_d < 0.5:
        interpretation = "small"
    elif abs_d < 0.8:
        interpretation = "medium"
    else:
        interpretation = "large"
    
    return d, interpretation


def z_test_two_samples(group1: np.ndarray, group2: np.ndarray, 
                        alternative: str = 'two-sided') -> StatisticalTestResult:
    """
    Performs a Z-test for two independent samples.
    
    Assumes large sample sizes (n > 30) where the CLT applies, allowing the use
    of sample variances as approximations to population variances.
    
    Parameters
    ----------
    group1 : np.ndarray
        First sample (inside the mask)
    group2 : np.ndarray
        Second sample (outside the mask)
    alternative : str
        `'two-sided'`, `'less'` or `'greater'`
    
    Returns
    -------
    StatisticalTestResult
        Full results (includes effect size)
    
    Notes
    -----
    Test statistic: z = (x̄₁ - x̄₂) / sqrt(s₁²/n₁ + s₂²/n₂)
    
    Under H₀ (μ₁ = μ₂), z ~ N(0,1) asymptotically.
    
    Note: for small samples, prefer Welch's t-test.
    """
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Standard error of the difference
    se = np.sqrt(var1 / n1 + var2 / n2)
    
    # Z statistic
    if se == 0:
        z = 0.0
        warnings.warn("Standard error is zero. Z statistic is set to 0.")
    else:
        z = (mean1 - mean2) / se
    
    # p-value
    if alternative == 'two-sided':
        p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    elif alternative == 'greater':
        p_value = 1 - stats.norm.cdf(z)
    elif alternative == 'less':
        p_value = stats.norm.cdf(z)
    else:
        raise ValueError(f"Invalid alternative: {alternative}")
    
    # Effect size
    d, d_interp = compute_cohens_d(group1, group2)
    
    return StatisticalTestResult(
        test_name='Z-test (two samples)',
        statistic=z,
        p_value=p_value,
        effect_size=d,
        effect_size_interpretation=d_interp,
        mean_group1=mean1,
        mean_group2=mean2,
        std_group1=np.sqrt(var1),
        std_group2=np.sqrt(var2),
        n_group1=n1,
        n_group2=n2,
        degrees_of_freedom=np.inf  # Z-test assumes infinite degrees of freedom
    )


def welch_t_test(group1: np.ndarray, group2: np.ndarray,
                  alternative: str = 'two-sided') -> StatisticalTestResult:
    """
    Performs Welch's t-test for two independent samples with unequal variances.
    
    More robust than Student's t-test when variances differ. Uses the
    Welch–Satterthwaite approximation for degrees of freedom.
    
    Parameters
    ----------
    group1 : np.ndarray
        First sample (inside the mask)
    group2 : np.ndarray
        Second sample (outside the mask)
    alternative : str
        `'two-sided'`, `'less'` or `'greater'`
    
    Returns
    -------
    StatisticalTestResult
        Full results (includes effect size)
    
    Notes
    -----
    Welch–Satterthwaite degrees of freedom:
    
    df = (s₁²/n₁ + s₂²/n₂)² / [(s₁²/n₁)²/(n₁-1) + (s₂²/n₂)²/(n₂-1)]
    
    This accounts for heteroscedasticity (unequal variances).
    """
    n1, n2 = len(group1), len(group2)
    mean1, mean2 = np.mean(group1), np.mean(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Use SciPy implementation for numerical stability
    t_stat, p_value = stats.ttest_ind(group1, group2, equal_var=False,
                                       alternative=alternative)
    
    # Welch–Satterthwaite degrees of freedom
    numerator = (var1 / n1 + var2 / n2) ** 2
    denominator = (var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1)
    df = numerator / denominator if denominator > 0 else np.inf
    
    # Effect size
    d, d_interp = compute_cohens_d(group1, group2)
    
    return StatisticalTestResult(
        test_name="Welch's t-test",
        statistic=t_stat,
        p_value=p_value,
        effect_size=d,
        effect_size_interpretation=d_interp,
        mean_group1=mean1,
        mean_group2=mean2,
        std_group1=np.sqrt(var1),
        std_group2=np.sqrt(var2),
        n_group1=n1,
        n_group2=n2,
        degrees_of_freedom=df
    )


def mann_whitney_u_test(group1: np.ndarray, group2: np.ndarray,
                         alternative: str = 'two-sided') -> StatisticalTestResult:
    """
    Performs the Mann–Whitney U test (Wilcoxon rank-sum).
    
    Non-parametric test that does not assume normality. It compares whether one
    distribution tends to have larger values than the other.
    
    Parameters
    ----------
    group1 : np.ndarray
        First sample (inside the mask)
    group2 : np.ndarray
        Second sample (outside the mask)
    alternative : str
        `'two-sided'`, `'less'` or `'greater'`
    
    Returns
    -------
    StatisticalTestResult
        Full results (includes rank-biserial correlation as effect size)
    
    Notes
    -----
    H₀: P(X > Y) = 0.5 (distributions are stochastically equal)
    
    Rank-biserial correlation r is used as an effect size:
    r = 1 - 2U / (n₁ × n₂)
    
    Interpretation (similar to correlation):
    - |r| < 0.1: negligible
    - 0.1 ≤ |r| < 0.3: small
    - 0.3 ≤ |r| < 0.5: medium
    - |r| ≥ 0.5: large
    """
    n1, n2 = len(group1), len(group2)
    
    # Run test
    u_stat, p_value = stats.mannwhitneyu(group1, group2, alternative=alternative)
    
    # Rank-biserial correlation as effect size
    # r = 1 - 2U / (n1 * n2)
    r = 1 - (2 * u_stat) / (n1 * n2)
    
    # Interpretation
    abs_r = abs(r)
    if abs_r < 0.1:
        r_interp = "negligible"
    elif abs_r < 0.3:
        r_interp = "small"
    elif abs_r < 0.5:
        r_interp = "medium"
    else:
        r_interp = "large"
    
    return StatisticalTestResult(
        test_name='Mann–Whitney U test',
        statistic=u_stat,
        p_value=p_value,
        effect_size=r,
        effect_size_interpretation=r_interp,
        mean_group1=np.median(group1),  # Use median for non-parametric tests
        mean_group2=np.median(group2),
        std_group1=stats.median_abs_deviation(group1),  # MAD instead of standard deviation
        std_group2=stats.median_abs_deviation(group2),
        n_group1=n1,
        n_group2=n2,
        degrees_of_freedom=None  # Not applicable
    )


def run_all_tests(inside_mask: np.ndarray, outside_mask: np.ndarray,
                   alternative: str = 'two-sided') -> dict:
    """
    Runs all statistical tests on the two distributions.
    
    Parameters
    ----------
    inside_mask : np.ndarray
        GradCAM intensities inside the segmentation mask
    outside_mask : np.ndarray
        GradCAM intensities outside the segmentation mask
    alternative : str
        `'two-sided'`, `'less'` or `'greater'`
    
    Returns
    -------
    dict
        Dictionary with results for all tests
    """
    results = {}
    
    # Validate inputs
    if len(inside_mask) < 2 or len(outside_mask) < 2:
        warnings.warn("Insufficient data for statistical tests (n < 2)")
        return results
    
    # Z-test
    results['z_test'] = z_test_two_samples(inside_mask, outside_mask, alternative)
    
    # Welch's t-test
    results['welch_t_test'] = welch_t_test(inside_mask, outside_mask, alternative)
    
    # Mann–Whitney U test
    results['mann_whitney'] = mann_whitney_u_test(inside_mask, outside_mask, alternative)
    
    return results


def apply_bonferroni_correction(p_values: np.ndarray, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies Bonferroni correction for multiple comparisons.
    
    Controls the family-wise error rate (FWER).
    
    Parameters
    ----------
    p_values : np.ndarray
        Vector of uncorrected p-values
    alpha : float
        Significance level (default 0.05)
    
    Returns
    -------
    corrected_p : np.ndarray
        Corrected p-values (capped at 1.0)
    significant : np.ndarray
        Boolean array indicating significant results
    
    Notes
    -----
    Bonferroni correction: α_adjusted = α / m
    
    Equivalently, multiply each p-value by m (number of tests). This is a
    conservative method that controls P(any type I error) ≤ α.
    """
    m = len(p_values)
    corrected_p = np.minimum(p_values * m, 1.0)
    significant = corrected_p < alpha
    
    return corrected_p, significant


def apply_fdr_correction(p_values: np.ndarray, alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies Benjamini–Hochberg FDR correction for multiple comparisons.
    
    Controls the false discovery rate (expected proportion of false positives
    among rejected hypotheses).
    
    Parameters
    ----------
    p_values : np.ndarray
        Vector of uncorrected p-values
    alpha : float
        Significance level (default 0.05)
    
    Returns
    -------
    corrected_p : np.ndarray
        FDR-adjusted p-values (q-values)
    significant : np.ndarray
        Boolean array indicating significant results
    
    Notes
    -----
    Benjamini–Hochberg procedure:
    1. Sort p-values: p(1) ≤ p(2) ≤ ... ≤ p(m)
    2. Find the largest k such that p(k) ≤ k/m × α
    3. Reject H₀ for all tests with p ≤ p(k)
    
    Less conservative than Bonferroni; often appropriate for exploratory analysis.
    """
    m = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = p_values[sorted_indices]
    
    # Compute adjusted p-values (q-values)
    # q(i) = min(p(i) × m/i, q(i+1)) para i = m-1, m-2, ..., 1
    q_values = np.zeros(m)
    q_values[-1] = sorted_p[-1]
    
    for i in range(m - 2, -1, -1):
        q_values[i] = min(sorted_p[i] * m / (i + 1), q_values[i + 1])
    
    # Cap at 1.0
    q_values = np.minimum(q_values, 1.0)
    
    # Restore original order
    corrected_p = np.zeros(m)
    corrected_p[sorted_indices] = q_values
    
    significant = corrected_p < alpha
    
    return corrected_p, significant


def apply_multiple_comparison_corrections(p_values: np.ndarray, 
                                           alpha: float = 0.05) -> dict:
    """
    Applies both Bonferroni and FDR corrections.
    
    Parameters
    ----------
    p_values : np.ndarray
        Vector of uncorrected p-values
    alpha : float
        Significance level
    
    Returns
    -------
    dict
        Dictionary with correction results
    """
    bonf_p, bonf_sig = apply_bonferroni_correction(p_values, alpha)
    fdr_p, fdr_sig = apply_fdr_correction(p_values, alpha)
    
    return {
        'original_p_values': p_values,
        'bonferroni_corrected_p': bonf_p,
        'bonferroni_significant': bonf_sig,
        'bonferroni_n_significant': np.sum(bonf_sig),
        'fdr_corrected_p': fdr_p,
        'fdr_significant': fdr_sig,
        'fdr_n_significant': np.sum(fdr_sig),
        'alpha': alpha,
        'n_tests': len(p_values)
    }


def print_test_summary(results: dict, image_name: str = "") -> str:
    """
    Generates a formatted summary of statistical test results.
    
    Parameters
    ----------
    results : dict
        Dictionary of `StatisticalTestResult` objects
    image_name : str
        Optional image identifier
    
    Returns
    -------
    str
        Formatted summary text
    """
    lines = []
    lines.append("=" * 70)
    if image_name:
        lines.append(f"Statistical analysis: {image_name}")
    lines.append("=" * 70)
    
    for test_name, result in results.items():
        lines.append(f"\n{result.test_name}")
        lines.append("-" * 40)
        lines.append(f"  Statistic: {result.statistic:.4f}")
        lines.append(f"  p-value: {result.p_value:.2e}")
        lines.append(f"  Effect size: {result.effect_size:.4f} ({result.effect_size_interpretation})")
        lines.append(f"  n₁ (inside): {result.n_group1:,}")
        lines.append(f"  n₂ (outside): {result.n_group2:,}")
        
        if 'mann_whitney' not in test_name:
            lines.append(f"  μ₁ (inside): {result.mean_group1:.4f}")
            lines.append(f"  μ₂ (outside): {result.mean_group2:.4f}")
        else:
            lines.append(f"  Median₁ (inside): {result.mean_group1:.4f}")
            lines.append(f"  Median₂ (outside): {result.mean_group2:.4f}")
    
    return "\n".join(lines)


# =============================================================================
# Example usage and quick test
# =============================================================================
if __name__ == "__main__":
    # Generate synthetic data for testing
    np.random.seed(42)
    
    # Simulate GradCAM inside the mask (higher activation)
    inside = np.random.beta(2, 5, size=10000)  # Skewed distribution
    
    # Simulate GradCAM outside the mask (lower activation)
    outside = np.random.beta(1, 8, size=50000)  # More skewed, lower values
    
    # Run all tests
    results = run_all_tests(inside, outside, alternative='two-sided')
    
    # Print summary
    print(print_test_summary(results, "synthetic_test"))
    
    # Test multiple-comparisons corrections
    fake_p_values = np.array([0.001, 0.01, 0.03, 0.04, 0.05, 0.10, 0.20, 0.50])
    corrections = apply_multiple_comparison_corrections(fake_p_values)
    
    print("\n\nMultiple-comparisons corrections")
    print("=" * 50)
    print(f"Original p-values: {fake_p_values}")
    print(f"Bonferroni corrected: {corrections['bonferroni_corrected_p']}")
    print(f"FDR corrected: {corrections['fdr_corrected_p']}")
    print(f"Significant (Bonferroni): {corrections['bonferroni_n_significant']}/{corrections['n_tests']}")
    print(f"Significant (FDR): {corrections['fdr_n_significant']}/{corrections['n_tests']}")
