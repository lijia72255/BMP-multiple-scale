"""
Implementation of Fisher ordered clustering.
Used to cluster 12 months in order while preserving month continuity.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import silhouette_score
from scipy import stats
from scipy.stats import f_oneway
import math
import warnings
warnings.filterwarnings('ignore')


class FisherOrderedClustering:
    """
    Fisher ordered clustering class.
    Implements ordered clustering using dynamic programming.
    """
    
    def __init__(self, n_clusters: int = 3):
        """
        Initialize Fisher ordered clustering.
        
        Parameters:
        -----------
        n_clusters : int
            Number of clusters, default is 3.
        """
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        self.labels_ = None
        self.breakpoints_ = None  # Breakpoint positions
        
    def _calculate_within_cluster_variance(self, data: np.ndarray, start: int, end: int) -> float:
        """
        Calculate within-cluster variance for an interval.
        
        Parameters:
        -----------
        data : np.ndarray
            Data matrix of shape (n_samples, n_features).
        start : int
            Starting index of the interval (inclusive).
        end : int
            Ending index of the interval (inclusive).
            
        Returns:
        --------
        float
            Within-cluster variance (sum of squared errors).
        """
        if start > end:
            return float('inf')
        
        cluster_data = data[start:end+1]
        if len(cluster_data) == 0:
            return float('inf')
        
        # Calculate cluster centroid (mean)
        centroid = np.mean(cluster_data, axis=0)
        
        # Calculate sum of squared errors (SSE)
        sse = np.sum((cluster_data - centroid) ** 2)
        
        return sse
    
    def fit(self, X: np.ndarray) -> 'FisherOrderedClustering':
        """
        Fit the Fisher ordered clustering model.
        
        Parameters:
        -----------
        X : np.ndarray
            Input data of shape (n_samples, n_features).
            The data must be ordered.
        
        Returns:
        --------
        self
        """
        n_samples = X.shape[0]
        
        # Standardize data
        X_scaled = self.scaler.fit_transform(X)
        
        # Dynamic programming: minimum variance for the first i elements in k clusters
        dp = np.full((self.n_clusters + 1, n_samples + 1), float('inf'))
        dp[0][0] = 0  # Zero variance for zero elements in zero clusters
        
        # Record the start of the last cluster for the first i elements in k clusters
        breakpoint = np.zeros((self.n_clusters + 1, n_samples + 1), dtype=int)
        
        # Precompute interval variances
        variance_cache = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(i, n_samples):
                variance_cache[i, j] = self._calculate_within_cluster_variance(X_scaled, i, j)
        
        # Solve by dynamic programming
        for k in range(1, self.n_clusters + 1):
            for i in range(k, n_samples + 1):  # At least k elements are needed for k clusters
                # Try all possible breakpoints
                for j in range(k-1, i):
                    # dp[k-1][j] + variance(j, i-1)
                    cost = dp[k-1][j] + variance_cache[j][i-1]
                    if cost < dp[k][i]:
                        dp[k][i] = cost
                        breakpoint[k][i] = j
        
        # Backtrack to find optimal breakpoints
        self.breakpoints_ = []
        i = n_samples
        for k in range(self.n_clusters, 0, -1):
            bp = breakpoint[k][i]
            self.breakpoints_.insert(0, bp)
            i = bp
        
        # Generate labels
        self.labels_ = np.zeros(n_samples, dtype=int)
        for k in range(self.n_clusters):
            start = self.breakpoints_[k]
            end = self.breakpoints_[k+1] if k < self.n_clusters - 1 else n_samples
            self.labels_[start:end] = k
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict labels (for ordered clustering, return the labels from training).
        
        Parameters:
        -----------
        X : np.ndarray
            Input data
            
        Returns:
        --------
        np.ndarray
            Cluster labels
        """
        if self.labels_ is None:
            raise ValueError("The model is not trained yet. Call fit() first.")
        return self.labels_


def load_data_from_csv(csv_file: str, 
                       year_col: str = 'YEAR',
                       month_col: str = 'MON',
                       flow_col: str = 'FLOW_OUTcms',
                       load_col: str = 'TOT_Pkg') -> Tuple[np.ndarray, np.ndarray]:
    """
    Read the CSV file and convert data to a 13-year by 12-month array.
    
    Parameters:
    -----------
    csv_file : str
        CSV file path
    year_col : str
        Year column name, default is 'YEAR'
    month_col : str
        Month column name, default is 'MON'
    flow_col : str
        Flow column name, default is 'FLOW_OUTcms'
    load_col : str
        Load column name, default is 'TOT_Pkg'
    
    Returns:
    --------
    Tuple[np.ndarray, np.ndarray]
        (flow_data, load_data) with shape (13, 12)
    """
    # Read CSV file
    df = pd.read_csv(csv_file)
    
    # Get unique years and months
    years = sorted(df[year_col].unique())
    months = sorted(df[month_col].unique())
    
    # Ensure months are 1-12
    if not all(m in range(1, 13) for m in months):
        raise ValueError(f"Month values are invalid. Expected 1-12, found: {months}")
    
    # Initialize arrays
    n_years = len(years)
    flow_data = np.zeros((n_years, 12))
    load_data = np.zeros((n_years, 12))
    
    # Fill data
    for i, year in enumerate(years):
        for month in range(1, 13):
            mask = (df[year_col] == year) & (df[month_col] == month)
            if mask.sum() > 0:
                flow_data[i, month-1] = df.loc[mask, flow_col].values[0]
                load_data[i, month-1] = df.loc[mask, load_col].values[0]
            else:
                print(f"Warning: missing data for {year} year, month {month}")
    
    print(f"Data loaded successfully: {n_years} years × 12 months")
    print(f"Year range: {min(years)} - {max(years)}")
    
    return flow_data, load_data


def extract_monthly_features(flow_data: np.ndarray, load_data: np.ndarray) -> np.ndarray:
    """
    Extract monthly features from 13 years of monthly data.
    
    Parameters:
    -----------
    flow_data : np.ndarray
        Flow data with shape (13, 12) or (13*12,).
        Represents 13 years × 12 months of data.
    load_data : np.ndarray
        Load data with shape (13, 12) or (13*12,).
        Represents 13 years × 12 months of data.
    
    Returns:
    --------
    np.ndarray
        Feature matrix with shape (12, 3).
        Each row corresponds to a month: [flow mean, load mean, flow CV].
    """
    # Ensure data is two-dimensional
    if flow_data.ndim == 1:
        flow_data = flow_data.reshape(13, 12)
    if load_data.ndim == 1:
        load_data = load_data.reshape(13, 12)
    
    features = []
    
    for month in range(12):  # months 1-12
        # Extract data for this month over 13 years
        month_flow = flow_data[:, month]
        month_load = load_data[:, month]
        
        # Flow mean
        flow_mean = np.mean(month_flow)
        
        # Load mean
        load_mean = np.mean(month_load)
        
        # Flow coefficient of variation
        flow_std = np.std(month_flow, ddof=1)  # sample standard deviation
        flow_cv = flow_std / flow_mean if flow_mean != 0 else 0
        
        features.append([flow_mean, load_mean, flow_cv])
    
    return np.array(features)


def perform_anova_analysis(features: np.ndarray, labels: np.ndarray,
                           feature_names: List[str] = None) -> pd.DataFrame:
    """
    Perform ANOVA analysis on clustering results to test whether feature means differ across clusters.
    
    Parameters:
    -----------
    features : np.ndarray
        Feature data of shape (n_samples, n_features).
    labels : np.ndarray
        Cluster labels of shape (n_samples,).
    feature_names : List[str]
        List of feature names, default is ['Flow Mean', 'Load Mean', 'Flow CV'].
    
    Returns:
    --------
    pd.DataFrame
        ANOVA table containing statistics for each feature.
    """
    if feature_names is None:
        feature_names = ['Flow Mean', 'Load Mean', 'Flow CV']
    
    n_features = features.shape[1]
    n_clusters = len(np.unique(labels))
    n_samples = len(labels)
    
    anova_results = []
    
    for i in range(n_features):
        feature_data = features[:, i]
        feature_name = feature_names[i] if i < len(feature_names) else f'Feature {i+1}'
        
        # Group data by cluster
        groups = [feature_data[labels == k] for k in range(n_clusters)]
        
        # Perform ANOVA using scipy f_oneway
        f_stat, p_value = f_oneway(*groups)
        
        # Calculate ANOVA statistics
        # Grand mean
        grand_mean = np.mean(feature_data)
        
        # Between-group sum of squares (SS Between)
        ss_between = 0
        for k in range(n_clusters):
            group_data = groups[k]
            n_k = len(group_data)
            if n_k > 0:
                group_mean = np.mean(group_data)
                ss_between += n_k * (group_mean - grand_mean) ** 2
        
        # Within-group sum of squares (SS Within)
        ss_within = 0
        for k in range(n_clusters):
            group_data = groups[k]
            if len(group_data) > 0:
                group_mean = np.mean(group_data)
                ss_within += np.sum((group_data - group_mean) ** 2)
        
        # Total sum of squares (SS Total)
        ss_total = ss_between + ss_within
        
        # Degrees of freedom
        df_between = n_clusters - 1
        df_within = n_samples - n_clusters
        df_total = n_samples - 1
        
        # Mean square (Mean Square)
        ms_between = ss_between / df_between if df_between > 0 else 0
        ms_within = ss_within / df_within if df_within > 0 else 0
        
        # F statistic
        f_statistic = ms_between / ms_within if ms_within > 0 else 0
        
        # Significance indicators
        if p_value < 0.001:
            sig = '***'
        elif p_value < 0.01:
            sig = '**'
        elif p_value < 0.05:
            sig = '*'
        else:
            sig = 'ns'
        
        anova_results.append({
            'Feature': feature_name,
            'SS_Between': ss_between,
            'SS_Within': ss_within,
            'SS_Total': ss_total,
            'df_Between': df_between,
            'df_Within': df_within,
            'df_Total': df_total,
            'MS_Between': ms_between,
            'MS_Within': ms_within,
            'F_Statistic': f_statistic,
            'P_Value': p_value,
            'Significance': sig
        })
    
    anova_df = pd.DataFrame(anova_results)
    return anova_df


def print_anova_table(anova_df: pd.DataFrame) -> None:
    """
    Print a formatted ANOVA table.
    
    Parameters:
    -----------
    anova_df : pd.DataFrame
        ANOVA analysis result dataframe.
    """
    print("\n" + "="*100)
    print("ANOVA Table for Clustering Validation")
    print("="*100)
    print("\nTest whether feature means differ across clusters")
    print("Significance codes: *** p<0.001, ** p<0.01, * p<0.05, ns: not significant\n")
    
    for idx, row in anova_df.iterrows():
        print(f"\nFeature: {row['Feature']}")
        print("-" * 80)
        print(f"{'Source':<15} {'SS':<15} {'df':<10} {'MS':<15} {'F':<12} {'P-Value':<12} {'Sig.':<8}")
        print("-" * 80)
        print(f"{'Between':<15} {row['SS_Between']:<15.4f} {int(row['df_Between']):<10} "
              f"{row['MS_Between']:<15.4f} {row['F_Statistic']:<12.4f} "
              f"{row['P_Value']:<12.4f} {row['Significance']:<8}")
        print(f"{'Within':<15} {row['SS_Within']:<15.4f} {int(row['df_Within']):<10} "
              f"{row['MS_Within']:<15.4f}")
        print(f"{'Total':<15} {row['SS_Total']:<15.4f} {int(row['df_Total']):<10}")
        print("-" * 80)
        
        # Interpret results
        if row['P_Value'] < 0.05:
            print(f"✓ Significant difference detected for feature '{row['Feature']}' across clusters (p={row['P_Value']:.4f})")
        else:
            print(f"✗ No significant difference detected for feature '{row['Feature']}' across clusters (p={row['P_Value']:.4f})")
    
    print("\n" + "="*100)


def calculate_clustering_metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    """
    Calculate clustering evaluation metrics
    
    Parameters:
    -----------
    X : np.ndarray
        Standardized feature data
    labels : np.ndarray
        Cluster labels
    
    Returns:
    --------
    dict
        Dictionary of evaluation metrics
    """
    metrics = {}
    
    # Silhouette score
    if len(np.unique(labels)) > 1:
        metrics['silhouette_score'] = silhouette_score(X, labels)
    else:
        metrics['silhouette_score'] = -1
    
    # Within-cluster sum of squares (SSE)
    n_clusters = len(np.unique(labels))
    within_cluster_ss = 0
    for k in range(n_clusters):
        cluster_data = X[labels == k]
        if len(cluster_data) > 0:
            centroid = np.mean(cluster_data, axis=0)
            within_cluster_ss += np.sum((cluster_data - centroid) ** 2)
    metrics['within_cluster_ss'] = within_cluster_ss
    
    # Between-cluster centroid distances
    centroids = []
    for k in range(n_clusters):
        cluster_data = X[labels == k]
        if len(cluster_data) > 0:
            centroids.append(np.mean(cluster_data, axis=0))
    
    between_cluster_dist = 0
    for i in range(len(centroids)):
        for j in range(i+1, len(centroids)):
            between_cluster_dist += np.linalg.norm(centroids[i] - centroids[j])
    
    n_pairs = n_clusters * (n_clusters - 1) / 2
    metrics['avg_between_cluster_dist'] = between_cluster_dist / n_pairs if n_pairs > 0 else 0
    
    # Number of samples per cluster
    metrics['cluster_sizes'] = {k: np.sum(labels == k) for k in range(n_clusters)}
    
    return metrics




def export_plot_data_to_excel(flow_data: np.ndarray, load_data: np.ndarray,
                              features: np.ndarray, labels: np.ndarray,
                              monthly_flow_mean: np.ndarray, monthly_load_mean: np.ndarray,
                              flow_normalized: np.ndarray, load_normalized: np.ndarray,
                              cv_normalized: np.ndarray, # added parameter
                              concentration: np.ndarray, n_clusters: int,
                              cluster_names: List[str], anova_df: pd.DataFrame = None,
                              start_year: int = 2009) -> None:
    """
    Export the data used for the four figures to separate Excel sheets.
    NOTE: The Figure1_TimeSeries sheet includes a CV_Normalized column.
    """
    excel_file = 'plot_data_export.xlsx'
    
    with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
        # ==================== Sheet 1: Figure 1 - Time Series Data (updated) ====================
        months = np.arange(1, 13)
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        df_fig1 = pd.DataFrame({
            'Month': months,
            'Month_Name': month_names,
            'Flow_Mean': monthly_flow_mean,
            'Load_Mean': monthly_load_mean,
            'Flow_CV_Raw': features[:, 2],  # include raw CV for comparison
            'Flow_Normalized': flow_normalized,
            'Load_Normalized': load_normalized,
            'CV_Normalized': cv_normalized,  # added normalized CV column
            'Cluster': labels,
            'Cluster_Name': [cluster_names[labels[i]] for i in range(12)]
        })
        df_fig1.to_excel(writer, sheet_name='Figure1_TimeSeries', index=False)
        
        # ==================== Sheet 2: Figure 2 - Boxplot Data (Unchanged) ====================
        n_years = flow_data.shape[0]
        years = np.arange(start_year, start_year + n_years)
        data_list = []
        
        for year_idx in range(flow_data.shape[0]):
            for month_idx in range(12):
                cluster_id = labels[month_idx]
                data_list.append({
                    'Year': years[year_idx],
                    'Month': month_idx + 1,
                    'Month_Name': month_names[month_idx],
                    'Flow': flow_data[year_idx, month_idx],
                    'Load': load_data[year_idx, month_idx],
                    'Cluster': cluster_id,
                    'Cluster_Name': cluster_names[cluster_id]
                })
        
        df_fig2 = pd.DataFrame(data_list)
        cv_list = []
        for month_idx in range(12):
            month_flow = flow_data[:, month_idx]
            month_cv = np.std(month_flow, ddof=1) / np.mean(month_flow) if np.mean(month_flow) != 0 else 0
            cv_list.append(month_cv)
        month_cv_map = {i+1: cv_list[i] for i in range(12)}
        df_fig2['Flow_CV'] = df_fig2['Month'].map(month_cv_map)
        df_fig2.to_excel(writer, sheet_name='Figure2_Boxplot', index=False)
        
        # ==================== Sheet 3: Figure 3 - Load-Flow Relationship (Unchanged) ====================
        df_fig3 = pd.DataFrame({
            'Month': months,
            'Month_Name': month_names,
            'Flow_Mean': monthly_flow_mean,
            'Load_Mean': monthly_load_mean,
            'Concentration': concentration,
            'Cluster': labels,
            'Cluster_Name': [cluster_names[labels[i]] for i in range(12)]
        })
        df_fig3.to_excel(writer, sheet_name='Figure3_LoadFlow', index=False)
        
        # ==================== Sheet 4: Figure 4 - Radar Chart Data (Unchanged) ====================
        mm_scaler = MinMaxScaler()
        flow_normalized_radar = mm_scaler.fit_transform(features[:, 0].reshape(-1, 1)).flatten()
        load_normalized_radar = mm_scaler.fit_transform(features[:, 1].reshape(-1, 1)).flatten()
        cv_normalized_radar = mm_scaler.fit_transform(features[:, 2].reshape(-1, 1)).flatten()
        
        df_fig4_original = pd.DataFrame({
            'Month': months,
            'Month_Name': month_names,
            'Flow_Mean': features[:, 0],
            'Load_Mean': features[:, 1],
            'Flow_CV': features[:, 2],
            'Cluster': labels,
            'Cluster_Name': [cluster_names[labels[i]] for i in range(12)]
        })
        df_fig4_original.to_excel(writer, sheet_name='Figure4_Radar_Original', index=False)
        
        df_fig4_normalized = pd.DataFrame({
            'Month': months,
            'Month_Name': month_names,
            'Flow_Mean_Normalized': flow_normalized_radar,
            'Load_Mean_Normalized': load_normalized_radar,
            'Flow_CV_Normalized': cv_normalized_radar,
            'Cluster': labels,
            'Cluster_Name': [cluster_names[labels[i]] for i in range(12)]
        })
        df_fig4_normalized.to_excel(writer, sheet_name='Figure4_Radar_Normalized', index=False)
        
        cluster_summary = []
        for k in range(n_clusters):
            mask = labels == k
            cluster_summary.append({
                'Cluster': k,
                'Cluster_Name': cluster_names[k],
                'Flow_Mean_Avg': np.mean(flow_normalized_radar[mask]),
                'Load_Mean_Avg': np.mean(load_normalized_radar[mask]),
                'Flow_CV_Avg': np.mean(cv_normalized_radar[mask]),
                'Months': '-'.join([str(m) for m in (np.where(mask)[0] + 1)])
            })
        df_fig4_summary = pd.DataFrame(cluster_summary)
        df_fig4_summary.to_excel(writer, sheet_name='Figure4_Radar_Summary', index=False)
        
        # ==================== Sheet 5: Feature Summary (Unchanged) ====================
        df_summary = pd.DataFrame({
            'Month': months,
            'Month_Name': month_names,
            'Flow_Mean_13yr': features[:, 0],
            'Load_Mean_13yr': features[:, 1],
            'Flow_CV_13yr': features[:, 2],
            'Cluster': labels,
            'Cluster_Name': [cluster_names[labels[i]] for i in range(12)]
        })
        df_summary.to_excel(writer, sheet_name='Feature_Summary', index=False)
        
        # ==================== Sheet 6: ANOVA Table (Unchanged) ====================
        if anova_df is not None:
            anova_df.to_excel(writer, sheet_name='ANOVA_Table', index=False)
    
      
    sheet_count = len(writer.sheets) if hasattr(writer, 'sheets') else 7
    print(f"Excel file created with {sheet_count} sheets:")
    print("  - Figure1_TimeSeries: Data for time-series segmentation plot")
    print("  - Figure2_Boxplot: Raw data (13 years × 12 months) for boxplots")
    print("  - Figure3_LoadFlow: Data for load-flow relationship plot")
    print("  - Figure4_Radar_Original: Original feature values")
    print("  - Figure4_Radar_Normalized: Normalized values (0-1) for radar chart")
    print("  - Figure4_Radar_Summary: Cluster-averaged values shown in radar chart")
    print("  - Feature_Summary: Complete feature summary table")
    if anova_df is not None:
        print("  - ANOVA_Table: ANOVA analysis results for clustering validation")






def compare_clustering_results(flow_data: np.ndarray, load_data: np.ndarray, 
                                n_clusters_list: List[int] = [2, 3, 4]) -> dict:
    """
    Compare clustering results for different cluster counts.
    
    Parameters:
    -----------
    flow_data : np.ndarray
        Flow data of shape (13, 12).
    load_data : np.ndarray
        Load data of shape (13, 12).
    n_clusters_list : List[int]
        List of cluster counts to compare, default [2, 3, 4].
    
    Returns:
    --------
    dict
        Dictionary containing results for all cluster counts.
    """
    print("=" * 70)
    print("Comparing Clustering Results for Different Numbers of Clusters")
    print("=" * 70)
    
    # Extract features only once
    features = extract_monthly_features(flow_data, load_data)
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    all_results = {}
    comparison_table = []
    
    for n_clusters in n_clusters_list:
        print(f"\n{'='*70}")
        print(f"Testing with {n_clusters} clusters")
        print(f"{'='*70}")
        
        # Perform clustering
        clustering = FisherOrderedClustering(n_clusters=n_clusters)
        clustering.fit(features)
        labels = clustering.labels_
        
        # Calculate evaluation metrics
        metrics = calculate_clustering_metrics(features_scaled, labels)
        
        # Perform ANOVA analysis
        anova_df = perform_anova_analysis(features, labels)
        
        # Save results
        all_results[n_clusters] = {
            'labels': labels,
            'metrics': metrics,
            'anova_table': anova_df,
            'clustering_model': clustering,
            'breakpoints': clustering.breakpoints_
        }
        
        # Prepare comparison table data
        months_in_clusters = []
        for k in range(n_clusters):
            months = np.where(labels == k)[0] + 1
            # Format month ranges: use '-' for consecutive months, e.g. '1-3' for Jan to Mar
            if len(months) > 0:
                months_str = f"{months[0]}-{months[-1]}" if len(months) > 1 else f"{months[0]}"
            else:
                months_str = ""
            months_in_clusters.append(months_str)
        
        comparison_table.append({
            'n_clusters': n_clusters,
            'silhouette_score': metrics['silhouette_score'],
            'within_cluster_ss': metrics['within_cluster_ss'],
            'avg_between_cluster_dist': metrics['avg_between_cluster_dist'],
            'cluster_months': months_in_clusters,
            'cluster_sizes': list(metrics['cluster_sizes'].values())
        })
        
        # Print summary results
        print(f"\nClustering Summary (n_clusters={n_clusters}):")
        print(f"  Months in clusters: {months_in_clusters}")
        print(f"  Silhouette Score: {metrics['silhouette_score']:.4f}")
        print(f"  Within-cluster SS: {metrics['within_cluster_ss']:.4f}")
        print(f"  Avg Between-cluster Distance: {metrics['avg_between_cluster_dist']:.4f}")
        
        # Print ANOVA table
        print(f"\nANOVA Analysis for n_clusters={n_clusters}:")
        print_anova_table(anova_df)
    
    # Print comparison table
    print(f"\n{'='*70}")
    print("Comparison Summary Table")
    print(f"{'='*70}")
    print(f"{'Clusters':<10} {'Silhouette':<12} {'Within SS':<12} {'Between Dist':<15} {'Cluster Months'}")
    print("-" * 70)
    for row in comparison_table:
        months_str = ', '.join(row['cluster_months'])
        print(f"{row['n_clusters']:<10} "
              f"{row['silhouette_score']:<12.4f} "
              f"{row['within_cluster_ss']:<12.4f} "
              f"{row['avg_between_cluster_dist']:<15.4f} "
              f"{months_str}")
    print("=" * 70)
    
    
    return {
        'features': features,
        'all_results': all_results,
        'comparison_table': comparison_table
    }


def print_clustering_summary(labels: np.ndarray, metrics: dict) -> None:
    """
    Print a summary of clustering results.
    
    Parameters:
    -----------
    labels : np.ndarray
        Cluster labels
    metrics : dict
        Evaluation metrics
    """
    print("=" * 60)
    print("Fisher Ordered Clustering Summary")
    print("=" * 60)
    
    n_clusters = len(np.unique(labels))
    print(f"\nNumber of clusters: {n_clusters}")
    
    print("\nMonths included in each cluster:")
    for k in range(n_clusters):
        months_in_cluster = np.where(labels == k)[0] + 1  # months 1-12
        month_str = ', '.join([f'Month {m}' for m in months_in_cluster])
        print(f"  Cluster {k+1}: {month_str}")
    
    print("\nEvaluation metrics:")
    print(f"  Silhouette Score: {metrics['silhouette_score']:.4f}")
    print(f"  Within-cluster SS: {metrics['within_cluster_ss']:.4f}")
    print(f"  Average between-cluster distance: {metrics['avg_between_cluster_dist']:.4f}")
    
    print("\nCluster sizes:")
    for k, size in metrics['cluster_sizes'].items():
        print(f"  Cluster {k+1}: {size} months")
    
    print("=" * 60)


def main(flow_data: np.ndarray, load_data: np.ndarray, n_clusters: int = 3):
    """
    Main function: perform Fisher ordered clustering.
    
    Parameters:
    -----------
    flow_data : np.ndarray
        Flow data of shape (13, 12).
    load_data : np.ndarray
        Load data of shape (13, 12).
    n_clusters : int
        Number of clusters, default is 3.
    
    Returns:
    --------
    dict
        Dictionary containing clustering results, labels, metrics, and more.
    """
    print("Starting Fisher ordered clustering...")
    print(f"Data shapes: flow_data {flow_data.shape}, load_data {load_data.shape}\n")
    
    # 1. Feature extraction
    print("Step 1: Extract monthly features...")
    features = extract_monthly_features(flow_data, load_data)
    print(f"Feature matrix shape: {features.shape}")
    print("Features: [flow mean, load mean, flow coefficient of variation]\n")
    
    # 2. Fisher ordered clustering
    print(f"Step 2: Performing Fisher ordered clustering (n_clusters={n_clusters})...")
    clustering = FisherOrderedClustering(n_clusters=n_clusters)
    clustering.fit(features)
    labels = clustering.labels_
    print("Clustering completed!\n")
    
    # 3. Calculate evaluation metrics
    print("Step 3: Calculating evaluation metrics...")
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    metrics = calculate_clustering_metrics(features_scaled, labels)
    print("Evaluation metrics calculated!\n")
    
    # 4. Print results
    print_clustering_summary(labels, metrics)
    
    # 5. ANOVA analysis
    print("\nStep 4: Performing ANOVA analysis to validate clustering results...")
    anova_df = perform_anova_analysis(features, labels)
    print_anova_table(anova_df)
    
    return {
        'features': features,
        'labels': labels,
        'metrics': metrics,
        'anova_table': anova_df,
        'clustering_model': clustering,
        'breakpoints': clustering.breakpoints_
    }


if __name__ == "__main__":
    # Read data from CSV file
    csv_file = str(Path(__file__).resolve().parent / 'input.CSV')
    print(f"Reading data from file: {csv_file}\n")
    
    try:
        flow_data, load_data = load_data_from_csv(
            csv_file,
            year_col='YEAR',
            month_col='MON',
            flow_col='FLOW_OUTcms',
            load_col='TOT_Pkg'
        )
        
        # Compare clustering results for different numbers of clusters
        comparison_results = compare_clustering_results(
            flow_data, load_data, n_clusters_list=[2, 3, 4]
        )
        
        # Preserve the numerical exports without generating figures.
        features = comparison_results['features']
        result = comparison_results['all_results'][4]
        monthly_flow_mean = flow_data.mean(axis=0)
        monthly_load_mean = load_data.mean(axis=0)
        normalized = StandardScaler().fit_transform(features)
        export_plot_data_to_excel(
            flow_data, load_data, features, result['labels'],
            monthly_flow_mean, monthly_load_mean,
            normalized[:, 0], normalized[:, 1], normalized[:, 2],
            monthly_load_mean / (monthly_flow_mean + 1e-10),
            4, ['I', 'II', 'III', 'IV'], anova_df=result['anova_table']
        )
        print("Data exported to: plot_data_export.xlsx")

    except FileNotFoundError:
        print(f"Error: file not found: {csv_file}")
        print("Please ensure the CSV file is located in the current directory")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
