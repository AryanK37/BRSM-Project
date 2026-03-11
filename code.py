import os
import glob
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.multitest import multipletests

RESULTS_DIR = 'dump'
os.makedirs(RESULTS_DIR, exist_ok=True)

def save_txt(filename, content):
    """Utility to save text results."""
    with open(os.path.join(RESULTS_DIR, filename), 'w') as f:
        f.write(content)

def process_phone_data(filepath, load_condition):
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return pd.DataFrame()
    
    filename = os.path.basename(filepath)
    true_id = filename.split('_')[0]
    
    df = df[df['Completed'].astype(str).str.upper() == 'TRUE'].copy()
    if df.empty: return df
    
    df['PlayerID'] = true_id
    df['Modality'] = 'Phone'
    df['TargetLoad'] = load_condition
    df['Initial_RT'] = pd.to_numeric(df['InitialResponseTime(ms)'], errors='coerce')
    df['AvgInterTargetTime(ms)'] = pd.to_numeric(df['AvgInterTargetTime(ms)'], errors='coerce')
    df['ErrorRate'] = pd.to_numeric(df['FalseAlarms'], errors='coerce')
    
    coords = df['HitPositions(x,y)'].astype(str).str.extract(r'\(([^,]+),([^)]+)\)')
    df['Raw_X'] = pd.to_numeric(coords[0], errors='coerce')
    df['Raw_Y'] = pd.to_numeric(coords[1], errors='coerce')
    
    num_targets = df['HitPositions(x,y)'].astype(str).str.count(r'\(').replace(0, 1)
    df['Total_RT'] = df['Initial_RT'] + (df['AvgInterTargetTime(ms)'].fillna(0) * (num_targets - 1).clip(lower=0))
    df['Normalized_RT'] = df['Total_RT'] / num_targets
    
    df['RT'] = df['Normalized_RT']
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    
    return df[['PlayerID', 'Timestamp', 'Modality', 'TargetLoad', 'Level', 'RT', 'Initial_RT',
               'ErrorRate', 'Raw_X', 'Raw_Y', 'AvgInterTargetTime(ms)']]


def process_lab_data(filepath, load_condition):
    try:
        df = pd.read_csv(filepath, low_memory=False)
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return pd.DataFrame()
    
    filename = os.path.basename(filepath)
    true_id = filename.split('_')[0]
    
    if 'trials.mouse.time' in df.columns:
        prefix = 'trials.'
    elif 'mouse.time' in df.columns:
        prefix = ''
    else:
        return pd.DataFrame()

    df['RT_sec'] = df[f'{prefix}mouse.time']
    df['X_array'] = df[f'{prefix}mouse.x']
    df['Y_array'] = df[f'{prefix}mouse.y']
    df['Clicked'] = df[f'{prefix}mouse.clicked_name']
    df['Level'] = df.get('trials.thisN', np.nan)
    
    df = df.dropna(subset=['RT_sec']).copy()
    if df.empty:
        return pd.DataFrame()

    df['PlayerID'] = true_id
    df['Modality'] = 'Lab'
    df['TargetLoad'] = load_condition
    
    def get_first_val(x):
        try:
            cleaned = str(x).replace('[', '').replace(']', '').replace("'", "")
            return float(cleaned.split(',')[0].strip())
        except: return np.nan
            
    def get_last_val(x):
        try:
            cleaned = str(x).replace('[', '').replace(']', '').replace("'", "")
            elements = cleaned.split(',')
            return float(elements[-1].strip())
        except: return np.nan
            
    def count_targets(x):
        try:
            cleaned = str(x).replace('[', '').replace(']', '').replace("'", "")
            if not cleaned: return 1
            return len(cleaned.split(','))
        except: return 1

    df['Raw_X'] = df['X_array'].apply(get_first_val)
    df['Raw_Y'] = df['Y_array'].apply(get_first_val)
    df['Num_Targets'] = df['X_array'].apply(count_targets).replace(0, 1)
    
    raw_initial_rt = df['RT_sec'].apply(get_first_val)
    raw_total_rt = df['RT_sec'].apply(get_last_val)
    
    df['Initial_RT'] = raw_initial_rt * 1000  
    df['Total_RT'] = raw_total_rt * 1000
    
    df['Normalized_RT'] = df['Total_RT'] / df['Num_Targets']
    df['RT'] = df['Normalized_RT']
    
    is_hit = df['Clicked'].astype(str).str.contains('target', case=False, na=False)
    df['ErrorRate'] = (~is_hit).astype(int)
    
    date_str = df['date'].astype(str).str.replace('_', ' ').str.replace('h', ':')
    df['Timestamp'] = pd.to_datetime(date_str, errors='coerce', format='mixed')
    df['Level'] = pd.to_numeric(df['Level'], errors='coerce')
    df['AvgInterTargetTime(ms)'] = np.nan 
    
    return df[['PlayerID', 'Timestamp', 'Modality', 'TargetLoad', 'Level', 'RT', 'Initial_RT',
               'ErrorRate', 'Raw_X', 'Raw_Y', 'AvgInterTargetTime(ms)']]

def load_and_clean_data():
    print("Loading and cleaning data...")
    data_frames = []
    
    for load_dir in ['single', 'multiple']:
        load_label = load_dir.capitalize() 
        phone_files = glob.glob(f"{load_dir}/phone/*.csv")
        for f in phone_files: data_frames.append(process_phone_data(f, load_label))
        lab_files = glob.glob(f"{load_dir}/lab/*.csv")
        for f in lab_files: data_frames.append(process_lab_data(f, load_label))
            
    df = pd.concat(data_frames, ignore_index=True)
    
    initial_count = len(df)

    df['Norm_X'] = df.groupby('Modality')['Raw_X'].transform(lambda x: (x - x.mean()) / x.std())
    df['Norm_Y'] = df.groupby('Modality')['Raw_Y'].transform(lambda x: (x - x.mean()) / x.std())
    
    df = df[df['RT'] >= 200].copy()
    count_after_speed_filter = len(df)
    df['RT_zscore'] = df.groupby(['Modality', 'TargetLoad'])['RT'].transform(lambda x: stats.zscore(x, nan_policy='omit'))
    df = df[df['RT_zscore'].abs() <= 3].copy()
    final_count = len(df)

    lost_to_speed = initial_count - count_after_speed_filter
    lost_to_outliers = count_after_speed_filter - final_count
    
    print(f"--- Data Cleaning Report ---")
    print(f"Initial Trials: {initial_count}")
    print(f"Removed (Anticipation < 200ms): {lost_to_speed} ({lost_to_speed/initial_count:.2%})")
    print(f"Removed (Outliers > 3 SD): {lost_to_outliers} ({lost_to_outliers/initial_count:.2%})")
    print(f"Final Trials for Analysis: {final_count}")
    print(f"----------------------------")
    
    return df


def rq1_concurrent_validity(df):
    agg_df = df.groupby(['PlayerID', 'Modality', 'TargetLoad'])['RT'].median().unstack('Modality').dropna()
    
    plt.figure(figsize=(8, 5))
    sns.lmplot(data=agg_df.reset_index(), x='Lab', y='Phone', hue='TargetLoad', ci=None, markers=["o", "x"])
    plt.title('RQ1: Concurrent Validity (Normalized RT)')
    plt.xlabel('Lab Median RT (ms)')
    plt.ylabel('Phone Median RT (ms)')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'RQ1_Concurrent_Validity_Plot.png'))
    plt.close('all')
    
    raw_pvals = []
    results_queue = []
    
    for load in ['Single', 'Multiple']:
        group_df = agg_df[agg_df.index.get_level_values('TargetLoad') == load]
        if len(group_df) > 2:
            pearson_r, p_r = stats.pearsonr(group_df['Lab'], group_df['Phone'])
            spearman_rho, p_rho = stats.spearmanr(group_df['Lab'], group_df['Phone'])
            kendall_tau, p_tau = stats.kendalltau(group_df['Lab'], group_df['Phone'])
            
            raw_pvals.extend([p_r, p_rho, p_tau])
            results_queue.append((load, len(group_df), pearson_r, spearman_rho, kendall_tau))
            
    if raw_pvals:
        _, corrected_pvals, _, _ = multipletests(raw_pvals, alpha=0.05, method='fdr_bh')
    else:
        corrected_pvals = []
        
    res_text = "RQ1 Concurrent Validity (Using Normalized RT Medians & Target Onset Correction):\n\n"
    
    p_idx = 0
    for load, n_subs, p_r_val, s_rho_val, k_tau_val in results_queue:
        res_text += f"--- Target Load: {load} ---\nN: {n_subs} participants\n"
        res_text += f"Pearson r:    {p_r_val:.4f} (Raw p = {raw_pvals[p_idx]:.4e}, FDR p = {corrected_pvals[p_idx]:.4e})\n"
        p_idx += 1
        res_text += f"Spearman rho: {s_rho_val:.4f} (Raw p = {raw_pvals[p_idx]:.4e}, FDR p = {corrected_pvals[p_idx]:.4e})\n"
        p_idx += 1
        res_text += f"Kendall tau:  {k_tau_val:.4f} (Raw p = {raw_pvals[p_idx]:.4e}, FDR p = {corrected_pvals[p_idx]:.4e})\n\n"
        p_idx += 1
            
    save_txt('RQ1_ConcurrentValidity_Stats.txt', res_text)

def rq1_advanced_level_wise_validity(df):
    level_df = df.dropna(subset=['Level']).copy()
    level_df['Task_Progress(%)'] = level_df.groupby(['PlayerID', 'Modality'])['Level'].transform(
        lambda x: ((x - x.min()) / (x.max() - x.min())) * 100
    )
    
    level_df['Task_Phase'] = pd.cut(
        level_df['Task_Progress(%)'], 
        bins=[-1, 33.3, 66.6, 100], 
        labels=['Early (0-33%)', 'Middle (34-66%)', 'Late (67-100%)']
    )
    
    phase_agg = level_df.groupby(['PlayerID', 'Modality', 'TargetLoad', 'Task_Phase'], observed=False)['RT'].median().unstack('Modality').dropna()
    
    g = sns.lmplot(
        data=phase_agg.reset_index(), 
        x='Lab', y='Phone', 
        hue='TargetLoad', col='Task_Phase', 
        ci=None, markers=["o", "x"], height=5, aspect=1
    )
    g.fig.suptitle('Advanced RQ1: Concurrent Validity Across Task Phases', y=1.05)
    g.set_axis_labels('Lab Median RT (ms)', 'Phone Median RT (ms)')
    plt.savefig(os.path.join(RESULTS_DIR, 'RQ1_Advanced_Phase_Validity.png'), bbox_inches='tight')
    plt.close('all')
    
    raw_pvals = []
    results_queue = []
    
    for phase in ['Early (0-33%)', 'Middle (34-66%)', 'Late (67-100%)']:
        for load in ['Single', 'Multiple']:
            group_df = phase_agg[(phase_agg.index.get_level_values('Task_Phase') == phase) & 
                                 (phase_agg.index.get_level_values('TargetLoad') == load)]
            
            if len(group_df) > 2:
                rho, p_val = stats.spearmanr(group_df['Lab'], group_df['Phone'])
                raw_pvals.append(p_val)
                results_queue.append((phase, load, len(group_df), rho, True))
            else:
                results_queue.append((phase, load, len(group_df), None, False))
                
    if raw_pvals:
        _, corrected_pvals, _, _ = multipletests(raw_pvals, alpha=0.05, method='fdr_bh')
        
    res_text = "Advanced RQ1: Phase-Wise Concurrent Validity (Spearman rho with FDR Correction)\n\n"
    
    p_idx = 0
    for phase, load, n_subs, rho, is_valid in results_queue:
        if load == 'Single': res_text += f"=== {phase} ===\n"
        if is_valid:
            res_text += f"  {load} Load: rho = {rho:.4f} (Raw p = {raw_pvals[p_idx]:.4e}, FDR p = {corrected_pvals[p_idx]:.4e}) N={n_subs}\n"
            p_idx += 1
        else:
            res_text += f"  {load} Load: Not enough variance.\n"
        if load == 'Multiple': res_text += "\n"
        
    save_txt('RQ1_Advanced_PhaseValidity_Stats.txt', res_text)

def rq2_rq3_target_load_and_modality(df):
    agg_df = df.groupby(['PlayerID', 'Modality', 'TargetLoad'])['RT'].median().reset_index()
    
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=agg_df, x='Modality', y='RT', hue='TargetLoad', fliersize=5)
    plt.title('RQ2/RQ3: Participant Normalized RT by Modality and Load')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'RQ2_RQ3_Boxplots.png'))
    plt.close()

    single_rt = agg_df[agg_df['TargetLoad'] == 'Single']['RT']
    multi_rt = agg_df[agg_df['TargetLoad'] == 'Multiple']['RT']
    t_stat_load, p_val_load = stats.ttest_ind(single_rt, multi_rt, equal_var=False) 
    
    paired_df = agg_df.pivot(index='PlayerID', columns='Modality', values='RT').dropna()
    t_stat_mod, p_val_mod = stats.ttest_rel(paired_df['Lab'], paired_df['Phone'])
    
    _, corr_pvals, _, _ = multipletests([p_val_load, p_val_mod], alpha=0.05, method='fdr_bh')
    p_load_fdr, p_mod_fdr = corr_pvals
    
    search_cost_summary = ""
    for mod in ['Lab', 'Phone']:
        mod_single = agg_df[(agg_df['Modality'] == mod) & (agg_df['TargetLoad'] == 'Single')]['RT']
        mod_multi = agg_df[(agg_df['Modality'] == mod) & (agg_df['TargetLoad'] == 'Multiple')]['RT']
        
        if not mod_single.empty and not mod_multi.empty:
            mean_diff = mod_multi.mean() - mod_single.mean()
            se_diff = np.sqrt((mod_multi.std()**2 / len(mod_multi)) + (mod_single.std()**2 / len(mod_single)))
            ci_lower = mean_diff - 1.96 * se_diff
            ci_upper = mean_diff + 1.96 * se_diff
            search_cost_summary += f"{mod} Modality:\n  Cost = {mean_diff:.2f} ms\n  95% CI: [{ci_lower:.2f}, {ci_upper:.2f}]\n\n"
    
    res_text = (f"RQ2 (Single vs Multi) Independent T-test (Normalized Aggregated):\n"
                f"  T = {t_stat_load:.4f}\n  Raw p = {p_val_load:.4e}, FDR p = {p_load_fdr:.4e}\n\n"
                f"RQ3 (Lab vs Phone) Paired T-test (Normalized Aggregated):\n"
                f"  T = {t_stat_mod:.4f}\n  Raw p = {p_val_mod:.4e}, FDR p = {p_mod_fdr:.4e}\n  N = {len(paired_df)} pairs\n\n"
                f"Search Cost Estimates (Group Mean Differences in Normalized RT):\n{search_cost_summary}")
    
    save_txt('RQ2_RQ3_Stats_and_SearchCost.txt', res_text)

def rq4_speed_accuracy(df):
    agg_df = df.groupby(['PlayerID', 'Modality', 'TargetLoad']).agg({
        'RT': 'median', 'ErrorRate': 'mean' 
    }).reset_index()
    
    agg_df['ErrorRate(%)'] = agg_df['ErrorRate'] * 100
    
    g = sns.lmplot(
        data=agg_df, x='RT', y='ErrorRate(%)', 
        col='TargetLoad', hue='Modality', 
        ci=None, markers=["o", "x"], height=5, aspect=1
    )
    g.fig.suptitle('RQ4: Speed-Accuracy Trade-off by Load & Modality', y=1.05)
    g.set_axis_labels('Normalized Median RT (ms)', 'Error Rate (%)')
    plt.savefig(os.path.join(RESULTS_DIR, 'RQ4_SAT_Plot.png'), bbox_inches='tight')
    plt.close('all')
    
    raw_pvals = []
    results_queue = []
    
    for load in ['Single', 'Multiple']:
        for mod in ['Lab', 'Phone']:
            group_df = agg_df[(agg_df['TargetLoad'] == load) & (agg_df['Modality'] == mod)]
            if len(group_df) > 2 and group_df['ErrorRate(%)'].std() > 0:
                rho, p_val = stats.spearmanr(group_df['RT'], group_df['ErrorRate(%)'])
                raw_pvals.append(p_val)
                results_queue.append((load, mod, len(group_df), rho, True))
            else:
                results_queue.append((load, mod, len(group_df), None, False))
                
    if raw_pvals:
        _, corrected_pvals, _, _ = multipletests(raw_pvals, alpha=0.05, method='fdr_bh')
        
    res_text = "RQ4 Speed-Accuracy Trade-off (Spearman rho):\n"
    res_text += "Note: A negative rho indicates a classic SAT (faster RT correlates with higher errors).\n\n"
    
    p_idx = 0
    for load, mod, n_subs, rho, is_valid in results_queue:
        if mod == 'Lab': res_text += f"--- Target Load: {load} ---\n"
        if is_valid:
            res_text += f"  {mod}: rho = {rho:.4f} (Raw p = {raw_pvals[p_idx]:.4e}, FDR p = {corrected_pvals[p_idx]:.4e}) N={n_subs}\n"
            p_idx += 1
        else:
            res_text += f"  {mod}: Not enough variance to calculate correlation.\n"
        if mod == 'Phone': res_text += "\n"
        
    save_txt('RQ4_SAT_Stats.txt', res_text)

def rq5_search_strategy(df):
    phone_multi = df[(df['Modality'] == 'Phone') & (df['TargetLoad'] == 'Multiple')].copy()
    phone_multi = phone_multi.dropna(subset=['Initial_RT', 'AvgInterTargetTime(ms)'])
    if phone_multi.empty: return
    
    agg_strategy = phone_multi.groupby('PlayerID').agg({'Initial_RT': 'median', 'AvgInterTargetTime(ms)': 'median'})
    
    if len(agg_strategy) > 1:
        t_stat, p_val = stats.ttest_rel(agg_strategy['Initial_RT'], agg_strategy['AvgInterTargetTime(ms)'])
        res_text = (f"RQ5 Initial vs Subsequent (Phone Multi - Participant Aggregated):\n"
                    f"N Participants: {len(agg_strategy)}\n"
                    f"Median Initial RT: {agg_strategy['Initial_RT'].mean():.2f} ms\n"
                    f"Median Inter-Target Time: {agg_strategy['AvgInterTargetTime(ms)'].mean():.2f} ms\n"
                    f"Paired T-test: T = {t_stat:.4f}, p = {p_val:.4e}")
        save_txt('RQ5_SearchStrategy_Stats.txt', res_text)

def rq6_spatial_bias(df):
    clean_coords = df.dropna(subset=['Norm_X', 'Norm_Y']).copy()
    g = sns.FacetGrid(clean_coords, col="Modality", height=5)
    g.map_dataframe(sns.kdeplot, x="Norm_X", y="Norm_Y", fill=True, cmap="mako", thresh=0.05)
    g.set_axis_labels("Normalized X", "Normalized Y")
    g.fig.suptitle('RQ6: Spatial Attention Allocation', y=1.05)
    plt.savefig(os.path.join(RESULTS_DIR, 'RQ6_SpatialBias_Heatmap.png'), bbox_inches='tight')
    plt.close('all')

    clean_coords['Dist_From_Center'] = np.sqrt(clean_coords['Norm_X']**2 + clean_coords['Norm_Y']**2)
    agg_spatial = clean_coords.groupby(['PlayerID', 'Modality'])['Dist_From_Center'].median().unstack().dropna()
    
    if len(agg_spatial) > 1:
        t_stat, p_val = stats.ttest_rel(agg_spatial['Lab'], agg_spatial['Phone'])
        res_text = (f"RQ6 Spatial Bias (Median Euclidean Distance from Center):\n"
                    f"Lab Mean Distance: {agg_spatial['Lab'].mean():.4f}\n"
                    f"Phone Mean Distance: {agg_spatial['Phone'].mean():.4f}\n"
                    f"Paired T-test: T = {t_stat:.4f}, p = {p_val:.4e}\nN = {len(agg_spatial)}")
        save_txt('RQ6_SpatialBias_Stats.txt', res_text)

def rq7_fatigue_level(df):
    """RQ7: Fatigue Trajectory using Normalized Task Progress (0% to 100%)."""
    level_df = df.dropna(subset=['Level']).copy()
    level_df['Task_Progress(%)'] = level_df.groupby(['PlayerID', 'Modality'])['Level'].transform(
        lambda x: ((x - x.min()) / (x.max() - x.min())) * 100
    )
    
    level_df['Progress_Decile'] = pd.cut(level_df['Task_Progress(%)'], bins=10, labels=np.arange(10, 110, 10))
    agg_fatigue = level_df.groupby(['PlayerID', 'Modality', 'Progress_Decile'], observed=False)['RT'].median().reset_index()
    
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=agg_fatigue, x='Progress_Decile', y='RT', hue='Modality', errorbar='ci', marker='o')
    plt.title('RQ7: Fatigue Trajectory (Normalized Task Progress)')
    plt.xlabel('Task Completion (%)')
    plt.ylabel('Normalized Median Reaction Time (ms)')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'RQ7_Fatigue_Trajectory.png'))
    plt.close()


def shape_of_attention(df):
    """Shape of Attention: Rigorous Within-Subject Variability Analysis."""
    plt.figure(figsize=(7, 5))
    sns.kdeplot(data=df, x='RT', hue='Modality', fill=True, common_norm=False, alpha=0.4)
    plt.title('Shape of Attention: Pooled Normalized RT Distributions')
    plt.xlabel('Normalized Reaction Time (ms)')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'ShapeOfAttention_DensityPlot.png'))
    plt.close()

    def get_player_stats(x):
        return pd.Series({'IQR': stats.iqr(x, nan_policy='omit'), 'Skewness': stats.skew(x, nan_policy='omit')})
    
    player_stats = df.groupby(['PlayerID', 'Modality'])['RT'].apply(get_player_stats).unstack(level=2).reset_index()
    iqr_pivot = player_stats.pivot(index='PlayerID', columns='Modality', values='IQR').dropna()
    skew_pivot = player_stats.pivot(index='PlayerID', columns='Modality', values='Skewness').dropna()
    
    if len(iqr_pivot) > 1:
        t_iqr, p_iqr = stats.ttest_rel(iqr_pivot['Lab'], iqr_pivot['Phone'])
        t_skew, p_skew = stats.ttest_rel(skew_pivot['Lab'], skew_pivot['Phone'])
        
        _, corr_pvals, _, _ = multipletests([p_iqr, p_skew], alpha=0.05, method='fdr_bh')
        p_iqr_corr, p_skew_corr = corr_pvals
        
        res_text = (f"Shape of Attention (Within-Subject Paired T-Tests):\n\n"
                    f"1. Individual Variability (IQR):\n"
                    f"   Lab Mean IQR: {iqr_pivot['Lab'].mean():.2f} ms\n"
                    f"   Phone Mean IQR: {iqr_pivot['Phone'].mean():.2f} ms\n"
                    f"   Paired T-test: T = {t_iqr:.4f}\n"
                    f"   Raw p = {p_iqr:.4e}, FDR p = {p_iqr_corr:.4e}\n\n"
                    f"2. Individual Lapses (Skewness):\n"
                    f"   Lab Mean Skewness: {skew_pivot['Lab'].mean():.4f}\n"
                    f"   Phone Mean Skewness: {skew_pivot['Phone'].mean():.4f}\n"
                    f"   Paired T-test: T = {t_skew:.4f}\n"
                    f"   Raw p = {p_skew:.4e}, FDR p = {p_skew_corr:.4e}")
        save_txt('ShapeOfAttention_Descriptives_and_Tests.txt', res_text)

def rq2_advanced_level_wise_search_cost(df):
    level_df = df.dropna(subset=['Level']).copy()
    level_df['Task_Progress(%)'] = level_df.groupby(['PlayerID', 'Modality'])['Level'].transform(
        lambda x: ((x - x.min()) / (x.max() - x.min())) * 100
    )
    
    level_df['Task_Phase'] = pd.cut(
        level_df['Task_Progress(%)'], 
        bins=[-1, 33.3, 66.6, 100], 
        labels=['Early (0-33%)', 'Middle (34-66%)', 'Late (67-100%)']
    )
    
    phase_agg = level_df.groupby(['PlayerID', 'Modality', 'TargetLoad', 'Task_Phase'], observed=False)['RT'].median().reset_index()
    
    g = sns.catplot(
        data=phase_agg, x='Task_Phase', y='RT', hue='TargetLoad', col='Modality', 
        kind='point', dodge=True, markers=['o', 'x'], capsize=.1, height=5, aspect=1.2
    )
    g.fig.suptitle('Advanced RQ2: Evolution of Search Cost Over Time', y=1.05)
    g.set_axis_labels('Task Phase', 'Normalized Median RT (ms)')
    plt.savefig(os.path.join(RESULTS_DIR, 'RQ2_Advanced_SearchCost_Trajectory.png'), bbox_inches='tight')
    plt.close('all')
    
    raw_pvals = []
    results_queue = []
    
    for phase in ['Early (0-33%)', 'Middle (34-66%)', 'Late (67-100%)']:
        for mod in ['Lab', 'Phone']:
            phase_mod_df = phase_agg[(phase_agg['Task_Phase'] == phase) & (phase_agg['Modality'] == mod)]
            single_rt = phase_mod_df[phase_mod_df['TargetLoad'] == 'Single']['RT']
            multi_rt = phase_mod_df[phase_mod_df['TargetLoad'] == 'Multiple']['RT']
            
            if not single_rt.empty and not multi_rt.empty and len(single_rt) > 1 and len(multi_rt) > 1:
                t_stat, p_val = stats.ttest_ind(single_rt, multi_rt, equal_var=False)
                
                mean_diff = multi_rt.mean() - single_rt.mean()
                se_diff = np.sqrt((multi_rt.std()**2 / len(multi_rt)) + (single_rt.std()**2 / len(single_rt)))
                ci_lower = mean_diff - 1.96 * se_diff
                ci_upper = mean_diff + 1.96 * se_diff
                
                raw_pvals.append(p_val)
                results_queue.append((phase, mod, t_stat, mean_diff, ci_lower, ci_upper, True))
            else:
                results_queue.append((phase, mod, None, None, None, None, False))

    if raw_pvals:
        _, corrected_pvals, _, _ = multipletests(raw_pvals, alpha=0.05, method='fdr_bh')
        
    res_text = "Advanced RQ2: Phase-Wise Search Cost (Independent T-tests with FDR Correction)\n"
    res_text += "Note: Cost = Mean(Multiple) - Mean(Single). Negative cost means Multiple is faster per target.\n\n"
    
    p_idx = 0
    for phase, mod, t_stat, cost, ci_low, ci_up, is_valid in results_queue:
        if mod == 'Lab': res_text += f"=== {phase} ===\n"
        if is_valid:
            res_text += (f"  {mod} Modality:\n"
                         f"    Search Cost = {cost:.2f} ms (95% CI: [{ci_low:.2f}, {ci_up:.2f}])\n"
                         f"    T = {t_stat:.4f} | Raw p = {raw_pvals[p_idx]:.4e} | FDR p = {corrected_pvals[p_idx]:.4e}\n")
            p_idx += 1
        else:
            res_text += f"  {mod} Modality: Not enough data for this phase.\n"
        if mod == 'Phone': res_text += "\n"
        
    save_txt('RQ2_Advanced_PhaseSearchCost_Stats.txt', res_text)

if __name__ == "__main__":
    df = load_and_clean_data()
    if not df.empty:
        print("Running analyses...")
        rq1_concurrent_validity(df)
        rq1_advanced_level_wise_validity(df)
        rq2_rq3_target_load_and_modality(df)
        rq2_advanced_level_wise_search_cost(df)
        rq4_speed_accuracy(df)
        rq5_search_strategy(df)
        rq6_spatial_bias(df)
        rq7_fatigue_level(df)
        shape_of_attention(df)
        print(f"Success! All reports saved to ./{RESULTS_DIR}/")
    else:
        print("Data could not be loaded. Ensure the script is in the root directory alongside 'single' and 'multiple' folders.")