"""
Dataset Analysis Script for Irrigation System
Analyzes the synthetic irrigation dataset with comprehensive statistics and visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'

def load_data():
    """Load the irrigation dataset."""
    print("Loading dataset...")
    df = pd.read_csv('data/synthetic_irrigation_data.csv')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    print(f"✓ Loaded {len(df)} records")
    print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"  Duration: {(df['timestamp'].max() - df['timestamp'].min()).days} days")
    return df

def basic_statistics(df):
    """Calculate and display basic statistics."""
    print("\n" + "="*60)
    print("BASIC STATISTICS")
    print("="*60)
    
    # Overall stats
    print(f"\nTotal records: {len(df)}")
    print(f"Date range: {df['timestamp'].min().date()} to {df['timestamp'].max().date()}")
    print(f"Sampling frequency: {(df['timestamp'].diff().median())}")
    
    # Numerical features
    print("\nNumerical Features:")
    print(df[['soil_moisture', 'temperature', 'humidity', 'irrigation_volume']].describe().round(2))
    
    # Irrigation statistics
    irrigation_events = df[df['irrigate'] == 1]
    print(f"\nIrrigation Events:")
    print(f"  Total irrigations: {len(irrigation_events)}")
    print(f"  Irrigation rate: {len(irrigation_events)/len(df)*100:.1f}%")
    print(f"  Total volume: {df['irrigation_volume'].sum():.1f} L")
    print(f"  Average volume per event: {irrigation_events['irrigation_volume'].mean():.1f} L")
    print(f"  Volume range: {irrigation_events['irrigation_volume'].min():.1f} - {irrigation_events['irrigation_volume'].max():.1f} L")
    
    # Daily statistics
    df['date'] = df['timestamp'].dt.date
    daily_stats = df.groupby('date').agg({
        'irrigate': 'sum',
        'irrigation_volume': 'sum',
        'soil_moisture': ['min', 'max', 'mean'],
        'temperature': 'mean',
        'humidity': 'mean'
    }).round(2)
    
    print(f"\nDaily Statistics:")
    print(f"  Avg irrigations per day: {daily_stats['irrigate']['sum'].mean():.1f}")
    print(f"  Avg volume per day: {daily_stats['irrigation_volume']['sum'].mean():.1f} L")
    print(f"  Days with irrigation: {(daily_stats['irrigate']['sum'] > 0).sum()}")
    print(f"  Days without irrigation: {(daily_stats['irrigate']['sum'] == 0).sum()}")
    
    return daily_stats

def hourly_analysis(df):
    """Analyze patterns by hour of day."""
    print("\n" + "="*60)
    print("HOURLY PATTERNS")
    print("="*60)
    
    df['hour'] = df['timestamp'].dt.hour
    hourly_stats = df.groupby('hour').agg({
        'irrigate': 'sum',
        'irrigation_volume': 'sum',
        'soil_moisture': 'mean',
        'temperature': 'mean',
        'humidity': 'mean'
    }).round(2)
    
    print("\nIrrigation events by hour:")
    for hour in range(24):
        count = hourly_stats.loc[hour, 'irrigate']
        if count > 0:
            print(f"  {hour:02d}:00 - {count:.0f} events ({count/df['irrigate'].sum()*100:.1f}%)")
    
    peak_hour = hourly_stats['irrigate'].idxmax()
    print(f"\nPeak irrigation hour: {peak_hour:02d}:00 ({hourly_stats.loc[peak_hour, 'irrigate']:.0f} events)")
    
    return hourly_stats

def correlation_analysis(df):
    """Analyze correlations between features."""
    print("\n" + "="*60)
    print("CORRELATION ANALYSIS")
    print("="*60)
    
    features = ['soil_moisture', 'temperature', 'humidity', 'irrigate', 'irrigation_volume']
    corr_matrix = df[features].corr()
    
    print("\nCorrelation with irrigation decision:")
    irrigate_corr = corr_matrix['irrigate'].drop('irrigate').sort_values(ascending=False)
    for feature, corr in irrigate_corr.items():
        print(f"  {feature:20s}: {corr:+.3f}")
    
    print("\nCorrelation with irrigation volume:")
    volume_corr = corr_matrix['irrigation_volume'].drop('irrigation_volume').sort_values(ascending=False)
    for feature, corr in volume_corr.items():
        print(f"  {feature:20s}: {corr:+.3f}")
    
    return corr_matrix

def moisture_distribution(df):
    """Analyze soil moisture distribution."""
    print("\n" + "="*60)
    print("SOIL MOISTURE DISTRIBUTION")
    print("="*60)
    
    irrigated = df[df['irrigate'] == 1]['soil_moisture']
    not_irrigated = df[df['irrigate'] == 0]['soil_moisture']
    
    print(f"\nWhen Irrigated:")
    print(f"  Mean: {irrigated.mean():.1f}%")
    print(f"  Median: {irrigated.median():.1f}%")
    print(f"  Range: {irrigated.min():.1f}% - {irrigated.max():.1f}%")
    
    print(f"\nWhen Not Irrigated:")
    print(f"  Mean: {not_irrigated.mean():.1f}%")
    print(f"  Median: {not_irrigated.median():.1f}%")
    print(f"  Range: {not_irrigated.min():.1f}% - {not_irrigated.max():.1f}%")
    
    # Find threshold
    threshold_candidates = np.arange(30, 60, 1)
    best_threshold = None
    best_separation = 0
    
    for threshold in threshold_candidates:
        irrigated_below = (irrigated < threshold).sum() / len(irrigated)
        not_irrigated_above = (not_irrigated >= threshold).sum() / len(not_irrigated)
        separation = irrigated_below + not_irrigated_above
        if separation > best_separation:
            best_separation = separation
            best_threshold = threshold
    
    print(f"\nSuggested moisture threshold: {best_threshold}%")
    print(f"  {(irrigated < best_threshold).sum()/len(irrigated)*100:.1f}% of irrigation events occur below this threshold")
    print(f"  {(not_irrigated >= best_threshold).sum()/len(not_irrigated)*100:.1f}% of non-irrigation events occur above this threshold")

def create_visualizations(df, daily_stats, hourly_stats, corr_matrix):
    """Create comprehensive visualizations."""
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Create 2x3 figure
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # 1. Time series overview
    ax1 = fig.add_subplot(gs[0, :])
    ax1_twin = ax1.twinx()
    
    sample_df = df.iloc[::24]  # Daily samples for clarity
    ax1.plot(sample_df['timestamp'], sample_df['soil_moisture'], 'b-', alpha=0.7, linewidth=2, label='Soil Moisture')
    ax1.axhline(y=40, color='r', linestyle='--', alpha=0.5, label='Typical Threshold')
    
    irrigation_events = df[df['irrigate'] == 1]
    ax1.scatter(irrigation_events['timestamp'], irrigation_events['soil_moisture'], 
               c='green', marker='^', s=50, alpha=0.6, label='Irrigation Events', zorder=5)
    
    ax1_twin.plot(sample_df['timestamp'], sample_df['temperature'], 'orange', alpha=0.5, linewidth=1.5, label='Temperature')
    
    ax1.set_xlabel('Time', fontweight='bold', fontsize=11)
    ax1.set_ylabel('Soil Moisture (%)', fontweight='bold', fontsize=11, color='blue')
    ax1_twin.set_ylabel('Temperature (°C)', fontweight='bold', fontsize=11, color='orange')
    ax1.set_title('Soil Moisture and Temperature Over Time', fontweight='bold', fontsize=13)
    ax1.legend(loc='upper left', fontsize=9)
    ax1_twin.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1_twin.tick_params(axis='y', labelcolor='orange')
    
    # 2. Soil moisture distribution
    ax2 = fig.add_subplot(gs[1, 0])
    irrigated = df[df['irrigate'] == 1]['soil_moisture']
    not_irrigated = df[df['irrigate'] == 0]['soil_moisture']
    
    ax2.hist(not_irrigated, bins=30, alpha=0.6, label='Not Irrigated', color='lightcoral', edgecolor='black')
    ax2.hist(irrigated, bins=30, alpha=0.6, label='Irrigated', color='lightgreen', edgecolor='black')
    ax2.axvline(irrigated.mean(), color='green', linestyle='--', linewidth=2, label=f'Mean (Irrigated): {irrigated.mean():.1f}%')
    ax2.axvline(not_irrigated.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean (Not Irrigated): {not_irrigated.mean():.1f}%')
    
    ax2.set_xlabel('Soil Moisture (%)', fontweight='bold', fontsize=11)
    ax2.set_ylabel('Frequency', fontweight='bold', fontsize=11)
    ax2.set_title('Soil Moisture Distribution', fontweight='bold', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Hourly irrigation patterns
    ax3 = fig.add_subplot(gs[1, 1])
    hours = hourly_stats.index
    irrigation_counts = hourly_stats['irrigate'].values
    
    colors = ['#2E7D32' if 5 <= h <= 9 else '#1976D2' for h in hours]
    bars = ax3.bar(hours, irrigation_counts, color=colors, alpha=0.8, edgecolor='black')
    
    ax3.set_xlabel('Hour of Day', fontweight='bold', fontsize=11)
    ax3.set_ylabel('Number of Irrigations', fontweight='bold', fontsize=11)
    ax3.set_title('Irrigation Events by Hour', fontweight='bold', fontsize=12)
    ax3.set_xticks(range(0, 24, 2))
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add legend for colors
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2E7D32', label='Morning (5-9 AM)'),
                      Patch(facecolor='#1976D2', label='Other Hours')]
    ax3.legend(handles=legend_elements, fontsize=9)
    
    # 4. Correlation heatmap
    ax4 = fig.add_subplot(gs[1, 2])
    features = ['soil_moisture', 'temperature', 'humidity', 'irrigate', 'irrigation_volume']
    corr_subset = corr_matrix.loc[features, features]
    
    sns.heatmap(corr_subset, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, ax=ax4, cbar_kws={'shrink': 0.8}, 
                vmin=-1, vmax=1, linewidths=1, linecolor='white')
    ax4.set_title('Feature Correlations', fontweight='bold', fontsize=12)
    ax4.set_xticklabels(ax4.get_xticklabels(), rotation=45, ha='right', fontsize=9)
    ax4.set_yticklabels(ax4.get_yticklabels(), rotation=0, fontsize=9)
    
    plt.suptitle('Irrigation Dataset Analysis', fontsize=16, fontweight='bold', y=0.998)
    plt.savefig('dataset_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: dataset_analysis.png")
    plt.close()
    
    # Additional: Daily volume chart
    fig2, ax = plt.subplots(figsize=(14, 5))
    dates = pd.to_datetime(daily_stats.index)
    volumes = daily_stats['irrigation_volume']['sum'].values
    
    ax.bar(dates, volumes, alpha=0.7, color='#1976D2', edgecolor='black')
    ax.set_xlabel('Date', fontweight='bold', fontsize=11)
    ax.set_ylabel('Total Volume (L)', fontweight='bold', fontsize=11)
    ax.set_title('Daily Irrigation Volume', fontweight='bold', fontsize=13)
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=volumes.mean(), color='red', linestyle='--', linewidth=2, 
              label=f'Average: {volumes.mean():.1f} L/day')
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig('daily_irrigation_volume.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: daily_irrigation_volume.png")
    plt.close()

def main():
    """Main analysis pipeline."""
    print("\n" + "="*60)
    print("IRRIGATION DATASET ANALYSIS")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Run analyses
    daily_stats = basic_statistics(df)
    hourly_stats = hourly_analysis(df)
    corr_matrix = correlation_analysis(df)
    moisture_distribution(df)
    
    # Create visualizations
    create_visualizations(df, daily_stats, hourly_stats, corr_matrix)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print("\nGenerated files:")
    print("  • dataset_analysis.png - Comprehensive overview")
    print("  • daily_irrigation_volume.png - Daily volume trends")

if __name__ == "__main__":
    main()
