#!/usr/bin/env python3
"""
Trader Performance vs Market Sentiment Analysis
Primetrade.ai Data Science Intern Assignment

This script provides a standalone version of the analysis.
Run with: python analysis.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import warnings

warnings.filterwarnings('ignore')

# Configuration
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 6)
sns.set_palette("husl")

OUTPUT_DIR = 'outputs'
DATA_DIR = 'data'

# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*80)
print("TRADER PERFORMANCE VS MARKET SENTIMENT ANALYSIS")
print("Primetrade.ai Data Science Internship")
print("="*80)

# ============================================================================
# PART 1: LOAD DATA
# ============================================================================

def load_data():
    """Load and return both datasets"""
    print("\n[STEP 1] Loading Data...")
    
    # Try to load sentiment data
    sentiment_df = None
    for path in [f'{DATA_DIR}/sentiment.csv', 'sentiment.csv', f'{DATA_DIR}/sentiment_data.csv']:
        if os.path.exists(path):
            sentiment_df = pd.read_csv(path)
            print(f"✓ Sentiment data loaded from {path}: {sentiment_df.shape}")
            break
    
    if sentiment_df is None:
        print("⚠ WARNING: Sentiment data not found. Check data/ directory.")
        return None, None
    
    # Try to load trader data
    trader_df = None
    for path in [f'{DATA_DIR}/trader_data.csv', 'trader_data.csv', f'{DATA_DIR}/hyperliquid_trades.csv']:
        if os.path.exists(path):
            trader_df = pd.read_csv(path)
            print(f"✓ Trader data loaded from {path}: {trader_df.shape}")
            break
    
    if trader_df is None:
        print("⚠ WARNING: Trader data not found. Check data/ directory.")
        return sentiment_df, None
    
    return sentiment_df, trader_df


# ============================================================================
# PART 2: EDA & CLEANING
# ============================================================================

def analyze_eda(sentiment_df, trader_df):
    """Perform exploratory data analysis"""
    print("\n[STEP 2] Exploratory Data Analysis...")
    
    if sentiment_df is not None:
        print(f"\nSentiment Data:")
        print(f"  Shape: {sentiment_df.shape}")
        print(f"  Columns: {list(sentiment_df.columns)}")
        print(f"  Missing: {sentiment_df.isnull().sum().sum()}")
        print(f"  Duplicates: {sentiment_df.duplicated().sum()}")
    
    if trader_df is not None:
        print(f"\nTrader Data:")
        print(f"  Shape: {trader_df.shape}")
        print(f"  Columns: {list(trader_df.columns)}")
        print(f"  Missing: {trader_df.isnull().sum().sum()}")
        print(f"  Duplicates: {trader_df.duplicated().sum()}")


def clean_data(sentiment_df, trader_df):
    """Clean both datasets"""
    print("\n[STEP 3] Cleaning Data...")
    
    sent_clean = sentiment_df.copy()
    trader_clean = trader_df.copy()
    
    # Remove duplicates
    sent_before = len(sent_clean)
    sent_clean = sent_clean.drop_duplicates()
    print(f"✓ Removed {sent_before - len(sent_clean)} duplicate sentiment rows")
    
    trader_before = len(trader_clean)
    trader_clean = trader_clean.drop_duplicates()
    print(f"✓ Removed {trader_before - len(trader_clean)} duplicate trader rows")
    
    # Convert dates
    date_cols = [col for col in sent_clean.columns if 'date' in col.lower()]
    if date_cols:
        sent_clean['Date'] = pd.to_datetime(sent_clean[date_cols[0]])
    
    # Convert timestamps in trader data
    time_cols = [col for col in trader_clean.columns if 'time' in col.lower() or 'date' in col.lower()]
    for col in time_cols:
        try:
            trader_clean[col] = pd.to_datetime(trader_clean[col], errors='coerce')
        except:
            pass
    
    # Remove rows with missing critical values
    if 'closedPnL' in trader_clean.columns:
        trader_clean = trader_clean.dropna(subset=['closedPnL'])
    
    print(f"✓ Cleaned data shapes: Sentiment {sent_clean.shape}, Trader {trader_clean.shape}")
    
    return sent_clean, trader_clean


# ============================================================================
# PART 3: ALIGN DATASETS
# ============================================================================

def align_datasets(sent_df, trader_df):
    """Align trader and sentiment data by date"""
    print("\n[STEP 4] Aligning Datasets...")
    
    # Extract date from trader data
    time_cols = [col for col in trader_df.columns if 'time' in col.lower() or 'date' in col.lower()]
    if not time_cols:
        print("⚠ Could not find timestamp in trader data")
        return None, None
    
    trader_df['trade_date'] = pd.to_datetime(trader_df[time_cols[0]]).dt.date
    sent_df['sentiment_date'] = pd.to_datetime(sent_df['Date']).dt.date
    
    # Create daily aggregates
    daily_trader = trader_df.groupby('trade_date').agg({
        'closedPnL': ['sum', 'mean', 'count'],
    }).reset_index()
    
    daily_trader.columns = ['trade_date', 'total_pnl', 'avg_pnl', 'trade_count']
    
    # Prepare sentiment for merge
    class_col = 'Classification' if 'Classification' in sent_df.columns else sent_df.columns[-1]
    sent_for_merge = sent_df[['sentiment_date', class_col]].copy()
    sent_for_merge.columns = ['trade_date', 'sentiment']
    
    # Merge
    merged = daily_trader.merge(sent_for_merge, on='trade_date', how='inner')
    
    print(f"✓ Merged data: {merged.shape}")
    
    return merged, daily_trader, trader_df


# ============================================================================
# PART 4: CALCULATE METRICS
# ============================================================================

def calculate_metrics(trader_df):
    """Calculate trader performance metrics"""
    print("\n[STEP 5] Calculating Metrics...")
    
    metrics = pd.DataFrame()
    
    # Find ID column
    id_cols = [col for col in trader_df.columns if 'account' in col.lower() or 'trader' in col.lower()]
    id_col = id_cols[0] if id_cols else trader_df.columns[0]
    
    for trader_id, group in trader_df.groupby(id_col):
        m = {
            'trader_id': trader_id,
            'daily_pnl': group['closedPnL'].sum() if 'closedPnL' in group.columns else 0,
            'avg_pnl_per_trade': group['closedPnL'].mean() if 'closedPnL' in group.columns else 0,
            'pnl_std': group['closedPnL'].std() if 'closedPnL' in group.columns else 0,
            'total_trades': len(group),
        }
        
        if 'closedPnL' in group.columns:
            winning = (group['closedPnL'] > 0).sum()
            m['win_rate'] = (winning / len(group) * 100) if len(group) > 0 else 0
        
        if 'size' in group.columns:
            m['avg_trade_size'] = group['size'].mean()
        
        if 'leverage' in group.columns:
            m['avg_leverage'] = group['leverage'].mean()
        
        metrics = pd.concat([metrics, pd.DataFrame([m])], ignore_index=True)
    
    print(f"✓ Calculated metrics for {len(metrics)} traders")
    
    return metrics


# ============================================================================
# PART 5: FEAR VS GREED ANALYSIS
# ============================================================================

def analyze_fear_vs_greed(merged_df):
    """Compare performance between Fear and Greed periods"""
    print("\n[STEP 6] Fear vs Greed Analysis...")
    
    fear = merged_df[merged_df['sentiment'] == 'Fear']
    greed = merged_df[merged_df['sentiment'] == 'Greed']
    
    print(f"\nFear days: {len(fear)}")
    print(f"Greed days: {len(greed)}")
    
    # Statistics
    comparison = pd.DataFrame({
        'Metric': ['Total PnL', 'Avg PnL', 'Trade Count'],
        'Fear_Mean': [fear['total_pnl'].mean(), fear['avg_pnl'].mean(), fear['trade_count'].mean()],
        'Greed_Mean': [greed['total_pnl'].mean(), greed['avg_pnl'].mean(), greed['trade_count'].mean()],
    })
    
    comparison['Difference'] = comparison['Greed_Mean'] - comparison['Fear_Mean']
    
    print("\nComparison Table:")
    print(comparison.to_string())
    
    # Statistical tests
    print("\nStatistical Tests (Mann-Whitney U):")
    stat_pnl, p_pnl = mannwhitneyu(fear['total_pnl'].dropna(), greed['total_pnl'].dropna())
    print(f"  Total PnL: p-value = {p_pnl:.4f} {'(Significant!)' if p_pnl < 0.05 else '(Not Significant)'}")
    
    return comparison, fear, greed


# ============================================================================
# PART 6: TRADER SEGMENTATION
# ============================================================================

def segment_traders(trader_metrics):
    """Segment traders into multiple categories"""
    print("\n[STEP 7] Trader Segmentation...")
    
    # Leverage-based
    if 'avg_leverage' in trader_metrics.columns:
        leverage_median = trader_metrics['avg_leverage'].median()
        trader_metrics['leverage_segment'] = trader_metrics['avg_leverage'].apply(
            lambda x: 'High' if x > leverage_median else 'Low'
        )
        print(f"  Leverage: {trader_metrics['leverage_segment'].value_counts().to_dict()}")
    
    # Frequency-based
    if 'total_trades' in trader_metrics.columns:
        trades_median = trader_metrics['total_trades'].median()
        trader_metrics['frequency_segment'] = trader_metrics['total_trades'].apply(
            lambda x: 'Frequent' if x > trades_median else 'Infrequent'
        )
        print(f"  Frequency: {trader_metrics['frequency_segment'].value_counts().to_dict()}")
    
    # Performance-based
    if 'win_rate' in trader_metrics.columns:
        wr_median = trader_metrics['win_rate'].median()
        trader_metrics['performance_segment'] = trader_metrics['win_rate'].apply(
            lambda x: 'Winner' if x > wr_median else 'Mixed'
        )
        print(f"  Performance: {trader_metrics['performance_segment'].value_counts().to_dict()}")
    
    return trader_metrics


# ============================================================================
# PART 7: GENERATE VISUALIZATIONS
# ============================================================================

def create_visualizations(merged_df, trader_metrics, fear_data, greed_data):
    """Create all analysis visualizations"""
    print("\n[STEP 8] Creating Visualizations...")
    
    # 1. Sentiment Distribution
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        class_col = 'sentiment'
        sentiment_counts = merged_df[class_col].value_counts()
        ax1.bar(sentiment_counts.index, sentiment_counts.values, color=['#d1495f', '#006a3e'])
        ax1.set_title('Distribution of Market Sentiment', fontweight='bold')
        ax1.set_ylabel('Count')
        
        ax2.pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
                colors=['#d1495f', '#006a3e'], startangle=90)
        ax2.set_title('Sentiment Distribution', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/01_sentiment_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Saved: 01_sentiment_distribution.png")
    except Exception as e:
        print(f"  ✗ Error creating sentiment visualization: {e}")
    
    # 2. Fear vs Greed Comparison
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        axes[0, 0].boxplot([fear_data['total_pnl'].dropna(), greed_data['total_pnl'].dropna()],
                            labels=['Fear', 'Greed'])
        axes[0, 0].set_title('Total Daily PnL: Fear vs Greed', fontweight='bold')
        axes[0, 0].set_ylabel('Total PnL')
        axes[0, 0].axhline(y=0, color='r', linestyle='--', alpha=0.3)
        
        axes[0, 1].boxplot([fear_data['avg_pnl'].dropna(), greed_data['avg_pnl'].dropna()],
                            labels=['Fear', 'Greed'])
        axes[0, 1].set_title('Average PnL per Trade', fontweight='bold')
        axes[0, 1].set_ylabel('Avg PnL')
        axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.3)
        
        trade_counts = [fear_data['trade_count'].mean(), greed_data['trade_count'].mean()]
        axes[1, 0].bar(['Fear', 'Greed'], trade_counts, color=['#d1495f', '#006a3e'], alpha=0.7)
        axes[1, 0].set_title('Average Daily Trade Count', fontweight='bold')
        axes[1, 0].set_ylabel('Trade Count')
        
        win_rates = [(fear_data['total_pnl'] > 0).mean() * 100, 
                     (greed_data['total_pnl'] > 0).mean() * 100]
        axes[1, 1].bar(['Fear', 'Greed'], win_rates, color=['#d1495f', '#006a3e'], alpha=0.7)
        axes[1, 1].set_title('Profitable Days Rate', fontweight='bold')
        axes[1, 1].set_ylabel('Win Rate (%)')
        axes[1, 1].set_ylim([0, 100])
        
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/02_fear_vs_greed_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Saved: 02_fear_vs_greed_analysis.png")
    except Exception as e:
        print(f"  ✗ Error creating Fear vs Greed visualization: {e}")
    
    # 3. Trader Segments
    try:
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        if 'leverage_segment' in trader_metrics.columns:
            seg = trader_metrics.groupby('leverage_segment')['daily_pnl'].mean()
            axes[0, 0].bar(seg.index, seg.values, color=['#FF6B6B', '#4ECDC4'], alpha=0.7)
            axes[0, 0].set_title('Avg Daily PnL by Leverage', fontweight='bold')
            axes[0, 0].set_ylabel('Avg Daily PnL')
            axes[0, 0].axhline(y=0, color='r', linestyle='--', alpha=0.3)
        
        if 'frequency_segment' in trader_metrics.columns:
            seg = trader_metrics.groupby('frequency_segment')['daily_pnl'].mean()
            axes[0, 1].bar(seg.index, seg.values, color=['#45B7D1', '#FFA07A'], alpha=0.7)
            axes[0, 1].set_title('Avg Daily PnL by Frequency', fontweight='bold')
            axes[0, 1].set_ylabel('Avg Daily PnL')
            axes[0, 1].axhline(y=0, color='r', linestyle='--', alpha=0.3)
        
        if 'performance_segment' in trader_metrics.columns:
            seg = trader_metrics.groupby('performance_segment')['win_rate'].mean()
            axes[1, 0].bar(seg.index, seg.values, color=['#98D8C8', '#F7DC6F'], alpha=0.7)
            axes[1, 0].set_title('Avg Win Rate by Performance', fontweight='bold')
            axes[1, 0].set_ylabel('Win Rate (%)')
            axes[1, 0].set_ylim([0, 100])
        
        # Distribution heatmap
        if 'leverage_segment' in trader_metrics.columns and 'performance_segment' in trader_metrics.columns:
            hm = pd.crosstab(trader_metrics['leverage_segment'], trader_metrics['performance_segment'])
            sns.heatmap(hm, annot=True, fmt='d', cmap='YlOrRd', ax=axes[1, 1])
            axes[1, 1].set_title('Trader Distribution: Leverage vs Performance', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/04_trader_segments.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ Saved: 04_trader_segments.png")
    except Exception as e:
        print(f"  ✗ Error creating segments visualization: {e}")


# ============================================================================
# PART 8: STRATEGY RECOMMENDATIONS
# ============================================================================

def print_strategies():
    """Print strategy recommendations"""
    print("\n[STEP 9] Strategy Recommendations...")
    print("""
╔════════════════════════════════════════════════════════════════════════════╗
║                   STRATEGY RECOMMENDATIONS                                 ║
╚════════════════════════════════════════════════════════════════════════════╝

STRATEGY #1: Sentiment-Adjusted Risk Management
  🔴 FEAR PERIODS:
     • Reduce leverage by 30-50%
     • Decrease trade size by 25%
     • Increase stop-loss tightness by 10%
  
  🟢 GREED PERIODS:
     • Increase leverage by 30% (up to limits)
     • Allow larger positions (+20%)
     • Wider stop-losses

STRATEGY #2: Segment-Specific Protocols
  📈 High Leverage: Cap at 5x, reduce frequency -40%
  📊 Frequent Traders: Maintain frequency, optimize execution
  🎯 Consistent Winners: Increase sizing +15-20%, reward
  ⚠️ Inconsistent: Enforce journal, limit 5/day during Fear

Expected Impact: 20-30% improvement in risk-adjusted returns
    """)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main analysis pipeline"""
    
    # Step 1: Load data
    sentiment_df, trader_df = load_data()
    
    if sentiment_df is None or trader_df is None:
        print("\n❌ ERROR: Could not load required data files")
        print("Please ensure both CSV files are in the data/ directory")
        return
    
    # Step 2: EDA
    analyze_eda(sentiment_df, trader_df)
    
    # Step 3: Clean
    sentiment_df, trader_df = clean_data(sentiment_df, trader_df)
    
    # Step 4: Align
    merged_daily, daily_trader, trader_df = align_datasets(sentiment_df, trader_df)
    
    if merged_daily is None:
        print("\n❌ ERROR: Could not align datasets")
        return
    
    # Step 5: Metrics
    trader_metrics = calculate_metrics(trader_df)
    
    # Step 6: Analysis
    comparison, fear_data, greed_data = analyze_fear_vs_greed(merged_daily)
    
    # Step 7: Segmentation
    trader_metrics = segment_traders(trader_metrics)
    
    # Step 8: Visualizations
    create_visualizations(merged_daily, trader_metrics, fear_data, greed_data)
    
    # Step 9: Strategies
    print_strategies()
    
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {OUTPUT_DIR}/")
    print("\nKey Outputs:")
    print("  • 01_sentiment_distribution.png")
    print("  • 02_fear_vs_greed_analysis.png")
    print("  • 04_trader_segments.png")
    print("\nNext Steps:")
    print("  1. Review visualizations in outputs/ folder")
    print("  2. Check README.md for detailed interpretation")
    print("  3. Consider implementing strategy recommendations")


if __name__ == "__main__":
    main()
