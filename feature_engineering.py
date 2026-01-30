"""
Feature Engineering for OULAD Dataset
Generates 4 CSV files:
1. early_warning_week4.csv (day ≤ 28)
2. mid_warning_week10.csv (day ≤ 70)
3. late_warning_week25.csv (day ≤ 175)
4. clustering_features.csv (behavioural features, standardized)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Paths
DATA_DIR = Path('data/preprocessed_data')
OUTPUT_DIR = Path('exports')
OUTPUT_DIR.mkdir(exist_ok=True)

# Time cutoffs (in days)
WEEK4_CUTOFF = 28
WEEK10_CUTOFF = 70
WEEK25_CUTOFF = 175

print("Loading preprocessed data...")
# Load all preprocessed datasets
student_info = pd.read_csv(DATA_DIR / 'studentInfo_preprocessed.csv')
student_reg = pd.read_csv(DATA_DIR / 'studentRegistration_preprocessed.csv')
student_assess = pd.read_csv(DATA_DIR / 'studentAssessment_preprocessed.csv')
assessments = pd.read_csv(DATA_DIR / 'assessments_preprocessed.csv')
student_vle = pd.read_csv(DATA_DIR / 'studentVle_preprocessed.csv')
vle = pd.read_csv(DATA_DIR / 'vle_preprocessed.csv')
courses = pd.read_csv(DATA_DIR / 'courses_preprocessed.csv')

print(f"Loaded data shapes:")
print(f"  student_info: {student_info.shape}")
print(f"  student_reg: {student_reg.shape}")
print(f"  student_assess: {student_assess.shape}")
print(f"  student_vle: {student_vle.shape}")

# Get base student identifiers
base_students = student_info[['code_module', 'code_presentation', 'id_student']].copy()

# Apply filtering rules
print("\nApplying filtering rules...")
initial_count = len(base_students)

# Drop students who unregistered
unregistered = student_info[student_info['date_unregistration'].notna()][['code_module', 'code_presentation', 'id_student']]
base_students = base_students.merge(
    unregistered, 
    on=['code_module', 'code_presentation', 'id_student'], 
    how='left', 
    indicator=True
)
base_students = base_students[base_students['_merge'] == 'left_only'].drop(columns='_merge')

# Drop banked students
if 'is_banked' in student_info.columns:
    banked = student_info[student_info['is_banked'] == 1][['code_module', 'code_presentation', 'id_student']]
    base_students = base_students.merge(
        banked, 
        on=['code_module', 'code_presentation', 'id_student'], 
        how='left', 
        indicator=True
    )
    base_students = base_students[base_students['_merge'] == 'left_only'].drop(columns='_merge')

print(f"  Filtered from {initial_count} to {len(base_students)} students")

# ===========================
# STATIC DEMOGRAPHIC FEATURES
# ===========================
def get_demographic_features():
    """Extract static demographic features from studentInfo"""
    demo_cols = [
        'code_module', 'code_presentation', 'id_student',
        'num_of_prev_attempts', 'studied_credits', 
        'highest_education', 'imd_band', 'gender', 'age_band', 'disability'
    ]
    return student_info[demo_cols].copy()

# ===========================
# REGISTRATION FEATURES
# ===========================
def get_registration_features():
    """Extract registration features"""
    reg_features = student_reg[['code_module', 'code_presentation', 'id_student', 'date_registration']].copy()
    reg_features['late_registration_flag'] = (reg_features['date_registration'] > 0).astype(int)
    return reg_features[['code_module', 'code_presentation', 'id_student', 'late_registration_flag']]

# ===========================
# VLE ENGAGEMENT FEATURES
# ===========================
def compute_vle_features(max_day=None):
    """
    Compute VLE engagement features up to max_day (inclusive).
    If max_day is None, use all available data.
    """
    # Filter VLE data by time window
    vle_data = student_vle.copy()
    if max_day is not None:
        vle_data = vle_data[vle_data['date'] <= max_day]
    
    # Merge with VLE metadata to get activity types
    vle_data = vle_data.merge(
        vle[['code_module', 'code_presentation', 'id_site', 'activity_type']],
        on=['code_module', 'code_presentation', 'id_site'],
        how='left'
    )
    
    # CRITICAL FIX: Merge with studentRegistration to get registration dates
    # This is required to correctly compute days_to_first_vle_access
    vle_data = vle_data.merge(
        student_reg[['code_module', 'code_presentation', 'id_student', 'date_registration']],
        on=['code_module', 'code_presentation', 'id_student'],
        how='left'
    )
    
    features_list = []
    
    for (module, presentation, student), group in vle_data.groupby(['code_module', 'code_presentation', 'id_student']):
        feat = {
            'code_module': module,
            'code_presentation': presentation,
            'id_student': student
        }
        
        # Get registration date for this student
        reg_date = group['date_registration'].iloc[0] if len(group) > 0 else 0
        
        if len(group) == 0:
            # No activity - all zeros
            feat.update({
                'active_weeks': 0,
                'avg_clicks_per_active_week': 0,
                'max_daily_clicks': 0,
                'days_since_last_activity': max_day if max_day else 0,
                'weekly_click_trend': 0,
                'early_engagement_balance': 0,  # Only meaningful at Week 4
                'forum_ratio': 0,
                'oucontent_ratio': 0,
                'quiz_ratio': 0,
                'resource_ratio': 0,
                'activity_types_used': 0,
                'days_to_first_vle_access': 999,
                'longest_inactive_streak': max_day if max_day else 0
            })
        else:
            # Active weeks
            group['week'] = group['date'] // 7
            active_weeks = group['week'].nunique()
            
            # Clicks per active week
            weekly_clicks = group.groupby('week')['sum_click'].sum()
            avg_clicks_per_active_week = weekly_clicks.mean()
            
            # Max daily clicks
            daily_clicks = group.groupby('date')['sum_click'].sum()
            max_daily_clicks = daily_clicks.max()
            
            # Days since last activity
            last_activity_day = group['date'].max()
            days_since_last = (max_day - last_activity_day) if max_day else 0
            
            # Weekly click trend (linear regression slope)
            if len(weekly_clicks) > 1:
                weeks = np.array(weekly_clicks.index)
                clicks = np.array(weekly_clicks.values)
                trend = np.polyfit(weeks, clicks, 1)[0]
            else:
                trend = 0
            
            # Early engagement balance (weeks 2-4 vs week 1)
            # NOTE: This feature is only meaningful for Week 4 checkpoint.
            # For later checkpoints (Week 10, 25), it is set to 0 for schema consistency.
            if max_day and max_day <= 28:
                week1_clicks = group[group['week'] == 0]['sum_click'].sum()
                later_weeks_clicks = group[group['week'].isin([1, 2, 3])]['sum_click'].sum()
                early_engagement_balance = later_weeks_clicks / (week1_clicks + 1)
            else:
                # Set to 0 for Week 10 and Week 25 datasets (not applicable)
                early_engagement_balance = 0
            
            # Activity type ratios
            total_clicks = group['sum_click'].sum()
            activity_clicks = group.groupby('activity_type')['sum_click'].sum()
            
            forum_ratio = activity_clicks.get('forumng', 0) / (total_clicks + 1)
            oucontent_ratio = activity_clicks.get('oucontent', 0) / (total_clicks + 1)
            quiz_ratio = activity_clicks.get('quiz', 0) / (total_clicks + 1)
            resource_ratio = activity_clicks.get('resource', 0) / (total_clicks + 1)
            
            # Number of distinct activity types
            activity_types_used = group['activity_type'].nunique()
            
            # CRITICAL FIX: Days to first VLE access
            # Correctly defined as: (first VLE activity date) - (date_registration)
            first_access_day = group['date'].min()
            days_to_first_vle_access = first_access_day - reg_date
            
            # Longest inactive streak
            # Definition: The gap between consecutive activity days, measured as the difference minus 1
            # Example: if activity on day 5 and day 10, the gap is 10-5=5, and the inactive streak is 5-1=4 days
            sorted_days = sorted(group['date'].unique())
            if len(sorted_days) > 1:
                gaps = np.diff(sorted_days)
                longest_inactive_streak = gaps.max() - 1 if len(gaps) > 0 else 0
            else:
                longest_inactive_streak = 0
            
            feat.update({
                'active_weeks': active_weeks,
                'avg_clicks_per_active_week': avg_clicks_per_active_week,
                'max_daily_clicks': max_daily_clicks,
                'days_since_last_activity': days_since_last,
                'weekly_click_trend': trend,
                'early_engagement_balance': early_engagement_balance,
                'forum_ratio': forum_ratio,
                'oucontent_ratio': oucontent_ratio,
                'quiz_ratio': quiz_ratio,
                'resource_ratio': resource_ratio,
                'activity_types_used': activity_types_used,
                'days_to_first_vle_access': days_to_first_vle_access,
                'longest_inactive_streak': longest_inactive_streak
            })
        
        features_list.append(feat)
    
    return pd.DataFrame(features_list)

# ===========================
# ASSESSMENT FEATURES
# ===========================
def compute_assessment_features(max_day=None):
    """
    Compute assessment features up to max_day (inclusive).
    """
    # Filter assessments by deadline
    assess_meta = assessments.copy()
    if max_day is not None:
        assess_meta = assess_meta[assess_meta['date'] <= max_day]
    
    # Filter student assessments
    student_assess_filtered = student_assess.copy()
    if max_day is not None:
        # Join to get assessment dates
        student_assess_filtered = student_assess_filtered.merge(
            assessments[['code_module', 'code_presentation', 'id_assessment', 'date']],
            on=['code_module', 'code_presentation', 'id_assessment'],
            how='left'
        )
        student_assess_filtered = student_assess_filtered[student_assess_filtered['date'] <= max_day]
    
    features_list = []
    
    for (module, presentation, student), si_group in student_info.groupby(['code_module', 'code_presentation', 'id_student']):
        feat = {
            'code_module': module,
            'code_presentation': presentation,
            'id_student': student
        }
        
        # Count due assessments for this student's module
        due_count = len(assess_meta[
            (assess_meta['code_module'] == module) & 
            (assess_meta['code_presentation'] == presentation)
        ])
        
        # Get student's submissions
        submissions = student_assess_filtered[
            (student_assess_filtered['code_module'] == module) &
            (student_assess_filtered['code_presentation'] == presentation) &
            (student_assess_filtered['id_student'] == student)
        ]
        
        submitted_count = len(submissions)
        # NOTE: For Week 4, some modules have no assessments due yet.
        # Zero values indicate no assessment opportunities rather than non-submission.
        completion_rate = submitted_count / (due_count + 1e-6)
        
        # Assessment scores
        if len(submissions) > 0:
            assessment_score_mean = submissions['score'].mean()
            
            # Submission delay (requires date_submitted and date fields)
            if 'date_submitted' in submissions.columns and 'date' in submissions.columns:
                submissions['delay'] = submissions['date_submitted'] - submissions['date']
                assessment_submission_delay_mean = submissions['delay'].mean()
            else:
                assessment_submission_delay_mean = 0
            
            # Assessment score trend (for week 25)
            if len(submissions) > 1:
                submissions_sorted = submissions.sort_values('date')
                scores = submissions_sorted['score'].values
                assessment_score_trend = np.polyfit(range(len(scores)), scores, 1)[0]
            else:
                assessment_score_trend = 0
        else:
            assessment_score_mean = 0
            assessment_submission_delay_mean = 0
            assessment_score_trend = 0
        
        feat.update({
            'due_assessments': due_count,
            'submitted_assessments': submitted_count,
            'completion_rate': completion_rate,
            'assessment_score_mean': assessment_score_mean,
            'assessment_submission_delay_mean': assessment_submission_delay_mean,
            'assessment_score_trend': assessment_score_trend
        })
        
        features_list.append(feat)
    
    return pd.DataFrame(features_list)

# ===========================
# BUILD COMPLETE DATASETS
# ===========================
def build_warning_dataset(cutoff_day, include_week10_features=False, include_week25_features=False):
    """
    Build a complete warning dataset for a given time cutoff.
    """
    print(f"\nBuilding dataset for day ≤ {cutoff_day}...")
    
    # Start with base students
    df = base_students.copy()
    
    # Add demographic features
    demo = get_demographic_features()
    df = df.merge(demo, on=['code_module', 'code_presentation', 'id_student'], how='left')
    
    # Add registration features
    reg = get_registration_features()
    df = df.merge(reg, on=['code_module', 'code_presentation', 'id_student'], how='left')
    
    # Add VLE features
    print("  Computing VLE features...")
    vle_feat = compute_vle_features(max_day=cutoff_day)
    df = df.merge(vle_feat, on=['code_module', 'code_presentation', 'id_student'], how='left')
    
    # Add assessment features
    print("  Computing assessment features...")
    assess_feat = compute_assessment_features(max_day=cutoff_day)
    df = df.merge(assess_feat, on=['code_module', 'code_presentation', 'id_student'], how='left')
    
    # Select features based on time window
    base_cols = [
        'code_module', 'code_presentation', 'id_student',
        'num_of_prev_attempts', 'studied_credits', 'highest_education', 'imd_band',
        'gender', 'age_band', 'disability',
        'late_registration_flag', 'days_to_first_vle_access',
        'active_weeks', 'avg_clicks_per_active_week', 'max_daily_clicks',
        'days_since_last_activity', 'weekly_click_trend', 'early_engagement_balance',
        'forum_ratio', 'oucontent_ratio', 'quiz_ratio', 'resource_ratio', 'activity_types_used',
        'due_assessments', 'submitted_assessments', 'completion_rate'
    ]
    
    if include_week10_features:
        base_cols.extend([
            'assessment_score_mean',
            'assessment_submission_delay_mean',
            'longest_inactive_streak'
        ])
    
    if include_week25_features:
        base_cols.extend([
            'assessment_score_trend'
        ])
    
    # Keep only columns that exist
    final_cols = [col for col in base_cols if col in df.columns]
    df = df[final_cols]
    
    # One-hot encode module
    df = pd.get_dummies(df, columns=['code_module'], prefix='module')
    
    # Fill missing values with 0
    df = df.fillna(0)
    
    print(f"  Final shape: {df.shape}")
    return df

def build_clustering_dataset():
    """
    Build clustering dataset with behavioral features only (no demographics, standardized).
    """
    print(f"\nBuilding clustering dataset...")
    
    # Start with base students
    df = base_students.copy()
    
    # Add VLE features (full duration or up to week 25)
    print("  Computing VLE features...")
    vle_feat = compute_vle_features(max_day=WEEK25_CUTOFF)
    df = df.merge(vle_feat, on=['code_module', 'code_presentation', 'id_student'], how='left')
    
    # Add assessment features
    print("  Computing assessment features...")
    assess_feat = compute_assessment_features(max_day=WEEK25_CUTOFF)
    df = df.merge(assess_feat, on=['code_module', 'code_presentation', 'id_student'], how='left')
    
    # Select behavioral features only (exclude demographics and module)
    behavioral_cols = [
        'code_module', 'code_presentation', 'id_student',
        'active_weeks', 'avg_clicks_per_active_week', 'max_daily_clicks',
        'days_since_last_activity', 'weekly_click_trend',
        'forum_ratio', 'oucontent_ratio', 'quiz_ratio', 'resource_ratio', 'activity_types_used',
        'due_assessments', 'submitted_assessments', 'completion_rate',
        'assessment_score_mean', 'assessment_submission_delay_mean',
        'longest_inactive_streak', 'assessment_score_trend',
        'days_to_first_vle_access'
    ]
    
    # Keep only columns that exist
    final_cols = [col for col in behavioral_cols if col in df.columns]
    df = df[final_cols]
    
    # Fill missing values
    df = df.fillna(0)
    
    # Standardize all numeric features (except identifiers) using z-score
    # z-score = (x - mean) / std
    id_cols = ['code_module', 'code_presentation', 'id_student']
    numeric_cols = [col for col in df.columns if col not in id_cols]
    
    for col in numeric_cols:
        mean_val = df[col].mean()
        std_val = df[col].std()
        if std_val > 0:
            df[col] = (df[col] - mean_val) / std_val
        else:
            df[col] = 0  # Handle constant columns
    
    print(f"  Final shape: {df.shape}")
    return df

# ===========================
# GENERATE ALL DATASETS
# ===========================
print("\n" + "="*60)
print("GENERATING FEATURE-ENGINEERED DATASETS")
print("="*60)

# Week 4
week4_df = build_warning_dataset(
    cutoff_day=WEEK4_CUTOFF,
    include_week10_features=False,
    include_week25_features=False
)
week4_path = OUTPUT_DIR / 'early_warning_week4.csv'
week4_df.to_csv(week4_path, index=False)
print(f"\n✓ Saved: {week4_path}")

# Week 10
week10_df = build_warning_dataset(
    cutoff_day=WEEK10_CUTOFF,
    include_week10_features=True,
    include_week25_features=False
)
week10_path = OUTPUT_DIR / 'mid_warning_week10.csv'
week10_df.to_csv(week10_path, index=False)
print(f"✓ Saved: {week10_path}")

# Week 25
week25_df = build_warning_dataset(
    cutoff_day=WEEK25_CUTOFF,
    include_week10_features=True,
    include_week25_features=True
)
week25_path = OUTPUT_DIR / 'late_warning_week25.csv'
week25_df.to_csv(week25_path, index=False)
print(f"✓ Saved: {week25_path}")

# Clustering
clustering_df = build_clustering_dataset()
clustering_path = OUTPUT_DIR / 'clustering_features.csv'
clustering_df.to_csv(clustering_path, index=False)
print(f"✓ Saved: {clustering_path}")

print("\n" + "="*60)
print("FEATURE ENGINEERING COMPLETE")
print("="*60)
print(f"\nGenerated 4 CSV files in {OUTPUT_DIR}/")
print(f"  1. early_warning_week4.csv    ({week4_df.shape[0]} rows × {week4_df.shape[1]} cols)")
print(f"  2. mid_warning_week10.csv     ({week10_df.shape[0]} rows × {week10_df.shape[1]} cols)")
print(f"  3. late_warning_week25.csv    ({week25_df.shape[0]} rows × {week25_df.shape[1]} cols)")
print(f"  4. clustering_features.csv    ({clustering_df.shape[0]} rows × {clustering_df.shape[1]} cols)")
