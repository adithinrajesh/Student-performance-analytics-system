## NOTES

- [STATIC] = default or fixed per student.
- [TIME] = recomputed using data available up to that warning checkpoint.
- Week 10 and Week 25 introduce NEW features that are not available or

========================================
WEEK 4 – EARLY WARNING (24 FEATURES)
========================================

## CATEGORY: DEMOGRAPHIC / CONTEXT [STATIC]

1. num_of_prev_attempts  
   - Source: studentInfo  
   - Description: Number of previous attempts at the module, indicating prior difficulty or repetition.

2. studied_credits  
   - Source: studentInfo  
   - Description: Current study load of the student, reflecting workload intensity.

3. highest_education  
   - Source: studentInfo  
   - Description: Highest education level on entry, a proxy for academic preparedness.

4. imd_band  
   - Source: studentInfo  
   - Description: Socioeconomic deprivation band based on residential area.

5. gender  
   - Source: studentInfo  
   - Description: Student-reported gender, included as a control variable for demographic differences.

6. age_band  
   - Source: studentInfo  
   - Description: Age group of the student at registration, capturing lifecycle and maturity effects.

7. disability  
   - Source: studentInfo  
   - Description: Indicator of declared disability status, included as a contextual control variable.

8. module  
   - Source: courses / studentInfo  
   - Description: One-hot encoded module identifier used to control for differences in module structure and difficulty.


## CATEGORY: REGISTRATION & INITIAL COMMITMENT

9. late_registration_flag  
   - Source: studentRegistration  
   - Description: Binary flag indicating registration after module start (positive registration date). [STATIC]

10. days_to_first_vle_access  
    - Source: studentVle + studentRegistration  
    - Description: Delay between registration and first recorded VLE activity. [TIME]


## CATEGORY: ENGAGEMENT VOLUME & SPREAD

11. active_weeks  
    - Source: studentVle  
    - Description: Number of distinct weeks with any recorded activity up to week 4. [TIME]

12. avg_clicks_per_active_week  
    - Source: studentVle  
    - Description: Average number of clicks during weeks in which the student was active. [TIME]

13. max_daily_clicks  
    - Source: studentVle  
    - Description: Maximum number of clicks recorded on a single day, capturing early cramming behaviour. [TIME]

14. days_since_last_activity  
    - Source: studentVle  
    - Description: Number of days since the most recent activity measured at week 4. [TIME]


## CATEGORY: EARLY TRAJECTORY

15. weekly_click_trend  
    - Source: studentVle  
    - Description: Linear trend of weekly engagement over the first four weeks. [TIME]

16. early_engagement_balance  
    - Source: studentVle  
    - Description: Ratio of engagement in later early weeks to earlier weeks, capturing early drop-off or ramp-up. [TIME]


## CATEGORY: ACTIVITY-TYPE MIX

17. forum_ratio  
    - Source: studentVle + vle  
    - Description: Proportion of forum-related interactions, reflecting help-seeking behaviour. [TIME]

18. oucontent_ratio  
    - Source: studentVle + vle  
    - Description: Proportion of interactions with core learning materials. [TIME]

19. quiz_ratio  
    - Source: studentVle + vle  
    - Description: Proportion of quiz and self-assessment interactions. [TIME]

20. resource_ratio  
    - Source: studentVle + vle  
    - Description: Proportion of supplementary resource usage. [TIME]

21. activity_types_used  
    - Source: studentVle + vle  
    - Description: Number of distinct activity types accessed, measuring breadth of engagement. [TIME]


## CATEGORY: EARLY ASSESSMENT BEHAVIOUR

22. due_assessments  
    - Source: assessments  
    - Description: Number of assessments due by week 4. [TIME]

23. submitted_assessments  
    - Source: studentAssessment  
    - Description: Number of early assessments submitted by the student. [TIME]

24. completion_rate  
    - Source: studentAssessment + assessments  
    - Description: Proportion of early assessments completed. [TIME]


========================================
ADDED IN WEEK 10 – MID WARNING (+5 NEW)
========================================

25. assessment_score_mean  
- Mean score of submitted assessments by week 10. [TIME]

26. assessment_submission_delay_mean  
- Average lateness or earliness of submissions, reflecting time-management behaviour. [TIME]

27. longest_inactive_streak  
- Longest gap (in days) with no recorded activity, indicating sustained disengagement. [TIME]


========================================
ADDED IN WEEK 25 – LATE WARNING (+5 NEW)
========================================

28. assessment_score_trend  
- Direction and magnitude of change in assessment performance over time. [TIME]

29. assessment_weight  
- Percentage contribution of assessments to final grade, used to contextualise performance and prioritisation. [STATIC per assessment]


========================================
ENGINE B (SUBSET / ALTERNATIVE MODEL)
========================================

days_to_first_vle_access  
avg_clicks_per_active_week  
weekly_click_trend  
forum_ratio  
activity_types_used  
due_assessments  
completion_rate  
assessment_score_mean  
assessment_submission_delay_mean  
longest_inactive_streak  
assessment_score_trend  
assessment_weight
