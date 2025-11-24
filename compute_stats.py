from pathlib import Path
import pandas as pd
import polars as pl
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from tqdm import tqdm
from scipy import stats

from src.utils.candidate_pathologies import load_candidate_pathologies, normalize_dashes


# ============================================================================
# DATA LOADING
# ============================================================================

def load_curriculums(curriculum_files: dict[str, Path]) -> dict[str, pd.DataFrame]:
    """Load curriculum files and normalize pathology names."""
    curriculums = {}
    for key, file in curriculum_files.items():
        df = pl.read_csv(file).to_pandas()
        # Lowercase pathology
        df["pathology"] = df["pathology"].str.lower()

        # Remove pathologies not in candidate pathologies
        all_pathologies = load_candidate_pathologies()
        df = df[df["pathology"].isin(all_pathologies)].reset_index(drop=True)

        # Standardize column names based on subspecialty
        if key == "neuro":
            # Neuro: 2 rotations in Y1, 1 in Y2, 1 in Y3
            df["Year 1 Num Cases"] = df[["Y 1 Num Cases", "Y 2 Num Cases"]].max(axis=1)
            df["Year 2 Num Cases"] = df["Y 3 Num Cases"]
            df["Year 3 Num Cases"] = df["Y 4 Num Cases"]
        elif key == "body":
            # Body: 3 rotations in Y1, 1 in Y2, 2 in Y3
            df["Year 1 Num Cases"] = df[["Y 1 Num Cases", "Y 2 Num Cases", "Y 3 Num Cases"]].max(axis=1)
            df["Year 2 Num Cases"] = df["Y 4 Num Cases"]
            df["Year 3 Num Cases"] = df[["Y 5 Num Cases", "Y 6 Num Cases"]].max(axis=1)
        else:
            # Other subspecialties: direct mapping
            df["Year 1 Num Cases"] = df["Y 1 Num Cases"]
            df["Year 2 Num Cases"] = df["Y 2 Num Cases"]
            df["Year 3 Num Cases"] = df["Y 3 Num Cases"]

        curriculums[key] = df

    return curriculums


def load_supplemented_reports(supplemented_file: Path) -> pd.DataFrame:
    """Load supplemented reports file."""
    df = pl.read_excel(supplemented_file, schema_overrides={"accession": pl.String}).to_pandas()
    df['report_created'] = pd.to_datetime(df['report_created'])

    # Split by vertical bar and explode into multiple rows
    df_expanded = df.assign(pathology=df['pathology'].str.split('|')).explode('pathology')

    # Optional: strip whitespace from each pathology
    df_expanded['pathology'] = df_expanded['pathology'].str.strip().str.lower()

    # Optional: reset the index
    df_expanded = df_expanded.reset_index(drop=True)

    # Remove parenthesis within the pathologies because we don't have them in the candidate lists
    # This way, we might recover some like anterior cruciate ligament (acl) tear which will be converted to
    # anterior cruciate ligament tear
    df_expanded['pathology'] = df_expanded['pathology'].str.replace(r'\s*\([^)]*\)', '', regex=True).str.strip()

    # Rename outdated pathologies before removing the ones that don't match any candidate pathology
    fixed_pathologies_file = "/Users/antonioverdone/Documents/NYU_Projects/AI 4 Resident Education/repos/ai4resident-paper-preparation/data/supplemented_reports/fixed_pathologies.xlsx"
    df_fixed = pd.read_excel(fixed_pathologies_file)
    # Clean MATCHED PATHOLOGY column in df_fixed
    df_fixed['MATCHED PATHOLOGY'] = df_fixed['MATCHED PATHOLOGY'].apply(
        lambda x: normalize_dashes(x) if pd.notna(x) and x != '' else x
    )
    replacement_dict = \
        df_fixed[df_fixed['MATCHED PATHOLOGY'].notna() & (df_fixed['MATCHED PATHOLOGY'] != '')].set_index(
            'WRONG PATHOLOGIES')['MATCHED PATHOLOGY'].to_dict()
    df_expanded['pathology'] = df_expanded['pathology'].replace(replacement_dict)

    # Remove generated pathologies by GPT if they are not in the list of candidate pathologies
    # Step 1: Convert pathologies not in all_pathologies to None
    all_pathologies = load_candidate_pathologies()
    df_expanded['pathology'] = df_expanded['pathology'].where(df_expanded['pathology'].isin(all_pathologies), None)

    # Step 2: Convert all None values to 'no findings'
    df_expanded['pathology'] = df_expanded['pathology'].fillna('no findings')

    # Step 3: Remove duplicates as some reports might have had multiple pathologies that were all converted to 'no findings'
    df_expanded = df_expanded.drop_duplicates().reset_index(drop=True)

    return df_expanded


def load_data(
        reports_file: Path,
        rotations_file: Path,
        curriculum_files: dict[str, Path],
        supplemented_file: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    """Load all required data files."""
    df_reports = pl.read_excel(reports_file, schema_overrides={"accession": pl.String}).to_pandas()
    df_rotations = pl.read_excel(rotations_file).to_pandas()
    curriculums = load_curriculums(curriculum_files)
    df_supplemented = load_supplemented_reports(supplemented_file)

    # Convert date columns to datetime
    df_reports['report_created'] = pd.to_datetime(df_reports['report_created'])
    df_rotations['start_date'] = pd.to_datetime(df_rotations['start_date'])
    df_rotations['end_date'] = pd.to_datetime(df_rotations['end_date'])

    return df_reports, df_rotations, curriculums, df_supplemented


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def combine_all_reports(df_reports: pd.DataFrame, df_supplemented: pd.DataFrame, output_file: Path) -> None:
    """Combines visage+gpt reports with supplemented reports into a single Excel file with origin column."""
    df_reports['origin'] = 'langone_visage'
    df_supplemented['origin'] = 'supplemented'

    # Concatenate both dataframes
    print("Concatenating all reports")
    df_all = pd.concat([df_reports, df_supplemented], ignore_index=True)

    # Save to Excel
    print(f"Saving all combined reports to {output_file}")
    df_all.to_excel(output_file, index=False)
    print(f"All reports saved to {output_file}")


def get_academic_year(date: datetime) -> int:
    """
    Get academic year from a date.
    Academic year starts July 1st.
    Example: July 1, 2022 - June 30, 2023 = Academic Year 2022
    """
    if date.month >= 7:
        return date.year
    else:
        return date.year - 1


def match_reports_to_rotations(df_reports: pd.DataFrame, df_rotations: pd.DataFrame,
                               desc: str = "Matching reports to rotations") -> pd.DataFrame:
    """
    Match each report to the corresponding rotation period to get resident year.
    Returns df_reports with additional columns: 'resident_year' and 'academic_year'.
    """
    matched_data = []

    for _, report in tqdm(df_reports.iterrows(), total=len(df_reports), desc=desc):
        resident_name = report['resident_name']
        report_date = report['report_created']

        # Find matching rotation
        rotation = df_rotations[
            (df_rotations['resident_name'] == resident_name) &
            (df_rotations['start_date'] <= report_date) &
            (df_rotations['end_date'] >= report_date)
            ]

        if len(rotation) > 0:
            resident_year = rotation.iloc[0]['year']
            academic_year = get_academic_year(report_date)

            report_dict = report.to_dict()
            report_dict['resident_year'] = resident_year
            report_dict['academic_year'] = academic_year
            matched_data.append(report_dict)

    return pd.DataFrame(matched_data)


def save_plot(fig, output_dir: Path, filename: str):
    """
    Save plotly figure as both PNG (in output_dir) and HTML (in output_dir/interactive_plots).

    Args:
        fig: Plotly figure object
        output_dir: Base directory for saving
        filename: Filename without extension (e.g., 'my_plot')
    """
    # Create interactive_plots subdirectory
    interactive_dir = output_dir / 'interactive_plots'
    interactive_dir.mkdir(parents=True, exist_ok=True)

    # Save HTML in interactive_plots subfolder
    fig.write_html(interactive_dir / f'{filename}.html')

    # Save PNG in main folder
    fig.write_image(output_dir / f'{filename}.png')


# ============================================================================
# STATISTIC 1: Unique Pathologies per Resident
# ============================================================================

def calculate_unique_pathologies_per_resident(df_matched: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate number of unique pathologies per resident per subspecialty per residency year.
    Excludes linked cases and 'no findings' from the count.
    """
    # Filter out linked cases and 'no findings' before counting
    df_filtered = df_matched[(df_matched['linked'] != True) & (df_matched['pathology'] != 'no findings')]

    stats = df_filtered.groupby(
        ['resident_name', 'subspecialty', 'resident_year', 'academic_year']
    )['pathology'].nunique().reset_index()

    stats.rename(columns={'pathology': 'unique_pathologies'}, inplace=True)

    return stats


def plot_unique_pathologies(stats: pd.DataFrame, output_dir: Path, title_suffix: str = ""):
    """Create visualizations for unique pathologies statistic."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Heatmap by subspecialty and resident year
    subspecialties = stats['subspecialty'].unique()
    for subspecialty in tqdm(subspecialties, desc=f"Creating unique pathologies heatmaps{title_suffix}"):
        sub_data = stats[stats['subspecialty'] == subspecialty]

        pivot_data = sub_data.pivot_table(
            values='unique_pathologies',
            index='resident_name',
            columns=['resident_year', 'academic_year'],
            aggfunc='sum'
        )

        if len(pivot_data) == 0:
            continue

        fig = go.Figure(data=go.Heatmap(
            z=pivot_data.values,
            x=[f"R{year} (AY{ay})" for year, ay in pivot_data.columns],
            y=pivot_data.index,
            colorscale='Blues',
            text=pivot_data.values,
            texttemplate='%{text}',
            textfont={"size": 10}
        ))

        fig.update_layout(
            title=f'Unique Pathologies per Resident - {subspecialty.upper()}{title_suffix}',
            xaxis_title='Resident Year (Academic Year)',
            yaxis_title='Resident Name',
            height=max(400, len(pivot_data.index) * 30)
        )

        save_plot(fig, output_dir, f'unique_pathologies_{subspecialty}_heatmap')

    # Plot 2: Box plot by subspecialty and resident year
    fig = px.box(
        stats,
        x='resident_year',
        y='unique_pathologies',
        color='subspecialty',
        title=f'Distribution of Unique Pathologies by Resident Year and Subspecialty{title_suffix}',
        labels={'resident_year': 'Resident Year', 'unique_pathologies': 'Unique Pathologies'},
        points='all'
    )
    save_plot(fig, output_dir, 'unique_pathologies_distribution')


def save_unique_pathologies_table(stats: pd.DataFrame, output_dir: Path):
    """Save unique pathologies statistics to Excel."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Detailed table
    stats_sorted = stats.sort_values(['subspecialty', 'academic_year', 'resident_year', 'resident_name'])
    stats_sorted.to_excel(output_dir / 'unique_pathologies_detailed.xlsx', index=False)

    # Summary table by subspecialty and year
    summary = stats.groupby(['subspecialty', 'resident_year', 'academic_year']).agg({
        'unique_pathologies': ['mean', 'median', 'std', 'min', 'max', 'count']
    }).reset_index()
    summary.columns = ['subspecialty', 'resident_year', 'academic_year', 'mean', 'median', 'std', 'min', 'max',
                       'n_residents']
    summary.to_excel(output_dir / 'unique_pathologies_summary.xlsx', index=False)


# ============================================================================
# STATISTIC 2: Pathologies Meeting Target
# ============================================================================

def calculate_pathologies_meeting_target(
        df_matched: pd.DataFrame,
        curriculums: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """
    Calculate number of pathologies meeting target minimum per resident.
    Uses cumulative counts from year 1 through current year.
    Excludes linked cases from the count.
    """
    # Filter out linked cases
    df_matched = df_matched[df_matched['linked'] != True]

    results = []

    grouped = list(df_matched.groupby(['resident_name', 'subspecialty', 'resident_year', 'academic_year']))

    for _, report_group in tqdm(grouped, desc="Calculating pathologies meeting target"):
        resident_name = report_group['resident_name'].iloc[0]
        subspecialty = report_group['subspecialty'].iloc[0]
        current_year = report_group['resident_year'].iloc[0]
        academic_year = report_group['academic_year'].iloc[0]

        # Get curriculum for this subspecialty
        if subspecialty not in curriculums:
            continue

        curriculum = curriculums[subspecialty]

        # Get target column name
        target_col = f'Year {current_year} Num Cases'
        if target_col not in curriculum.columns:
            continue

        # Count pathology occurrences CUMULATIVELY (from year 1 to current year)
        cumulative_reports = df_matched[
            (df_matched['resident_name'] == resident_name) &
            (df_matched['subspecialty'] == subspecialty) &
            (df_matched['resident_year'] <= current_year)
            ]

        pathology_counts = cumulative_reports['pathology'].value_counts()

        # Check which pathologies meet target
        pathologies_meeting_target = 0

        for _, curr_row in curriculum.iterrows():
            pathology = curr_row['pathology']
            target = curr_row[target_col]

            # Only consider pathologies with target > 0
            if pd.notna(target) and target > 0:
                actual_count = pathology_counts.get(pathology, 0)
                if actual_count >= target:
                    pathologies_meeting_target += 1

        results.append({
            'resident_name': resident_name,
            'subspecialty': subspecialty,
            'resident_year': current_year,
            'academic_year': academic_year,
            'pathologies_meeting_target': pathologies_meeting_target
        })

    return pd.DataFrame(results)


def plot_pathologies_meeting_target(stats: pd.DataFrame, output_dir: Path, title_suffix: str = ""):
    """Create visualizations for pathologies meeting target statistic."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Bar chart by subspecialty and resident year
    summary = stats.groupby(['subspecialty', 'resident_year', 'academic_year']).agg({
        'pathologies_meeting_target': 'mean'
    }).reset_index()

    fig = px.bar(
        summary,
        x='resident_year',
        y='pathologies_meeting_target',
        color='subspecialty',
        facet_col='academic_year',
        title=f'Average Pathologies Meeting Target by Year{title_suffix}',
        labels={'resident_year': 'Resident Year', 'pathologies_meeting_target': 'Avg Pathologies Meeting Target'},
        barmode='group'
    )
    save_plot(fig, output_dir, 'pathologies_meeting_target_by_year')

    # Plot 2: Heatmap by subspecialty
    subspecialties = stats['subspecialty'].unique()
    for subspecialty in tqdm(subspecialties, desc=f"Creating pathologies meeting target heatmaps{title_suffix}"):
        sub_data = stats[stats['subspecialty'] == subspecialty]

        pivot_data = sub_data.pivot_table(
            values='pathologies_meeting_target',
            index='resident_name',
            columns=['resident_year', 'academic_year'],
            aggfunc='sum'
        )

        if len(pivot_data) == 0:
            continue

        fig = go.Figure(data=go.Heatmap(
            z=pivot_data.values,
            x=[f"R{year} (AY{ay})" for year, ay in pivot_data.columns],
            y=pivot_data.index,
            colorscale='Greens',
            text=pivot_data.values,
            texttemplate='%{text}',
            textfont={"size": 10}
        ))

        fig.update_layout(
            title=f'Pathologies Meeting Target - {subspecialty.upper()}{title_suffix}',
            xaxis_title='Resident Year (Academic Year)',
            yaxis_title='Resident Name',
            height=max(400, len(pivot_data.index) * 30)
        )

        save_plot(fig, output_dir, f'pathologies_meeting_target_{subspecialty}_heatmap')


def save_pathologies_meeting_target_table(stats: pd.DataFrame, output_dir: Path):
    """Save pathologies meeting target statistics to Excel."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Detailed table
    stats_sorted = stats.sort_values(['subspecialty', 'academic_year', 'resident_year', 'resident_name'])
    stats_sorted.to_excel(output_dir / 'pathologies_meeting_target_detailed.xlsx', index=False)

    # Summary table
    summary = stats.groupby(['subspecialty', 'resident_year', 'academic_year']).agg({
        'pathologies_meeting_target': ['mean', 'median', 'std', 'min', 'max']
    }).reset_index()
    summary.columns = ['subspecialty', 'resident_year', 'academic_year', 'mean', 'median', 'std', 'min', 'max']
    summary.to_excel(output_dir / 'pathologies_meeting_target_summary.xlsx', index=False)


# ============================================================================
# STATISTIC 3: Number of Reports per Resident
# ============================================================================

def calculate_reports_per_resident(df_matched: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate number of reports interpreted per resident per subspecialty per residency year.
    """
    stats = df_matched.groupby(
        ['resident_name', 'subspecialty', 'resident_year', 'academic_year']
    )['accession'].nunique().reset_index()

    stats.rename(columns={'accession': 'num_reports'}, inplace=True)

    return stats


def plot_reports_per_resident(stats: pd.DataFrame, output_dir: Path, title_suffix: str = ""):
    """Create visualizations for number of reports statistic."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Box plot by subspecialty and resident year
    fig = px.box(
        stats,
        x='resident_year',
        y='num_reports',
        color='subspecialty',
        title=f'Distribution of Number of Reports by Resident Year and Subspecialty{title_suffix}',
        labels={'resident_year': 'Resident Year', 'num_reports': 'Number of Reports'},
        points='all'
    )
    save_plot(fig, output_dir, 'num_reports_distribution')

    # Plot 2: Line chart showing trends over academic years
    summary = stats.groupby(['subspecialty', 'resident_year', 'academic_year']).agg({
        'num_reports': 'mean'
    }).reset_index()

    fig = px.line(
        summary,
        x='academic_year',
        y='num_reports',
        color='subspecialty',
        line_dash='resident_year',
        title=f'Average Number of Reports Over Academic Years{title_suffix}',
        labels={'academic_year': 'Academic Year', 'num_reports': 'Avg Number of Reports'},
        markers=True
    )
    save_plot(fig, output_dir, 'num_reports_trends')

    # Plot 3: Heatmap by subspecialty
    subspecialties = stats['subspecialty'].unique()
    for subspecialty in tqdm(subspecialties, desc=f"Creating number of reports heatmaps{title_suffix}"):
        sub_data = stats[stats['subspecialty'] == subspecialty]

        pivot_data = sub_data.pivot_table(
            values='num_reports',
            index='resident_name',
            columns=['resident_year', 'academic_year'],
            aggfunc='sum'
        )

        if len(pivot_data) == 0:
            continue

        fig = go.Figure(data=go.Heatmap(
            z=pivot_data.values,
            x=[f"R{year} (AY{ay})" for year, ay in pivot_data.columns],
            y=pivot_data.index,
            colorscale='Oranges',
            text=pivot_data.values,
            texttemplate='%{text}',
            textfont={"size": 10}
        ))

        fig.update_layout(
            title=f'Number of Reports per Resident - {subspecialty.upper()}{title_suffix}',
            xaxis_title='Resident Year (Academic Year)',
            yaxis_title='Resident Name',
            height=max(400, len(pivot_data.index) * 30)
        )

        save_plot(fig, output_dir, f'num_reports_{subspecialty}_heatmap')


def save_reports_per_resident_table(stats: pd.DataFrame, output_dir: Path):
    """Save number of reports statistics to Excel."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Detailed table
    stats_sorted = stats.sort_values(['subspecialty', 'academic_year', 'resident_year', 'resident_name'])
    stats_sorted.to_excel(output_dir / 'num_reports_detailed.xlsx', index=False)

    # Summary table
    summary = stats.groupby(['subspecialty', 'resident_year', 'academic_year']).agg({
        'num_reports': ['mean', 'median', 'std', 'min', 'max', 'sum']
    }).reset_index()
    summary.columns = ['subspecialty', 'resident_year', 'academic_year', 'mean', 'median', 'std', 'min', 'max', 'total']
    summary.to_excel(output_dir / 'num_reports_summary.xlsx', index=False)


# ============================================================================
# STATISTIC 4: Time to Exposure
# ============================================================================

def calculate_time_to_exposure(df_matched: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate time to exposure: number of applicable cases before first seeing a pathology.
    Returns both per-resident and average statistics.
    Excludes linked cases from the count.
    """
    # Filter out linked cases and empty pathologies
    df_matched = df_matched[df_matched['linked'] != True]

    per_resident_results = []

    # Group by resident, subspecialty, and resident year
    grouped = list(df_matched.groupby(['resident_name', 'subspecialty', 'resident_year']))

    for (resident_name, subspecialty, resident_year), group in tqdm(grouped, desc="Calculating time to exposure"):
        # Sort by report date
        group_sorted = group.sort_values('report_created')

        # Get unique reports (by accession)
        reports = group_sorted.drop_duplicates(subset='accession').copy()
        reports['report_number'] = range(1, len(reports) + 1)

        # Track which pathologies have been seen
        seen_pathologies = set()

        # For each report, check for new pathologies
        for idx, report in reports.iterrows():
            pathologies_in_report = group_sorted[
                group_sorted['accession'] == report['accession']
                ]['pathology'].unique()

            for pathology in pathologies_in_report:
                if pathology not in seen_pathologies:
                    # This is the first time seeing this pathology
                    per_resident_results.append({
                        'resident_name': resident_name,
                        'subspecialty': subspecialty,
                        'resident_year': resident_year,
                        'pathology': pathology,
                        'reports_before_exposure': report['report_number'] - 1,
                        'first_exposure_date': report['report_created']
                    })
                    seen_pathologies.add(pathology)

    per_resident_df = pd.DataFrame(per_resident_results)

    # Calculate average time to exposure across all residents
    if len(per_resident_df) > 0:
        avg_exposure_df = per_resident_df.groupby(['subspecialty', 'pathology']).agg({
            'reports_before_exposure': ['mean', 'median', 'std', 'min', 'max', 'count']
        }).reset_index()
        avg_exposure_df.columns = ['subspecialty', 'pathology', 'mean_reports', 'median_reports', 'std_reports',
                                   'min_reports', 'max_reports', 'n_residents']
    else:
        avg_exposure_df = pd.DataFrame()

    return per_resident_df, avg_exposure_df


def calculate_pathologies_never_seen(
        df_matched: pd.DataFrame,
        curriculums: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculate which pathologies from the curriculum were never seen by each resident.
    Returns both detailed per-resident data and summary statistics.
    """
    # Filter out linked cases
    df_matched = df_matched[df_matched['linked'] != True]

    results = []

    # Group by resident, subspecialty, and resident year
    grouped = list(df_matched.groupby(['resident_name', 'subspecialty', 'resident_year']))

    for (resident_name, subspecialty, resident_year), group in tqdm(grouped, desc="Calculating pathologies never seen"):
        # Get curriculum for this subspecialty
        if subspecialty not in curriculums:
            continue

        curriculum = curriculums[subspecialty]

        # Get all pathologies from curriculum
        curriculum_pathologies = set(curriculum['pathology'].unique())

        # Get pathologies this resident actually saw (excluding 'no findings')
        seen_pathologies = set(group[group['pathology'] != 'no findings']['pathology'].unique())

        # Calculate never seen pathologies
        never_seen = curriculum_pathologies - seen_pathologies

        # Get academic year (using first report date in the group)
        academic_year = get_academic_year(group['report_created'].iloc[0])

        # Get total number of reports read
        num_reports = group['accession'].nunique()

        # Record each never-seen pathology as a separate row
        for pathology in never_seen:
            results.append({
                'resident_name': resident_name,
                'subspecialty': subspecialty,
                'resident_year': resident_year,
                'academic_year': academic_year,
                'pathology': pathology,
                'num_reports_read': num_reports
            })

    # Create detailed dataframe
    never_seen_df = pd.DataFrame(results)

    # Create summary statistics
    if len(never_seen_df) > 0:
        # Summary by pathology: how many residents never saw each pathology
        summary_by_pathology = never_seen_df.groupby(['subspecialty', 'pathology', 'resident_year']).agg({
            'resident_name': 'count'
        }).reset_index()
        summary_by_pathology.rename(columns={'resident_name': 'num_residents_never_saw'}, inplace=True)

        # Get total number of residents per subspecialty/year for percentage calculation
        total_residents = df_matched.groupby(['subspecialty', 'resident_year'])['resident_name'].nunique().reset_index()
        total_residents.rename(columns={'resident_name': 'total_residents'}, inplace=True)

        summary_by_pathology = summary_by_pathology.merge(
            total_residents,
            on=['subspecialty', 'resident_year'],
            how='left'
        )
        summary_by_pathology['percentage_never_saw'] = (
                summary_by_pathology['num_residents_never_saw'] / summary_by_pathology['total_residents'] * 100
        )

        # Sort by percentage (most commonly missed pathologies first)
        summary_by_pathology = summary_by_pathology.sort_values(
            ['subspecialty', 'resident_year', 'percentage_never_saw'],
            ascending=[True, True, False]
        )
    else:
        summary_by_pathology = pd.DataFrame()

    return never_seen_df, summary_by_pathology


def save_pathologies_never_seen_tables(
        never_seen_df: pd.DataFrame,
        summary_df: pd.DataFrame,
        output_dir: Path
):
    """Save pathologies never seen statistics to Excel."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(never_seen_df) > 0:
        # Detailed table: which pathologies each resident never saw
        never_seen_sorted = never_seen_df.sort_values(
            ['subspecialty', 'academic_year', 'resident_year', 'resident_name', 'pathology']
        )
        never_seen_sorted.to_excel(output_dir / 'pathologies_never_seen_detailed.xlsx', index=False)

        # Count of never-seen pathologies per resident
        count_per_resident = never_seen_df.groupby([
            'resident_name', 'subspecialty', 'resident_year', 'academic_year'
        ]).agg({
            'pathology': 'count',
            'num_reports_read': 'first'
        }).reset_index()
        count_per_resident.rename(columns={'pathology': 'num_pathologies_never_seen'}, inplace=True)
        count_per_resident = count_per_resident.sort_values(
            ['subspecialty', 'academic_year', 'resident_year', 'resident_name']
        )
        count_per_resident.to_excel(output_dir / 'pathologies_never_seen_count_per_resident.xlsx', index=False)

    if len(summary_df) > 0:
        # Summary table: how many residents never saw each pathology
        summary_df.to_excel(output_dir / 'pathologies_never_seen_summary_by_pathology.xlsx', index=False)


def plot_time_to_exposure(per_resident_df: pd.DataFrame, avg_exposure_df: pd.DataFrame, output_dir: Path,
                          title_suffix: str = ""):
    """Create visualizations for time to exposure statistic."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(avg_exposure_df) == 0:
        return

    # Plot 1: Top pathologies with longest time to exposure (by subspecialty)
    subspecialties = avg_exposure_df['subspecialty'].unique()
    for subspecialty in tqdm(subspecialties, desc=f"Creating time to exposure plots{title_suffix}"):
        sub_data = avg_exposure_df[avg_exposure_df['subspecialty'] == subspecialty].copy()
        sub_data = sub_data.sort_values('mean_reports', ascending=False).head(20)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=sub_data['pathology'],
            x=sub_data['mean_reports'],
            orientation='h',
            error_x=dict(type='data', array=sub_data['std_reports']),
            text=sub_data['mean_reports'].round(1),
            textposition='outside'
        ))

        fig.update_layout(
            title=f'Top 20 Pathologies by Time to Exposure - {subspecialty.upper()}{title_suffix}',
            xaxis_title='Average Reports Before First Exposure',
            yaxis_title='Pathology',
            height=max(500, len(sub_data) * 25),
            showlegend=False
        )

        save_plot(fig, output_dir, f'time_to_exposure_{subspecialty}_top20')

    # Plot 2: Distribution of time to exposure across all pathologies
    fig = px.box(
        avg_exposure_df,
        x='subspecialty',
        y='mean_reports',
        title=f'Distribution of Average Time to Exposure by Subspecialty{title_suffix}',
        labels={'subspecialty': 'Subspecialty', 'mean_reports': 'Average Reports Before Exposure'},
        points='all'
    )
    save_plot(fig, output_dir, 'time_to_exposure_distribution')

    # Plot 3: Histogram of time to exposure for each subspecialty
    for subspecialty in tqdm(per_resident_df['subspecialty'].unique(),
                             desc=f"Creating time to exposure histograms{title_suffix}"):
        sub_data = per_resident_df[per_resident_df['subspecialty'] == subspecialty]

        fig = px.histogram(
            sub_data,
            x='reports_before_exposure',
            title=f'Distribution of Reports Before Exposure - {subspecialty.upper()}{title_suffix}',
            labels={'reports_before_exposure': 'Reports Before Exposure'},
            nbins=50
        )
        save_plot(fig, output_dir, f'time_to_exposure_{subspecialty}_histogram')


def save_time_to_exposure_table(per_resident_df: pd.DataFrame, avg_exposure_df: pd.DataFrame, output_dir: Path):
    """Save time to exposure statistics to Excel."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(per_resident_df) > 0:
        # Per-resident table
        per_resident_sorted = per_resident_df.sort_values(
            ['subspecialty', 'resident_name', 'reports_before_exposure'],
            ascending=[True, True, False]
        )
        per_resident_sorted.to_excel(output_dir / 'time_to_exposure_per_resident.xlsx', index=False)

    if len(avg_exposure_df) > 0:
        # Average table
        avg_sorted = avg_exposure_df.sort_values(['subspecialty', 'mean_reports'], ascending=[True, False])
        avg_sorted.to_excel(output_dir / 'time_to_exposure_average.xlsx', index=False)


# ============================================================================
# STATISTICAL TESTS
# ============================================================================

def run_statistical_tests(group1_data, group2_data, test_name, variable_name, group1_label, group2_label):
    """
    Run Mann-Whitney U test, Independent samples t-test, and normality tests.
    Returns a dictionary with test results.
    """
    # Remove NaN values
    group1 = group1_data.dropna()
    group2 = group2_data.dropna()

    if len(group1) == 0 or len(group2) == 0:
        return None

    # Calculate descriptive statistics including IQR
    results = {
        'test_name': test_name,
        'variable': variable_name,
        'group1_label': group1_label,
        'group1_n': len(group1),
        'group1_mean': group1.mean(),
        'group1_median': group1.median(),
        'group1_std': group1.std(),
        'group1_q1': group1.quantile(0.25),
        'group1_q3': group1.quantile(0.75),
        'group1_iqr': group1.quantile(0.75) - group1.quantile(0.25),
        'group2_label': group2_label,
        'group2_n': len(group2),
        'group2_mean': group2.mean(),
        'group2_median': group2.median(),
        'group2_std': group2.std(),
        'group2_q1': group2.quantile(0.25),
        'group2_q3': group2.quantile(0.75),
        'group2_iqr': group2.quantile(0.75) - group2.quantile(0.25),
        'mean_difference': group2.mean() - group1.mean(),
        'median_difference': group2.median() - group1.median(),
    }

    # Shapiro-Wilk normality test (for sample sizes <= 5000)
    try:
        if len(group1) <= 5000:
            shapiro_stat1, shapiro_p1 = stats.shapiro(group1)
            results['group1_shapiro_statistic'] = shapiro_stat1
            results['group1_shapiro_p_value'] = shapiro_p1
        else:
            results['group1_shapiro_statistic'] = None
            results['group1_shapiro_p_value'] = None
            results['group1_shapiro_note'] = 'Sample size > 5000'
    except Exception as e:
        results['group1_shapiro_statistic'] = None
        results['group1_shapiro_p_value'] = None
        results['group1_shapiro_error'] = str(e)

    try:
        if len(group2) <= 5000:
            shapiro_stat2, shapiro_p2 = stats.shapiro(group2)
            results['group2_shapiro_statistic'] = shapiro_stat2
            results['group2_shapiro_p_value'] = shapiro_p2
        else:
            results['group2_shapiro_statistic'] = None
            results['group2_shapiro_p_value'] = None
            results['group2_shapiro_note'] = 'Sample size > 5000'
    except Exception as e:
        results['group2_shapiro_statistic'] = None
        results['group2_shapiro_p_value'] = None
        results['group2_shapiro_error'] = str(e)

    # Kolmogorov-Smirnov normality test
    try:
        # KS test against normal distribution
        ks_stat1, ks_p1 = stats.kstest(group1, 'norm', args=(group1.mean(), group1.std()))
        results['group1_ks_statistic'] = ks_stat1
        results['group1_ks_p_value'] = ks_p1
    except Exception as e:
        results['group1_ks_statistic'] = None
        results['group1_ks_p_value'] = None
        results['group1_ks_error'] = str(e)

    try:
        ks_stat2, ks_p2 = stats.kstest(group2, 'norm', args=(group2.mean(), group2.std()))
        results['group2_ks_statistic'] = ks_stat2
        results['group2_ks_p_value'] = ks_p2
    except Exception as e:
        results['group2_ks_statistic'] = None
        results['group2_ks_p_value'] = None
        results['group2_ks_error'] = str(e)

    # Mann-Whitney U test
    try:
        mannwhitney_stat, mannwhitney_p = stats.mannwhitneyu(group1, group2, alternative='two-sided')
        results['mannwhitney_u_statistic'] = mannwhitney_stat
        results['mannwhitney_p_value'] = mannwhitney_p
    except Exception as e:
        results['mannwhitney_u_statistic'] = None
        results['mannwhitney_p_value'] = None
        results['mannwhitney_error'] = str(e)

    # Independent samples t-test
    try:
        ttest_stat, ttest_p = stats.ttest_ind(group1, group2)
        results['ttest_statistic'] = ttest_stat
        results['ttest_p_value'] = ttest_p
    except Exception as e:
        results['ttest_statistic'] = None
        results['ttest_p_value'] = None
        results['ttest_error'] = str(e)

    return results


def statistical_test_1(per_resident_combined: pd.DataFrame, output_dir: Path):
    """
    Test 1: Compare reports_before_exposure for R1 residents
    between AY 2022 (2022-07-01 to 2023-06-30) and AY 2024 (2024-07-01 to 2025-06-30)
    Runs separate tests for each subspecialty-pathology combination.
    """
    print(
        "\nRunning Statistical Test 1: Time to Exposure (R1 residents, AY 2022 vs 2024, per subspecialty and pathology)...")

    # Filter for resident_year = 1
    df_r1 = per_resident_combined[per_resident_combined['resident_year'] == 1].copy()

    # Filter for date ranges
    df_2022 = df_r1[
        (df_r1['first_exposure_date'] >= '2022-07-01') &
        (df_r1['first_exposure_date'] <= '2023-06-30')
        ]

    df_2024 = df_r1[
        (df_r1['first_exposure_date'] >= '2024-07-01') &
        (df_r1['first_exposure_date'] <= '2025-06-30')
        ]

    # Get all unique subspecialty-pathology combinations
    all_combinations_2022 = df_2022[['subspecialty', 'pathology']].drop_duplicates()
    all_combinations_2024 = df_2024[['subspecialty', 'pathology']].drop_duplicates()
    all_combinations = pd.concat([all_combinations_2022, all_combinations_2024]).drop_duplicates()

    all_results = []

    for _, row in tqdm(all_combinations.iterrows(), total=len(all_combinations),
                       desc="Testing subspecialty-pathology combinations"):
        subspecialty = row['subspecialty']
        pathology = row['pathology']

        group1 = df_2022[
            (df_2022['subspecialty'] == subspecialty) &
            (df_2022['pathology'] == pathology)
            ]['reports_before_exposure']

        group2 = df_2024[
            (df_2024['subspecialty'] == subspecialty) &
            (df_2024['pathology'] == pathology)
            ]['reports_before_exposure']

        results = run_statistical_tests(
            group1, group2,
            f'Test 1: {subspecialty} - {pathology}',
            'reports_before_exposure',
            'AY 2022 (Jul 2022 - Jun 2023)',
            'AY 2024 (Jul 2024 - Jun 2025)'
        )

        if results:
            results['subspecialty'] = subspecialty
            results['pathology'] = pathology
            all_results.append(results)

    if all_results:
        results_df = pd.DataFrame(all_results)
        # Reorder columns to put subspecialty and pathology first
        cols = ['subspecialty', 'pathology'] + [col for col in results_df.columns if
                                                col not in ['subspecialty', 'pathology']]
        results_df = results_df[cols]

        # Sort by subspecialty, then by p-value (Mann-Whitney)
        results_df = results_df.sort_values(['subspecialty', 'mannwhitney_p_value'])

        results_df.to_excel(output_dir / 'test1_time_to_exposure_r1_per_subspecialty_pathology.xlsx', index=False)

        print(f"\n  Analyzed {len(all_results)} subspecialty-pathology combinations")
        print(f"  Combinations with significant differences (p<0.05, Mann-Whitney):")
        significant = results_df[results_df['mannwhitney_p_value'] < 0.05]
        if len(significant) > 0:
            for _, row in significant.head(10).iterrows():
                print(f"    - {row['subspecialty']} / {row['pathology']}: p={row['mannwhitney_p_value']:.4f}, "
                      f"median diff={row['median_difference']:.2f}")
        else:
            print("    None found")
    else:
        print("  Insufficient data for Test 1")


def statistical_test_2(stats1_combined: pd.DataFrame, output_dir: Path):
    """
    Test 2: Compare unique_pathologies in COMBINED data
    between academic_year 2022 and 2024
    Grouped by subspecialty and resident_year.
    """
    print(
        "\nRunning Statistical Test 2: Unique Pathologies (Combined, AY 2022 vs 2024, per subspecialty and resident year)...")

    # Get all unique subspecialty-resident_year combinations
    all_combinations = stats1_combined[['subspecialty', 'resident_year']].drop_duplicates()

    all_results = []

    for _, row in tqdm(all_combinations.iterrows(), total=len(all_combinations),
                       desc="Testing subspecialty-year combinations"):
        subspecialty = row['subspecialty']
        resident_year = row['resident_year']

        group1 = stats1_combined[
            (stats1_combined['subspecialty'] == subspecialty) &
            (stats1_combined['resident_year'] == resident_year) &
            (stats1_combined['academic_year'] == 2022)
            ]['unique_pathologies']

        group2 = stats1_combined[
            (stats1_combined['subspecialty'] == subspecialty) &
            (stats1_combined['resident_year'] == resident_year) &
            (stats1_combined['academic_year'] == 2024)
            ]['unique_pathologies']

        results = run_statistical_tests(
            group1, group2,
            f'Test 2: {subspecialty} R{resident_year}',
            'unique_pathologies',
            'AY 2022',
            'AY 2024'
        )

        if results:
            results['subspecialty'] = subspecialty
            results['resident_year'] = resident_year
            all_results.append(results)

    if all_results:
        results_df = pd.DataFrame(all_results)
        # Reorder columns
        cols = ['subspecialty', 'resident_year'] + [col for col in results_df.columns if
                                                    col not in ['subspecialty', 'resident_year']]
        results_df = results_df[cols]

        # Sort by subspecialty and resident_year
        results_df = results_df.sort_values(['subspecialty', 'resident_year'])

        results_df.to_excel(output_dir / 'test2_unique_pathologies_combined_by_subspecialty_year.xlsx', index=False)

        print(f"\n  Analyzed {len(all_results)} subspecialty-year combinations")
        print(f"  Combinations with significant differences (p<0.05, Mann-Whitney):")
        significant = results_df[results_df['mannwhitney_p_value'] < 0.05]
        if len(significant) > 0:
            for _, row in significant.iterrows():
                print(f"    - {row['subspecialty']} R{row['resident_year']}: p={row['mannwhitney_p_value']:.4f}, "
                      f"median diff={row['median_difference']:.2f}")
        else:
            print("    None found")
    else:
        print("  Insufficient data for Test 2")


def statistical_test_3(stats2_combined: pd.DataFrame, curriculums: dict[str, pd.DataFrame], output_dir: Path):
    """
    Test 3: Compare pathologies_meeting_target (absolute and percentage) in COMBINED data
    between academic_year 2022 and 2024
    Grouped by subspecialty and resident_year.
    """
    print(
        "\nRunning Statistical Test 3: Pathologies Meeting Target (Combined, AY 2022 vs 2024, per subspecialty and resident year)...")

    # Add max_possible column based on subspecialty and resident_year
    def get_max_possible(row):
        subspecialty = row['subspecialty']
        resident_year = row['resident_year']

        if subspecialty not in curriculums:
            return None

        curriculum = curriculums[subspecialty]
        target_col = f'Year {resident_year} Num Cases'

        if target_col not in curriculum.columns:
            return None

        # Count pathologies with target > 0
        max_possible = curriculum[curriculum[target_col] > 0][target_col].count()
        return max_possible

    stats2_with_max = stats2_combined.copy()
    stats2_with_max['max_possible'] = stats2_with_max.apply(get_max_possible, axis=1)
    stats2_with_max['percentage_meeting_target'] = (
            stats2_with_max['pathologies_meeting_target'] / stats2_with_max['max_possible'] * 100
    )

    # Get all unique subspecialty-resident_year combinations
    all_combinations = stats2_with_max[['subspecialty', 'resident_year']].drop_duplicates()

    all_results = []

    for _, row in tqdm(all_combinations.iterrows(), total=len(all_combinations),
                       desc="Testing subspecialty-year combinations"):
        subspecialty = row['subspecialty']
        resident_year = row['resident_year']

        # Test on absolute values
        group1_abs = stats2_with_max[
            (stats2_with_max['subspecialty'] == subspecialty) &
            (stats2_with_max['resident_year'] == resident_year) &
            (stats2_with_max['academic_year'] == 2022)
            ]['pathologies_meeting_target']

        group2_abs = stats2_with_max[
            (stats2_with_max['subspecialty'] == subspecialty) &
            (stats2_with_max['resident_year'] == resident_year) &
            (stats2_with_max['academic_year'] == 2024)
            ]['pathologies_meeting_target']

        results_abs = run_statistical_tests(
            group1_abs, group2_abs,
            f'Test 3a: {subspecialty} R{resident_year} (Absolute)',
            'pathologies_meeting_target',
            'AY 2022',
            'AY 2024'
        )

        # Test on percentages
        group1_pct = stats2_with_max[
            (stats2_with_max['subspecialty'] == subspecialty) &
            (stats2_with_max['resident_year'] == resident_year) &
            (stats2_with_max['academic_year'] == 2022)
            ]['percentage_meeting_target'].dropna()

        group2_pct = stats2_with_max[
            (stats2_with_max['subspecialty'] == subspecialty) &
            (stats2_with_max['resident_year'] == resident_year) &
            (stats2_with_max['academic_year'] == 2024)
            ]['percentage_meeting_target'].dropna()

        results_pct = run_statistical_tests(
            group1_pct, group2_pct,
            f'Test 3b: {subspecialty} R{resident_year} (Percentage)',
            'percentage_meeting_target',
            'AY 2022',
            'AY 2024'
        )

        if results_abs:
            results_abs['subspecialty'] = subspecialty
            results_abs['resident_year'] = resident_year
            results_abs['metric'] = 'absolute'
            all_results.append(results_abs)

        if results_pct:
            results_pct['subspecialty'] = subspecialty
            results_pct['resident_year'] = resident_year
            results_pct['metric'] = 'percentage'
            all_results.append(results_pct)

    if all_results:
        results_df = pd.DataFrame(all_results)
        # Reorder columns
        cols = ['subspecialty', 'resident_year', 'metric'] + [col for col in results_df.columns if
                                                              col not in ['subspecialty', 'resident_year', 'metric']]
        results_df = results_df[cols]

        # Sort by subspecialty, resident_year, and metric
        results_df = results_df.sort_values(['subspecialty', 'resident_year', 'metric'])

        results_df.to_excel(output_dir / 'test3_pathologies_meeting_target_by_subspecialty_year.xlsx', index=False)

        print(f"\n  Analyzed {len(all_combinations)} subspecialty-year combinations (both absolute and percentage)")
        print(f"  Combinations with significant differences (p<0.05, Mann-Whitney):")
        significant = results_df[results_df['mannwhitney_p_value'] < 0.05]
        if len(significant) > 0:
            for _, row in significant.head(10).iterrows():
                print(f"    - {row['subspecialty']} R{row['resident_year']} ({row['metric']}): "
                      f"p={row['mannwhitney_p_value']:.4f}, median diff={row['median_difference']:.2f}")
        else:
            print("    None found")
    else:
        print("  Insufficient data for Test 3")


def statistical_test_4(stats3_live: pd.DataFrame, output_dir: Path):
    """
    Test 4: Compare num_reports in LIVE data
    between academic_year 2022 and 2024
    Grouped by subspecialty and resident_year.
    """
    print(
        "\nRunning Statistical Test 4: Number of Reports (Live, AY 2022 vs 2024, per subspecialty and resident year)...")

    # Get all unique subspecialty-resident_year combinations
    all_combinations = stats3_live[['subspecialty', 'resident_year']].drop_duplicates()

    all_results = []

    for _, row in tqdm(all_combinations.iterrows(), total=len(all_combinations),
                       desc="Testing subspecialty-year combinations"):
        subspecialty = row['subspecialty']
        resident_year = row['resident_year']

        group1 = stats3_live[
            (stats3_live['subspecialty'] == subspecialty) &
            (stats3_live['resident_year'] == resident_year) &
            (stats3_live['academic_year'] == 2022)
            ]['num_reports']

        group2 = stats3_live[
            (stats3_live['subspecialty'] == subspecialty) &
            (stats3_live['resident_year'] == resident_year) &
            (stats3_live['academic_year'] == 2024)
            ]['num_reports']

        results = run_statistical_tests(
            group1, group2,
            f'Test 4: {subspecialty} R{resident_year}',
            'num_reports',
            'AY 2022',
            'AY 2024'
        )

        if results:
            results['subspecialty'] = subspecialty
            results['resident_year'] = resident_year
            all_results.append(results)

    if all_results:
        results_df = pd.DataFrame(all_results)
        # Reorder columns
        cols = ['subspecialty', 'resident_year'] + [col for col in results_df.columns if
                                                    col not in ['subspecialty', 'resident_year']]
        results_df = results_df[cols]

        # Sort by subspecialty and resident_year
        results_df = results_df.sort_values(['subspecialty', 'resident_year'])

        results_df.to_excel(output_dir / 'test4_num_reports_live_by_subspecialty_year.xlsx', index=False)

        print(f"\n  Analyzed {len(all_results)} subspecialty-year combinations")
        print(f"  Combinations with significant differences (p<0.05, Mann-Whitney):")
        significant = results_df[results_df['mannwhitney_p_value'] < 0.05]
        if len(significant) > 0:
            for _, row in significant.iterrows():
                print(f"    - {row['subspecialty']} R{row['resident_year']}: p={row['mannwhitney_p_value']:.4f}, "
                      f"median diff={row['median_difference']:.2f}")
        else:
            print("    None found")
    else:
        print("  Insufficient data for Test 4")


# ============================================================================
# COMPARISON FUNCTIONS
# ============================================================================

def create_comparison_plots_stat1(stats_live: pd.DataFrame, stats_supplemented: pd.DataFrame,
                                  stats_combined: pd.DataFrame, output_dir: Path):
    """Create comparison plots for unique pathologies."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Add source column
    stats_live_copy = stats_live.copy()
    stats_live_copy['source'] = 'Live'
    stats_supplemented_copy = stats_supplemented.copy()
    stats_supplemented_copy['source'] = 'Supplemented'
    stats_combined_copy = stats_combined.copy()
    stats_combined_copy['source'] = 'Combined'

    # Combine for comparison
    all_data = pd.concat([stats_live_copy, stats_supplemented_copy, stats_combined_copy])

    # Summary by subspecialty and resident year (ignoring academic year)
    summary = all_data.groupby(['subspecialty', 'resident_year', 'source']).agg({
        'unique_pathologies': ['mean', 'median']
    }).reset_index()
    summary.columns = ['subspecialty', 'resident_year', 'source', 'mean', 'median']
    summary.to_excel(output_dir / 'comparison_summary.xlsx', index=False)

    # Plot 1: Side-by-side bar charts (median)
    for subspecialty in tqdm(summary['subspecialty'].unique(), desc="Creating comparison bar charts (Stat 1)"):
        sub_data = summary[summary['subspecialty'] == subspecialty]

        fig = px.bar(
            sub_data,
            x='resident_year',
            y='median',
            color='source',
            barmode='group',
            title=f'Median Unique Pathologies by Source - {subspecialty.upper()}',
            labels={'resident_year': 'Resident Year', 'median': 'Median Unique Pathologies', 'source': 'Source'},
            text='median'
        )
        fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        save_plot(fig, output_dir, f'comparison_bar_{subspecialty}')

    # Plot 2: Box plots comparing distributions
    for subspecialty in tqdm(all_data['subspecialty'].unique(), desc="Creating comparison box plots (Stat 1)"):
        sub_data = all_data[all_data['subspecialty'] == subspecialty]

        fig = px.box(
            sub_data,
            x='resident_year',
            y='unique_pathologies',
            color='source',
            title=f'Distribution of Unique Pathologies by Source - {subspecialty.upper()}',
            labels={'resident_year': 'Resident Year', 'unique_pathologies': 'Unique Pathologies', 'source': 'Source'}
        )
        save_plot(fig, output_dir, f'comparison_boxplot_{subspecialty}')

    # Plot 3: Heatmap showing difference (Combined - Live)
    for subspecialty in tqdm(summary['subspecialty'].unique(), desc="Creating comparison heatmaps (Stat 1)"):
        live_data = summary[(summary['subspecialty'] == subspecialty) & (summary['source'] == 'Live')][
            ['resident_year', 'median']].set_index('resident_year')
        combined_data = summary[(summary['subspecialty'] == subspecialty) & (summary['source'] == 'Combined')][
            ['resident_year', 'median']].set_index('resident_year')

        if len(live_data) > 0 and len(combined_data) > 0:
            diff_data = combined_data.join(live_data, lsuffix='_combined', rsuffix='_live')
            diff_data['difference'] = diff_data['median_combined'] - diff_data['median_live']

            fig = go.Figure(data=go.Bar(
                x=diff_data.index,
                y=diff_data['difference'],
                text=diff_data['difference'].round(1),
                textposition='outside',
                marker_color=diff_data['difference'].apply(lambda x: 'green' if x > 0 else 'red')
            ))

            fig.update_layout(
                title=f'Improvement in Unique Pathologies (Combined - Live) - {subspecialty.upper()}',
                xaxis_title='Resident Year',
                yaxis_title='Difference in Median Unique Pathologies',
                showlegend=False
            )
            save_plot(fig, output_dir, f'comparison_difference_{subspecialty}')


def create_comparison_plots_stat2(stats_live: pd.DataFrame, stats_supplemented: pd.DataFrame,
                                  stats_combined: pd.DataFrame, output_dir: Path):
    """Create comparison plots for pathologies meeting target."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Add source column
    stats_live_copy = stats_live.copy()
    stats_live_copy['source'] = 'Live'
    stats_supplemented_copy = stats_supplemented.copy()
    stats_supplemented_copy['source'] = 'Supplemented'
    stats_combined_copy = stats_combined.copy()
    stats_combined_copy['source'] = 'Combined'

    # Combine for comparison
    all_data = pd.concat([stats_live_copy, stats_supplemented_copy, stats_combined_copy])

    # Summary by subspecialty and resident year (ignoring academic year)
    summary = all_data.groupby(['subspecialty', 'resident_year', 'source']).agg({
        'pathologies_meeting_target': ['mean', 'median']
    }).reset_index()
    summary.columns = ['subspecialty', 'resident_year', 'source', 'mean', 'median']
    summary.to_excel(output_dir / 'comparison_summary.xlsx', index=False)

    # Plot 1: Side-by-side bar charts (median)
    for subspecialty in tqdm(summary['subspecialty'].unique(), desc="Creating comparison bar charts (Stat 2)"):
        sub_data = summary[summary['subspecialty'] == subspecialty]

        fig = px.bar(
            sub_data,
            x='resident_year',
            y='median',
            color='source',
            barmode='group',
            title=f'Median Pathologies Meeting Target by Source - {subspecialty.upper()}',
            labels={'resident_year': 'Resident Year', 'median': 'Median Pathologies Meeting Target',
                    'source': 'Source'},
            text='median'
        )
        fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
        save_plot(fig, output_dir, f'comparison_bar_{subspecialty}')

    # Plot 2: Box plots comparing distributions
    for subspecialty in tqdm(all_data['subspecialty'].unique(), desc="Creating comparison box plots (Stat 2)"):
        sub_data = all_data[all_data['subspecialty'] == subspecialty]

        fig = px.box(
            sub_data,
            x='resident_year',
            y='pathologies_meeting_target',
            color='source',
            title=f'Distribution of Pathologies Meeting Target by Source - {subspecialty.upper()}',
            labels={'resident_year': 'Resident Year', 'pathologies_meeting_target': 'Pathologies Meeting Target',
                    'source': 'Source'}
        )
        save_plot(fig, output_dir, f'comparison_boxplot_{subspecialty}')

    # Plot 3: Difference plot (Combined - Live)
    for subspecialty in tqdm(summary['subspecialty'].unique(), desc="Creating comparison difference plots (Stat 2)"):
        live_data = summary[(summary['subspecialty'] == subspecialty) & (summary['source'] == 'Live')][
            ['resident_year', 'median']].set_index('resident_year')
        combined_data = summary[(summary['subspecialty'] == subspecialty) & (summary['source'] == 'Combined')][
            ['resident_year', 'median']].set_index('resident_year')

        if len(live_data) > 0 and len(combined_data) > 0:
            diff_data = combined_data.join(live_data, lsuffix='_combined', rsuffix='_live')
            diff_data['difference'] = diff_data['median_combined'] - diff_data['median_live']

            fig = go.Figure(data=go.Bar(
                x=diff_data.index,
                y=diff_data['difference'],
                text=diff_data['difference'].round(1),
                textposition='outside',
                marker_color=diff_data['difference'].apply(lambda x: 'green' if x > 0 else 'red')
            ))

            fig.update_layout(
                title=f'Improvement in Pathologies Meeting Target (Combined - Live) - {subspecialty.upper()}',
                xaxis_title='Resident Year',
                yaxis_title='Difference in Median Pathologies Meeting Target',
                showlegend=False
            )
            save_plot(fig, output_dir, f'comparison_difference_{subspecialty}')


def create_comparison_plots_stat3(stats_live: pd.DataFrame, stats_supplemented: pd.DataFrame,
                                  stats_combined: pd.DataFrame, output_dir: Path):
    """Create comparison plots for number of reports."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Add source column
    stats_live_copy = stats_live.copy()
    stats_live_copy['source'] = 'Live'
    stats_supplemented_copy = stats_supplemented.copy()
    stats_supplemented_copy['source'] = 'Supplemented'
    stats_combined_copy = stats_combined.copy()
    stats_combined_copy['source'] = 'Combined'

    # Combine for comparison
    all_data = pd.concat([stats_live_copy, stats_supplemented_copy, stats_combined_copy])

    # Summary by subspecialty and resident year (ignoring academic year)
    summary = all_data.groupby(['subspecialty', 'resident_year', 'source']).agg({
        'num_reports': ['mean', 'median']
    }).reset_index()
    summary.columns = ['subspecialty', 'resident_year', 'source', 'mean', 'median']
    summary.to_excel(output_dir / 'comparison_summary.xlsx', index=False)

    # Plot 1: Side-by-side bar charts (median)
    for subspecialty in tqdm(summary['subspecialty'].unique(), desc="Creating comparison bar charts (Stat 3)"):
        sub_data = summary[summary['subspecialty'] == subspecialty]

        fig = px.bar(
            sub_data,
            x='resident_year',
            y='median',
            color='source',
            barmode='group',
            title=f'Median Number of Reports by Source - {subspecialty.upper()}',
            labels={'resident_year': 'Resident Year', 'median': 'Median Number of Reports', 'source': 'Source'},
            text='median'
        )
        fig.update_traces(texttemplate='%{text:.0f}', textposition='outside')
        save_plot(fig, output_dir, f'comparison_bar_{subspecialty}')

    # Plot 2: Box plots comparing distributions
    for subspecialty in tqdm(all_data['subspecialty'].unique(), desc="Creating comparison box plots (Stat 3)"):
        sub_data = all_data[all_data['subspecialty'] == subspecialty]

        fig = px.box(
            sub_data,
            x='resident_year',
            y='num_reports',
            color='source',
            title=f'Distribution of Number of Reports by Source - {subspecialty.upper()}',
            labels={'resident_year': 'Resident Year', 'num_reports': 'Number of Reports', 'source': 'Source'}
        )
        save_plot(fig, output_dir, f'comparison_boxplot_{subspecialty}')

    # Plot 3: Difference plot (Combined - Live)
    for subspecialty in tqdm(summary['subspecialty'].unique(), desc="Creating comparison difference plots (Stat 3)"):
        live_data = summary[(summary['subspecialty'] == subspecialty) & (summary['source'] == 'Live')][
            ['resident_year', 'median']].set_index('resident_year')
        combined_data = summary[(summary['subspecialty'] == subspecialty) & (summary['source'] == 'Combined')][
            ['resident_year', 'median']].set_index('resident_year')

        if len(live_data) > 0 and len(combined_data) > 0:
            diff_data = combined_data.join(live_data, lsuffix='_combined', rsuffix='_live')
            diff_data['difference'] = diff_data['median_combined'] - diff_data['median_live']

            fig = go.Figure(data=go.Bar(
                x=diff_data.index,
                y=diff_data['difference'],
                text=diff_data['difference'].round(0),
                textposition='outside',
                marker_color=diff_data['difference'].apply(lambda x: 'green' if x > 0 else 'red')
            ))

            fig.update_layout(
                title=f'Improvement in Number of Reports (Combined - Live) - {subspecialty.upper()}',
                xaxis_title='Resident Year',
                yaxis_title='Difference in Median Number of Reports',
                showlegend=False
            )
            save_plot(fig, output_dir, f'comparison_difference_{subspecialty}')


def create_comparison_plots_stat4(avg_live: pd.DataFrame, avg_supplemented: pd.DataFrame, avg_combined: pd.DataFrame,
                                  output_dir: Path):
    """Create comparison plots for time to exposure."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(avg_live) == 0 or len(avg_combined) == 0:
        return

    # Add source column
    avg_live_copy = avg_live.copy()
    avg_live_copy['source'] = 'Live'
    avg_supplemented_copy = avg_supplemented.copy()
    avg_supplemented_copy['source'] = 'Supplemented'
    avg_combined_copy = avg_combined.copy()
    avg_combined_copy['source'] = 'Combined'

    # Combine for comparison
    all_data = pd.concat([avg_live_copy, avg_supplemented_copy, avg_combined_copy])

    # Summary by subspecialty
    summary = all_data.groupby(['subspecialty', 'source']).agg({
        'mean_reports': ['mean', 'median']
    }).reset_index()
    summary.columns = ['subspecialty', 'source', 'mean_of_means', 'median_of_means']
    summary.to_excel(output_dir / 'comparison_summary.xlsx', index=False)

    # Plot 1: Bar chart comparing average time to exposure
    fig = px.bar(
        summary,
        x='subspecialty',
        y='mean_of_means',
        color='source',
        barmode='group',
        title='Average Time to Exposure by Source',
        labels={'subspecialty': 'Subspecialty', 'mean_of_means': 'Mean of Mean Reports Before Exposure',
                'source': 'Source'},
        text='mean_of_means'
    )
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    save_plot(fig, output_dir, 'comparison_bar_overall')

    # Plot 2: Box plots for each subspecialty
    for subspecialty in tqdm(all_data['subspecialty'].unique(), desc="Creating comparison box plots (Stat 4)"):
        sub_data = all_data[all_data['subspecialty'] == subspecialty]

        fig = px.box(
            sub_data,
            x='source',
            y='mean_reports',
            title=f'Distribution of Time to Exposure by Source - {subspecialty.upper()}',
            labels={'source': 'Source', 'mean_reports': 'Mean Reports Before Exposure'},
            points='all'
        )
        save_plot(fig, output_dir, f'comparison_boxplot_{subspecialty}')


# ============================================================================
# MAIN ORCHESTRATION
# ============================================================================

def analyze_residency_data(
        reports_file: Path,
        rotations_file: Path,
        curriculum_files: dict[str, Path],
        supplemented_file: Path,
        output_dir: Path,
):
    """
    Main function to calculate all statistics and generate all outputs.
    """
    print("Loading data...")
    df_reports, df_rotations, curriculums, df_supplemented = load_data(reports_file, rotations_file, curriculum_files,
                                                                       supplemented_file)

    # Create file with combined reports for Matt
    output_file = output_dir.parents[
                      1] / "pathologies_combined_gpt_visage" / "reports_langone_visage_combined_plus_supplemented.xlsx"
    combine_all_reports(df_reports, df_supplemented, output_file)

    print("\nMatching live reports to rotations...")
    df_matched_live = match_reports_to_rotations(df_reports, df_rotations, "Matching live reports")
    print(f"Successfully matched {len(df_matched_live)} out of {len(df_reports)} live reports to rotation periods")

    print("\nMatching supplemented reports to rotations...")
    df_matched_supplemented = match_reports_to_rotations(df_supplemented, df_rotations, "Matching supplemented reports")
    print(
        f"Successfully matched {len(df_matched_supplemented)} out of {len(df_supplemented)} supplemented reports to rotation periods")

    print("\nCombining live and supplemented reports...")
    df_matched_combined = pd.concat([df_matched_live, df_matched_supplemented], ignore_index=True)
    print(f"Total combined reports: {len(df_matched_combined)}")

    # Create output directory structure
    output_dir = Path(output_dir)

    # ========== STATISTIC 1 ==========
    print("\n" + "=" * 60)
    print("STATISTIC 1: UNIQUE PATHOLOGIES")
    print("=" * 60)

    stat1_base = output_dir / '01_unique_pathologies'

    # Live
    print("\nCalculating for Live reports...")
    stats1_live = calculate_unique_pathologies_per_resident(df_matched_live)
    stat1_live_dir = stat1_base / 'live'
    plot_unique_pathologies(stats1_live, stat1_live_dir, " (Live)")
    save_unique_pathologies_table(stats1_live, stat1_live_dir)

    # Supplemented
    print("\nCalculating for Supplemented reports...")
    stats1_supplemented = calculate_unique_pathologies_per_resident(df_matched_supplemented)
    stat1_supplemented_dir = stat1_base / 'supplemented'
    plot_unique_pathologies(stats1_supplemented, stat1_supplemented_dir, " (Supplemented)")
    save_unique_pathologies_table(stats1_supplemented, stat1_supplemented_dir)

    # Combined
    print("\nCalculating for Combined reports...")
    stats1_combined = calculate_unique_pathologies_per_resident(df_matched_combined)
    stat1_combined_dir = stat1_base / 'combined'
    plot_unique_pathologies(stats1_combined, stat1_combined_dir, " (Combined)")
    save_unique_pathologies_table(stats1_combined, stat1_combined_dir)

    # Comparison
    print("\nCreating comparison plots...")
    stat1_comparison_dir = stat1_base / 'comparison'
    create_comparison_plots_stat1(stats1_live, stats1_supplemented, stats1_combined, stat1_comparison_dir)

    print(f"✓ Statistic 1 complete! Saved to {stat1_base}")

    # ========== STATISTIC 2 ==========
    print("\n" + "=" * 60)
    print("STATISTIC 2: PATHOLOGIES MEETING TARGET")
    print("=" * 60)

    stat2_base = output_dir / '02_pathologies_meeting_target'

    # Live
    print("\nCalculating for Live reports...")
    stats2_live = calculate_pathologies_meeting_target(df_matched_live, curriculums)
    stat2_live_dir = stat2_base / 'live'
    plot_pathologies_meeting_target(stats2_live, stat2_live_dir, " (Live)")
    save_pathologies_meeting_target_table(stats2_live, stat2_live_dir)

    # Supplemented
    print("\nCalculating for Supplemented reports...")
    stats2_supplemented = calculate_pathologies_meeting_target(df_matched_supplemented, curriculums)
    stat2_supplemented_dir = stat2_base / 'supplemented'
    plot_pathologies_meeting_target(stats2_supplemented, stat2_supplemented_dir, " (Supplemented)")
    save_pathologies_meeting_target_table(stats2_supplemented, stat2_supplemented_dir)

    # Combined
    print("\nCalculating for Combined reports...")
    stats2_combined = calculate_pathologies_meeting_target(df_matched_combined, curriculums)
    stat2_combined_dir = stat2_base / 'combined'
    plot_pathologies_meeting_target(stats2_combined, stat2_combined_dir, " (Combined)")
    save_pathologies_meeting_target_table(stats2_combined, stat2_combined_dir)

    # Comparison
    print("\nCreating comparison plots...")
    stat2_comparison_dir = stat2_base / 'comparison'
    create_comparison_plots_stat2(stats2_live, stats2_supplemented, stats2_combined, stat2_comparison_dir)

    print(f"✓ Statistic 2 complete! Saved to {stat2_base}")

    # ========== STATISTIC 3 ==========
    print("\n" + "=" * 60)
    print("STATISTIC 3: NUMBER OF REPORTS")
    print("=" * 60)

    stat3_base = output_dir / '03_num_reports'

    # Live
    print("\nCalculating for Live reports...")
    stats3_live = calculate_reports_per_resident(df_matched_live)
    stat3_live_dir = stat3_base / 'live'
    plot_reports_per_resident(stats3_live, stat3_live_dir, " (Live)")
    save_reports_per_resident_table(stats3_live, stat3_live_dir)

    # Supplemented
    print("\nCalculating for Supplemented reports...")
    stats3_supplemented = calculate_reports_per_resident(df_matched_supplemented)
    stat3_supplemented_dir = stat3_base / 'supplemented'
    plot_reports_per_resident(stats3_supplemented, stat3_supplemented_dir, " (Supplemented)")
    save_reports_per_resident_table(stats3_supplemented, stat3_supplemented_dir)

    # Combined
    print("\nCalculating for Combined reports...")
    stats3_combined = calculate_reports_per_resident(df_matched_combined)
    stat3_combined_dir = stat3_base / 'combined'
    plot_reports_per_resident(stats3_combined, stat3_combined_dir, " (Combined)")
    save_reports_per_resident_table(stats3_combined, stat3_combined_dir)

    # Comparison
    print("\nCreating comparison plots...")
    stat3_comparison_dir = stat3_base / 'comparison'
    create_comparison_plots_stat3(stats3_live, stats3_supplemented, stats3_combined, stat3_comparison_dir)

    print(f"✓ Statistic 3 complete! Saved to {stat3_base}")

    # ========== STATISTIC 4 ==========
    print("\n" + "=" * 60)
    print("STATISTIC 4: TIME TO EXPOSURE")
    print("=" * 60)

    stat4_base = output_dir / '04_time_to_exposure'

    # Live
    print("\nCalculating for Live reports...")
    per_resident_live, avg_live = calculate_time_to_exposure(df_matched_live)
    stat4_live_dir = stat4_base / 'live'
    plot_time_to_exposure(per_resident_live, avg_live, stat4_live_dir, " (Live)")
    save_time_to_exposure_table(per_resident_live, avg_live, stat4_live_dir)

    # Calculate and save pathologies never seen for Live
    print("\nCalculating pathologies never seen for Live reports...")
    never_seen_live, never_seen_summary_live = calculate_pathologies_never_seen(df_matched_live, curriculums)
    save_pathologies_never_seen_tables(never_seen_live, never_seen_summary_live, stat4_live_dir)

    # Supplemented
    print("\nCalculating for Supplemented reports...")
    per_resident_supplemented, avg_supplemented = calculate_time_to_exposure(df_matched_supplemented)
    stat4_supplemented_dir = stat4_base / 'supplemented'
    plot_time_to_exposure(per_resident_supplemented, avg_supplemented, stat4_supplemented_dir, " (Supplemented)")
    save_time_to_exposure_table(per_resident_supplemented, avg_supplemented, stat4_supplemented_dir)

    # Calculate and save pathologies never seen for Supplemented
    print("\nCalculating pathologies never seen for Supplemented reports...")
    never_seen_supp, never_seen_summary_supp = calculate_pathologies_never_seen(df_matched_supplemented, curriculums)
    save_pathologies_never_seen_tables(never_seen_supp, never_seen_summary_supp, stat4_supplemented_dir)

    # Combined
    print("\nCalculating for Combined reports...")
    per_resident_combined, avg_combined = calculate_time_to_exposure(df_matched_combined)
    stat4_combined_dir = stat4_base / 'combined'
    plot_time_to_exposure(per_resident_combined, avg_combined, stat4_combined_dir, " (Combined)")
    save_time_to_exposure_table(per_resident_combined, avg_combined, stat4_combined_dir)

    # Calculate and save pathologies never seen for Combined
    print("\nCalculating pathologies never seen for Combined reports...")
    never_seen_comb, never_seen_summary_comb = calculate_pathologies_never_seen(df_matched_combined, curriculums)
    save_pathologies_never_seen_tables(never_seen_comb, never_seen_summary_comb, stat4_combined_dir)

    # Comparison
    print("\nCreating comparison plots...")
    stat4_comparison_dir = stat4_base / 'comparison'
    create_comparison_plots_stat4(avg_live, avg_supplemented, avg_combined, stat4_comparison_dir)

    print(f"✓ Statistic 4 complete! Saved to {stat4_base}")

    # ========== STATISTICAL TESTS ==========
    print("\n" + "=" * 60)
    print("STATISTICAL TESTS")
    print("=" * 60)

    stat_tests_dir = output_dir / '05_statistical_tests'
    stat_tests_dir.mkdir(parents=True, exist_ok=True)

    # Test 1
    statistical_test_1(per_resident_combined, stat_tests_dir)

    # Test 2
    statistical_test_2(stats1_combined, stat_tests_dir)

    # Test 3
    statistical_test_3(stats2_combined, curriculums, stat_tests_dir)

    # Test 4
    statistical_test_4(stats3_live, stat_tests_dir)

    print(f"\n✓ Statistical tests complete! Saved to {stat_tests_dir}")

    print("\n" + "=" * 60)
    print("✓ ALL ANALYSES COMPLETE!")
    print(f"Results saved to {output_dir}")
    print("=" * 60)


def main(
        reports_file: str | Path,
        rotations_file: str | Path,
        curriculum_files: dict[str, str | Path],
        supplemented_file: str | Path,
        output_dir: str | Path = "output"
):
    """Entry point for the analysis."""
    analyze_residency_data(
        Path(reports_file),
        Path(rotations_file),
        {k: Path(v) for k, v in curriculum_files.items()},
        Path(supplemented_file),
        Path(output_dir),
    )


if __name__ == "__main__":
    reports_file = Path("data/report/reports.xlsx")
    rotations_file = Path("data/residents/resident_rotations.xlsx")

    curriculum_files = {
        "body": Path("data/curriculums/body_curriculum.csv"),
        "chest": Path("data/curriculums/chest_curriculum.csv"),
        "msk": Path("data/curriculums/msk_curriculum.csv"),
        "neuro": Path("data/curriculums/neuro_curriculum.csv"),
        "peds": Path("data/curriculums/peds_curriculum.csv"),
    }

    supplemented_file = Path("data/supplemented_reports/supplemented_reports_clean.xlsx")

    output_dir = Path("data/stats_output/v9")

    main(
        reports_file,
        rotations_file,
        curriculum_files,
        supplemented_file,
        output_dir
    )
