# Berkeley Public Safety Trends

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/UCB-stat159-f26/final-project-2-team-2/main)

**Project Website:** https://ucb-stat159-f26.github.io/final-project-2-team-2/

## Project Overview

This project explores temporal patterns in public safety and recorded police activity in Berkeley, California, using publicly available data from the Berkeley Police Department Transparency Hub.

Our goal is to understand how recorded public safety activity varies across different times of day, days of the week, and periods of the University of California, Berkeley academic calendar.

## Authors

- Violet Bandek
- Hasti Kaboli
- Kira Patel

## Research Areas

- **After Dark Analysis:** Examines hourly patterns in police stops and calls for service and compares exposure-adjusted incident rates during daylight and darkness.
- **Weekend vs. Weekday Analysis:** Investigates differences in recorded police activity between weekdays and weekends.
- **Academic Calendar Analysis:** Explores relationships between academic semesters, university breaks, and recorded public safety activity.

## Data Sources

Data are obtained from the Berkeley Police Department Transparency Hub:

https://bpd-transparency-initiative-berkeleypd.hub.arcgis.com/

The project examines the following categories of data:

- Police Stops
- Calls for Service
- Crime and Arrests
- Traffic Collisions

Individual analyses may use different dataset versions and reporting periods. These differences should be considered when comparing results.

Some original datasets must be obtained separately from the source before executing the corresponding analysis notebooks.

### Academic Calendar Analysis Data

The Academic Calendar analysis is fully reproducible from this repository:

- `school_calendar_1_data.ipynb` downloads the three datasets it uses directly from the Transparency Hub's data service, so no manual download is needed:
  - Crime: [Berkeley PD Cases 2016 to Current](https://services7.arcgis.com/vIHhVXjE1ToSg0Fz/arcgis/rest/services/Berkeley_PD_Cases_2016_to_Current/FeatureServer/0)
  - Calls for Service: [callsforservice_csv](https://services7.arcgis.com/vIHhVXjE1ToSg0Fz/arcgis/rest/services/callsforservice_csv/FeatureServer/0)
  - Traffic Collisions: [Collision Data (2011 to Current)](https://services7.arcgis.com/vIHhVXjE1ToSg0Fz/arcgis/rest/services/Collision_Data_(2011_to_Current)/FeatureServer/0)
- Copies of the 2022–2025 subsets are stored in `data/calendar_crime.csv`, `data/calendar_calls.csv`, and `data/calendar_collisions.csv`. When these files exist, the notebook uses them instead of downloading again.
- `data/uc_berkeley_academic_calendar.csv` contains the UC Berkeley academic calendar for 2022–2025, compiled from the Office of the Registrar's academic calendars (https://registrar.berkeley.edu/calendars/academic-calendar).

## Environment Setup

This project uses Python and Conda.

Clone the repository:

```bash
git clone https://github.com/UCB-stat159-f26/final-project-2-team-2.git
cd final-project-2-team-2
```

Create or update the project environment:

```bash
make env
```

Activate the environment:

```bash
conda activate berkeley-public-safety
```

## Running the Analysis

After obtaining the required datasets, execute the analysis notebooks:

```bash
make all
```

## Testing

Run the automated tests:

```bash
conda run -n berkeley-public-safety python -m pytest
```

## Website

The project website is generated using Quarto and hosted on GitHub Pages.

With Quarto installed, render the website using:

```bash
quarto render --no-execute
```

Preview the website locally:

```bash
quarto preview --no-execute
```

## Reproducibility

The project includes an environment configuration, Makefile, documented reusable functions, automated tests, analysis notebooks, saved intermediate results, and visualizations to support reproducible research.

The main narrative is contained in `index.ipynb`. Author contributions and individual reflections are documented in `contributions_and_reflections.ipynb`.

AI assistance is documented in `ai-documentation.txt`.

## Limitations

Recorded police activity does not necessarily measure all criminal activity or individual safety. Observed patterns may reflect reporting behavior, enforcement priorities, population activity, and transportation patterns.

Differences in reporting periods, data collection methods, and missing observations may affect comparisons. Our findings are descriptive and should not be interpreted as causal relationships.

## License

See the `LICENSE` file for licensing conditions. Third-party datasets remain subject to their respective source terms.

## Course

STAT 159/259: Reproducible and Collaborative Data Science

University of California, Berkeley

Fall 2026