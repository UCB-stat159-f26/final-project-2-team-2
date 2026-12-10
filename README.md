# Berkeley Public Safety Trends

## Project Overview

This project explores patterns in public safety and police activity in Berkeley, California, using publicly available data from the Berkeley Police Department Transparency Hub.

Our goal is to understand how police activity varies across different times of day, days of the week, and periods of the academic calendar.

## Research Areas

- After Dark Analysis: Examines police stops and calls for service across daylight and nighttime hours.
- Weekend vs. Weekday Analysis: Investigates differences in police activity between weekdays and weekends.
- Academic Calendar Analysis: Explores relationships between the academic calendar and public safety activity.

## Data Sources

Data are obtained from the Berkeley Police Department Transparency Hub:

https://bpd-transparency-initiative-berkeleypd.hub.arcgis.com/

The project uses three categories of data:

- Police Stops
- Calls for Service
- Arrests

Individual analyses may use different dataset versions and reporting periods. These differences should be considered when comparing results.

## Environment Setup

This project uses Python and Conda. To create or update the project environment, run:

    make env

## Running the Analysis

To execute the analysis notebooks, run:

    make all

## Testing

To run the automated tests after creating the environment:

    conda run -n berkeley-public-safety python -m pytest

## Reproducibility

The project includes an environment.yml file, a Makefile, documented functions, automated tests, and saved visualizations to support reproducible research.

## Limitations

Police stops, arrests, and calls for service reflect recorded police activity and reported incidents. They do not necessarily measure all criminal activity or overall public safety.

Differences in reporting periods, data collection methods, and missing observations may affect comparisons.

## Course

STAT 159/259: Reproducible and Collaborative Data Science
University of California, Berkeley
Fall 2026
