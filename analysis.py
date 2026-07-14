"""
===========================================================
Netflix Data Analysis using Python & Pandas

Author : Balasubramanian V
Description:
    This project performs exploratory data analysis (EDA)
    on the Netflix Movies & TV Shows dataset.

Features:
    ✔ Data Cleaning
    ✔ Missing Value Handling
    ✔ Duplicate Removal
    ✔ Exploratory Data Analysis
    ✔ Visualizations
    ✔ Summary Statistics
    ✔ Automatic Chart Saving

===========================================================
"""

import os
import warnings

import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------
# Configuration
# ----------------------------------------------------------

DATA_FILE = "data/netflix.csv"
CHART_FOLDER = "charts"

os.makedirs(CHART_FOLDER, exist_ok=True)


# ----------------------------------------------------------
# Utility Functions
# ----------------------------------------------------------

def print_title(title):
    """Print formatted section title."""
    print("\n" + "=" * 70)
    print(title.upper())
    print("=" * 70)


def save_plot(filename):
    """Save current matplotlib figure."""
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_FOLDER, filename))
    plt.close()


# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------

def load_data():
    """Load Netflix dataset."""

    print_title("Loading Dataset")

    try:
        df = pd.read_csv(DATA_FILE)

        print("Dataset Loaded Successfully.\n")
        print(f"Rows    : {df.shape[0]}")
        print(f"Columns : {df.shape[1]}")

        return df

    except FileNotFoundError:

        print(f"\nERROR: Cannot find {DATA_FILE}")
        print("Create a folder named 'data'")
        print("Place netflix.csv inside the data folder.")
        exit()


# ----------------------------------------------------------
# Dataset Overview
# ----------------------------------------------------------

def dataset_overview(df):

    print_title("Dataset Overview")

    print("\nFirst Five Records")
    print(df.head())

    print("\nLast Five Records")
    print(df.tail())

    print("\nDataset Shape")
    print(df.shape)

    print("\nColumn Names")
    print(df.columns.tolist())

    print("\nDataset Information")
    print(df.info())


# ----------------------------------------------------------
# Data Cleaning
# ----------------------------------------------------------

def clean_data(df):

    print_title("Data Cleaning")

    print("\nMissing Values Before Cleaning")

    print(df.isnull().sum())

    fill_columns = [
        "director",
        "cast",
        "country",
        "rating"
    ]

    for col in fill_columns:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    print("\nRemoving Duplicate Records")

    duplicates = df.duplicated().sum()

    print(f"Duplicates Found : {duplicates}")

    df.drop_duplicates(inplace=True)

    print("\nMissing Values After Cleaning")

    print(df.isnull().sum())

    return df


# ----------------------------------------------------------
# Feature Engineering
# ----------------------------------------------------------

def feature_engineering(df):

    print_title("Feature Engineering")

    print("Converting date_added to datetime...")

    df["date_added"] = pd.to_datetime(
        df["date_added"],
        errors="coerce"
    )

    print("Extracting Added Year...")

    df["Added_Year"] = df["date_added"].dt.year

    print("Extracting Added Month...")

    df["Added_Month"] = df["date_added"].dt.month_name()

    print("Extracting Movie Duration...")

    df["Minutes"] = (
        df["duration"]
        .str.extract(r"(\d+)")
        .astype(float)
    )

    return df


# ----------------------------------------------------------
# Basic Statistics
# ----------------------------------------------------------

def basic_statistics(df):

    print_title("Basic Statistics")

    print("\nMovies vs TV Shows")

    print(df["type"].value_counts())

    print("\nTop 10 Countries")

    print(
        df["country"]
        .value_counts()
        .head(10)
    )

    print("\nTop 10 Directors")

    print(
        df["director"]
        .value_counts()
        .head(10)
    )

    print("\nContent Ratings")

    print(
        df["rating"]
        .value_counts()
    )


# ----------------------------------------------------------
# Movie Analysis
# ----------------------------------------------------------

def movie_analysis(df):

    print_title("Movie Analysis")

    movies = df[df["type"] == "Movie"]

    print(f"Total Movies : {len(movies)}")

    if not movies.empty:

        longest_movie = movies.loc[
            movies["Minutes"].idxmax()
        ]

        shortest_movie = movies.loc[
            movies["Minutes"].idxmin()
        ]

        print("\nLongest Movie")

        print(
            longest_movie[
                [
                    "title",
                    "Minutes",
                    "release_year"
                ]
            ]
        )

        print("\nShortest Movie")

        print(
            shortest_movie[
                [
                    "title",
                    "Minutes",
                    "release_year"
                ]
            ]
        )

        print("\nAverage Movie Duration")

        print(round(movies["Minutes"].mean(), 2), "Minutes")


# ----------------------------------------------------------
# TV Show Analysis
# ----------------------------------------------------------

def tv_show_analysis(df):

    print_title("TV Show Analysis")

    tv_shows = df[df["type"] == "TV Show"]

    print(f"Total TV Shows : {len(tv_shows)}")

    print("\nTop 10 TV Show Ratings")

    print(
        tv_shows["rating"]
        .value_counts()
        .head(10)
    )


# ----------------------------------------------------------
# Country Analysis
# ----------------------------------------------------------

def country_analysis(df):

    print_title("Country Analysis")

    countries = (
        df["country"]
        .value_counts()
        .head(10)
    )

    print(countries)

    plt.figure(figsize=(10,6))

    countries.plot(
        kind="bar",
        color="steelblue"
    )

    plt.title("Top 10 Countries")
    plt.xlabel("Country")
    plt.ylabel("Number of Titles")

    save_plot("top_10_countries.png")


# ----------------------------------------------------------
# Director Analysis
# ----------------------------------------------------------

def director_analysis(df):

    print_title("Director Analysis")

    directors = (
        df["director"]
        .value_counts()
        .head(10)
    )

    print(directors)

    plt.figure(figsize=(10,6))

    directors.plot(
        kind="bar",
        color="green"
    )

    plt.title("Top 10 Directors")
    plt.xlabel("Director")
    plt.ylabel("Titles")

    save_plot("top_10_directors.png")


# ----------------------------------------------------------
# Rating Analysis
# ----------------------------------------------------------

def rating_analysis(df):

    print_title("Rating Analysis")

    ratings = df["rating"].value_counts()

    print(ratings)

    plt.figure(figsize=(10,6))

    ratings.plot(
        kind="bar",
        color="purple"
    )

    plt.title("Content Rating Distribution")
    plt.xlabel("Rating")
    plt.ylabel("Count")

    save_plot("content_ratings.png")


# ----------------------------------------------------------
# Release Year Analysis
# ----------------------------------------------------------

def release_year_analysis(df):

    print_title("Release Year Analysis")

    releases = (
        df.groupby("release_year")
        .size()
    )

    print(releases.tail(20))

    plt.figure(figsize=(12,6))

    releases.plot(
        linewidth=2
    )

    plt.title("Titles Released Per Year")
    plt.xlabel("Release Year")
    plt.ylabel("Number of Titles")

    save_plot("release_year.png")


# ----------------------------------------------------------
# Netflix Growth Analysis
# ----------------------------------------------------------

def netflix_growth_analysis(df):

    print_title("Netflix Growth")

    added = (
        df["Added_Year"]
        .value_counts()
        .sort_index()
    )

    print(added)

    plt.figure(figsize=(12,6))

    added.plot(
        marker="o"
    )

    plt.title("Content Added to Netflix Per Year")
    plt.xlabel("Year")
    plt.ylabel("Titles Added")

    save_plot("content_added_year.png")


# ----------------------------------------------------------
# Monthly Analysis
# ----------------------------------------------------------

def monthly_analysis(df):

    print_title("Monthly Content Analysis")

    months = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December"
    ]

    monthly = (
        df["Added_Month"]
        .value_counts()
        .reindex(months)
    )

    print(monthly)

    plt.figure(figsize=(12,6))

    monthly.plot(
        kind="bar",
        color="orange"
    )

    plt.title("Content Added By Month")
    plt.xlabel("Month")
    plt.ylabel("Titles")

    save_plot("content_added_month.png")


# ----------------------------------------------------------
# Duration Analysis
# ----------------------------------------------------------

def duration_analysis(df):

    print_title("Movie Duration Analysis")

    movies = df[df["type"] == "Movie"]

    plt.figure(figsize=(10,6))

    movies["Minutes"].dropna().plot(
        kind="hist",
        bins=25
    )

    plt.title("Movie Duration Distribution")
    plt.xlabel("Minutes")
    plt.ylabel("Frequency")

    save_plot("movie_duration_distribution.png")

    print("\nDuration Statistics")

    print(
        movies["Minutes"]
        .describe()
    )


# ----------------------------------------------------------
# Genre Analysis
# ----------------------------------------------------------

def genre_analysis(df):

    print_title("Genre Analysis")

    genres = (
        df["listed_in"]
        .str.split(", ")
        .explode()
        .value_counts()
        .head(15)
    )

    print(genres)

    plt.figure(figsize=(12,6))

    genres.plot(
        kind="bar",
        color="teal"
    )

    plt.title("Top 15 Genres")
    plt.xlabel("Genre")
    plt.ylabel("Titles")

    save_plot("top_genres.png")


# ----------------------------------------------------------
# Type Analysis
# ----------------------------------------------------------

def type_analysis(df):

    print_title("Movie vs TV Show")

    content = df["type"].value_counts()

    print(content)

    plt.figure(figsize=(6,5))

    content.plot(
        kind="bar",
        color=["royalblue", "crimson"]
    )

    plt.title("Movies vs TV Shows")
    plt.xlabel("Type")
    plt.ylabel("Count")

    save_plot("movies_vs_tvshows.png")


# ----------------------------------------------------------
# Cast Analysis
# ----------------------------------------------------------

def cast_analysis(df):

    print_title("Top Actors / Cast")

    actors = (
        df["cast"]
        .str.split(", ")
        .explode()
        .value_counts()
        .head(15)
    )

    print(actors)

    plt.figure(figsize=(12,6))

    actors.plot(
        kind="bar",
        color="darkcyan"
    )

    plt.title("Top 15 Actors on Netflix")
    plt.xlabel("Actor")
    plt.ylabel("Number of Titles")

    save_plot("top_actors.png")


# ----------------------------------------------------------
# Oldest & Newest Content
# ----------------------------------------------------------

def oldest_newest_content(df):

    print_title("Oldest and Newest Content")

    oldest = df.loc[df["release_year"].idxmin()]
    newest = df.loc[df["release_year"].idxmax()]

    print("\nOldest Title")
    print(oldest[["title", "release_year", "country"]])

    print("\nNewest Title")
    print(newest[["title", "release_year", "country"]])


# ----------------------------------------------------------
# Dataset Quality Report
# ----------------------------------------------------------

def dataset_quality_report(df):

    print_title("Dataset Quality Report")

    print(f"Rows             : {df.shape[0]}")
    print(f"Columns          : {df.shape[1]}")
    print(f"Duplicate Rows   : {df.duplicated().sum()}")

    print("\nMissing Values")

    print(df.isnull().sum())


# ----------------------------------------------------------
# Summary Report
# ----------------------------------------------------------

def summary_report(df):

    print_title("Summary Report")

    total_titles = len(df)

    total_movies = len(df[df["type"] == "Movie"])

    total_tv = len(df[df["type"] == "TV Show"])

    total_countries = df["country"].nunique()

    total_directors = df["director"].nunique()

    earliest = df["release_year"].min()

    latest = df["release_year"].max()

    print(f"Total Titles        : {total_titles}")
    print(f"Movies              : {total_movies}")
    print(f"TV Shows            : {total_tv}")
    print(f"Countries           : {total_countries}")
    print(f"Directors           : {total_directors}")
    print(f"Earliest Release    : {earliest}")
    print(f"Latest Release      : {latest}")

    print("\nTop Country")

    print(df["country"].value_counts().head(1))

    print("\nTop Director")

    print(df["director"].value_counts().head(1))

    print("\nMost Common Rating")

    print(df["rating"].value_counts().head(1))


# ----------------------------------------------------------
# Save Cleaned Dataset
# ----------------------------------------------------------

def save_cleaned_dataset(df):

    print_title("Saving Cleaned Dataset")

    os.makedirs("output", exist_ok=True)

    output_file = "output/netflix_cleaned.csv"

    df.to_csv(output_file, index=False)

    print(f"Cleaned dataset saved to {output_file}")


# ----------------------------------------------------------
# Main Function
# ----------------------------------------------------------

def main():

    print("\n")
    print("=" * 70)
    print("NETFLIX DATA ANALYSIS PROJECT")
    print("=" * 70)

    df = load_data()

    dataset_overview(df)

    df = clean_data(df)

    df = feature_engineering(df)

    dataset_quality_report(df)

    basic_statistics(df)

    movie_analysis(df)

    tv_show_analysis(df)

    country_analysis(df)

    director_analysis(df)

    rating_analysis(df)

    release_year_analysis(df)

    netflix_growth_analysis(df)

    monthly_analysis(df)

    duration_analysis(df)

    genre_analysis(df)

    type_analysis(df)

    cast_analysis(df)

    oldest_newest_content(df)

    summary_report(df)

    save_cleaned_dataset(df)

    print("\n")
    print("=" * 70)
    print("PROJECT COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print("Generated Folders")
    print("---------------------------")
    print("charts/")
    print("output/")
    print("\nCharts have been saved successfully.")
    print("Cleaned dataset has been exported.")
    print("=" * 70)


# ----------------------------------------------------------
# Program Entry Point
# ----------------------------------------------------------

if __name__ == "__main__":
    main()