import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os


def load_data(path: str) -> pd.DataFrame:
    """Load a CSV of labeled tweets into a DataFrame.

    The original dataset has no header, so we assign column names for
    readability. Columns are:

    1. **id** - identifier for the tweet or example
    2. **topic** - the subject/brand being discussed
    3. **sentiment** - one of Negative, Neutral, Positive
    4. **text** - the tweet text itself
    """
    return pd.read_csv(path, header=None, names=["id", "topic", "sentiment", "text"])


def sentiment_stats(df: pd.DataFrame):
    """Compute per-topic sentiment counts and provide a numeric mapping.

    Returns a tuple (counts, mapping) where *counts* is a
    ``DataFrame`` indexed by topic with columns for each sentiment and
    *mapping* maps sentiment strings to numeric values used for plotting.
    """
    mapping = {"Negative": -1, "Neutral": 0, "Positive": 1}
    df = df.copy()
    df["sentiment_val"] = df["sentiment"].map(mapping)
    counts = df.groupby(["topic", "sentiment"]).size().unstack(fill_value=0)
    return counts, mapping


def plot_sentiment_counts(counts: pd.DataFrame, mapping: dict):
    """Visualise sentiment counts as a bubble chart with a colour gradient.

    Each topic gets a column of bubbles (one per sentiment).  The size of a
    bubble is proportional to the number of examples for that sentiment and
    the colour is determined by the numeric mapping: negative⇢cold (blue),
    neutral⇢grey, positive⇢warm (red).  This gives an immediate
    gradient-style impression of the public opinion for each brand.
    """
    topics = counts.index.tolist()

    x = []
    y = []
    sizes = []
    colours = []

    for i, topic in enumerate(topics):
        for sentiment, val in mapping.items():
            cnt = counts.loc[topic].get(sentiment, 0)
            # only plot non-zero values so the figure isn't overcrowded
            if cnt > 0:
                x.append(i)
                y.append(val)
                sizes.append(cnt)
                colours.append(val)

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(x, y, s=[s * 0.5 for s in sizes],
                          c=colours, cmap="coolwarm", alpha=0.6,
                          edgecolors="k")
    plt.colorbar(scatter, label="sentiment value")
    plt.xticks(range(len(topics)), topics, rotation=45, ha="right")
    plt.yticks([-1, 0, 1], ["Negative", "Neutral", "Positive"])
    plt.title("Sentiment counts by topic (bubble size ∝ count)")
    plt.tight_layout()
    plt.savefig("sentiment_bubbles.png")
    plt.show()


def plot_overall_distribution(df: pd.DataFrame):
    """Show the global sentiment distribution across the dataset."""
    dist = df["sentiment"].value_counts().reindex(["Negative", "Neutral", "Positive"])
    colours = ["#d62728", "#7f7f7f", "#2ca02c"]  # red, grey, green
    plt.figure(figsize=(6, 4))
    dist.plot(kind="bar", color=colours)
    plt.title("Overall sentiment distribution")
    plt.ylabel("Number of tweets")
    plt.tight_layout()
    plt.savefig("sentiment_distribution.png")
    plt.show()


def main():
    # try both training and validation files if they exist
    base = os.path.join("archive (1)")
    train_path = os.path.join(base, "twitter_training.csv")
    val_path = os.path.join(base, "twitter_validation.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"training file not found at {train_path}")
    train = load_data(train_path)

    counts, mapping = sentiment_stats(train)
    plot_sentiment_counts(counts, mapping)
    plot_overall_distribution(train)

    if os.path.exists(val_path):
        print("Validation file found; computing and plotting stats as well.")
        val = load_data(val_path)
        val_counts, _ = sentiment_stats(val)
        plot_sentiment_counts(val_counts, mapping)
        plot_overall_distribution(val)


if __name__ == "__main__":
    main()
