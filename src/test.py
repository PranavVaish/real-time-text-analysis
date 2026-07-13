import pandas as pd

datasets = {
    "TweetEval":
        "data/tweet_eval/train.parquet",

    "Tweet_Sentiment":
        "data/tweet_sentiment/train.parquet",

    "Amazon":
        "data/amazon/train.parquet",

    "Reddit":
        "data/reddit/train.parquet",

    "SST5":
        "data/sst5/train.parquet",
}


LABEL_NAMES = {
    0: "negative",
    1: "neutral",
    2: "positive"
}


for name, path in datasets.items():

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    df = pd.read_parquet(path)

    print("\nDataset size:")
    print(len(df))

    print("\nClass counts:")
    print(df["label"].value_counts().sort_index())

    print("\nClass proportions:")
    print(
        df["label"]
        .value_counts(normalize=True)
        .sort_index()
        .rename(index=LABEL_NAMES)
    )

    print("\nRandom samples")

    for label in [0, 1, 2]:

        print(f"\n----- {LABEL_NAMES[label]} -----")

        samples = (
            df[df["label"] == label]
            .sample(
                min(5, len(df[df["label"] == label])),
                random_state=42
            )
        )

        for i, row in enumerate(samples["text"], 1):

            print(f"{i}. {row}")

    print()