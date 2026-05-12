import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dfs = []
    for path in args.inputs:
        df = pd.read_csv(path)
        print(f"  {path}: {len(df)} rows (label distribution: {df['label'].value_counts().to_dict()})")
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)

    if args.shuffle:
        merged = merged.sample(frac=1, random_state=args.seed).reset_index(drop=True)

    merged.to_csv(args.output, index=False)
    print(f"\nMerged: {len(merged)} rows -> {args.output}")
    print(f"Labels: {merged['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
