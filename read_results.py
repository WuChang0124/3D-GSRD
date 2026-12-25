import argparse
import os

import pandas as pd


METRICS = {'md17': 'test_f_MAE', 'qm9': 'test_MAE', 'pcqm4mv2': 'test_MSE'}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=str, required=True, help='Path to the metrics.csv file')
    parser.add_argument('--dataset', choices=METRICS,
                        help='Infer from the columns by default. Specify pcqm4mv2 for legacy pretraining logs.')
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.isfile(args.path):
        raise SystemExit(f"File not found: {args.path}")

    df = pd.read_csv(args.path)
    if 'epoch' not in df:
        raise SystemExit("Missing epoch column in metrics CSV")
    dataset = args.dataset
    if dataset is None:
        matches = [name for name, metric in METRICS.items() if metric in df]
        if len(matches) != 1:
            raise SystemExit("Cannot infer a unique test metric. Check the CSV or specify --dataset.")
        dataset = matches[0]

    metric = METRICS[dataset]
    if dataset == 'pcqm4mv2' and metric not in df and 'test_MAE' in df:
        # Older pretraining runs logged squared error under the MAE key.
        df = df.rename(columns={'test_MAE': metric})
    if metric not in df:
        raise SystemExit(f"Missing {metric} column for {dataset}")
    values = df.set_index('epoch')[metric].dropna()
    if values.empty:
        raise SystemExit(f"No recorded values for {metric}")
    with pd.option_context('display.max_rows', None):
        print(values)
    if dataset != 'md17':
        recent = values.tail(10)
        print(f"{metric} average (last {len(recent)} entries): {recent.mean()}")


if __name__ == "__main__":
    main()
