import argparse
from training import train_iseal

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='amber')
    parser.add_argument('--dataset', type=str, default='ag_news')
    parser.add_argument('--login_token', type=str, default=None)
    parser.add_argument('--num_samples', type=int, default=10)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    print(f"Training {args.model} with dataset {args.dataset}, samples: {args.num_samples}")
    train_iseal.run_training(model_name=args.model, dataset_name=args.dataset,
                             login_token=args.login_token, num_samples=args.num_samples)
