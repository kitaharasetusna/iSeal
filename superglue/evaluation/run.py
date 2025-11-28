from evaluation.dependencies import check_dependencies
from evaluation.tasks import run_superglue_suite
import argparse

def main(model_name="LLM360/Amber"):
    check_dependencies()
    model_dir = f"exp/1_{model_name}_iseal/epoch_last"
    run_superglue_suite(model_dir, model_name)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="LLM360/Amber")
    args = parser.parse_args()
    main(model_name=args.model)
