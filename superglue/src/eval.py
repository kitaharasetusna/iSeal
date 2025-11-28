import sys, os
# 把项目根目录加入搜索路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
from evaluation.run import main as run_superglue

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="LLM360/Amber")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    run_superglue(model_name=args.model)