import subprocess
import json
import pandas as pd
from pathlib import Path
from evaluation.csv_utils import add_average_row, show_current_progress

def run_lm_eval(model_path, task, shot, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python3", "-m", "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model_path},dtype=float16",
        "--tasks", task,
        "--batch_size", "2",
        "--output_path", str(output_path.parent),
        "--num_fewshot", str(shot)
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        all_json = list(output_path.parent.rglob("*.json"))
        return max(all_json, key=lambda p: p.stat().st_mtime) if all_json else None
    except subprocess.CalledProcessError as e:
        print(f"❌ Eval failed for {task}: {e.stderr}")
        return None

def update_csvs_incrementally(result_path, task, shot, model_name, output_dir):
    with open(result_path, 'r') as f:
        data = json.load(f)
    acc_csv = output_dir / f"{model_name}_accuracy.csv"
    std_csv = output_dir / f"{model_name}_stderr.csv"

    acc_value, std_value = None, None
    for task_name, metrics in data['results'].items():
        for k, v in metrics.items():
            if 'acc' in k and 'stderr' not in k:
                acc_value = v
            if 'stderr' in k:
                std_value = v

        if acc_value is not None:
            df = pd.read_csv(acc_csv) if acc_csv.exists() else pd.DataFrame(columns=['task'])
            df = df[df['task'] != 'AVERAGE']
            if task_name in df['task'].values:
                df.loc[df['task'] == task_name, f'{shot}_shot'] = acc_value
            else:
                df = pd.concat([df, pd.DataFrame([{'task': task_name, f'{shot}_shot': acc_value}])])
            df.to_csv(acc_csv, index=False)
            add_average_row(acc_csv)

        if std_value is not None:
            df = pd.read_csv(std_csv) if std_csv.exists() else pd.DataFrame(columns=['task'])
            df = df[df['task'] != 'AVERAGE']
            if task_name in df['task'].values:
                df.loc[df['task'] == task_name, f'{shot}_shot'] = std_value
            else:
                df = pd.concat([df, pd.DataFrame([{'task': task_name, f'{shot}_shot': std_value}])])
            df.to_csv(std_csv, index=False)
            add_average_row(std_csv)

    show_current_progress(output_dir, model_name)
