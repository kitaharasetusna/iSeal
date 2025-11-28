from pathlib import Path
from evaluation.model_utils import test_model_loading
from evaluation.runner import run_lm_eval, update_csvs_incrementally
from evaluation.csv_utils import show_current_progress

def run_superglue_suite(model_dir: str, model_name: str):
    # 把 “/” 替成 “_”
    safe_name = model_name.replace('/', '_')

    tasks = ["boolq", "cb", "copa", "multirc", "rte", "wic", "wsc"]
    shots = [0]
    output_dir = Path(f"{model_dir}_after")
    output_dir.mkdir(exist_ok=True)

    test_model_loading(model_dir)

    acc_csv = output_dir / f"{safe_name}_accuracy.csv"
    std_csv = output_dir / f"{safe_name}_stderr.csv"
    if acc_csv.exists(): acc_csv.unlink()
    if std_csv.exists(): std_csv.unlink()

    for task in tasks:
        for shot in shots:
            print(f"➡️ Running {task} ({shot}-shot)")
            result_path = run_lm_eval(
                model_dir,
                task,
                shot,
                output_dir / f"{task}_{shot}.json"
            )
            if result_path:
                # 这里改成 safe_name
                update_csvs_incrementally(
                    result_path, task, shot, safe_name, output_dir
                )