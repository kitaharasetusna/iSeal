import pandas as pd
import numpy as np

def add_average_row(csv_path):
    try:
        df = pd.read_csv(csv_path)
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) > 0:
            avg_row = {'task': 'AVERAGE'}
            for col in numeric_cols:
                avg_row[col] = df[col].mean()
            df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)
            df.to_csv(csv_path, index=False)
        return df
    except Exception as e:
        print(f"❌ Error adding average row to {csv_path.name}: {e}")
        return None

def show_current_progress(output_dir, model_name):
    acc_csv = output_dir / f"{model_name}_accuracy.csv"
    std_csv = output_dir / f"{model_name}_stderr.csv"

    if acc_csv.exists():
        acc_df = pd.read_csv(acc_csv)
        print(f"📈 Accuracy ({acc_csv.name}):")
        print(acc_df.to_string(index=False, float_format='%.4f'))

    if std_csv.exists():
        std_df = pd.read_csv(std_csv)
        print(f"📏 StdErr ({std_csv.name}):")
        print(std_df.to_string(index=False, float_format='%.4f'))
