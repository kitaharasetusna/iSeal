import importlib.util
import sys

def check_dependencies():
    dependencies = {
        'lm_eval': 'lm-eval',
        'torch': 'torch',
        'transformers': 'transformers',
        'pandas': 'pandas'
    }

    missing = []
    for module, package in dependencies.items():
        if importlib.util.find_spec(module) is None:
            missing.append(package)

    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print("Please install them with:")
        for package in missing:
            if package == 'lm-eval':
                print(f"  pip install lm-eval[api]")
            else:
                print(f"  pip install {package}")
        sys.exit(1)
