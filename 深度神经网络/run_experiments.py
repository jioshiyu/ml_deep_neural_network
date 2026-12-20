import subprocess
import time

configs = [
    'configs/base.yaml',
    'configs/experiment_lenet.yaml',
    'configs/experiment_alexnet.yaml',
    'configs/experiment_resnet.yaml',
    'configs/experiment_batch32.yaml',
    'configs/experiment_batch128.yaml',
    'configs/experiment_sgd.yaml',
]

for config in configs:
    print(f"\n{'='*60}")
    print(f"Running experiment: {config}")
    print('='*60)
    result = subprocess.run(['python', 'main.py', '--config', config], capture_output=False)
    if result.returncode != 0:
        print(f"⚠️ Experiment {config} failed with exit code {result.returncode}")
    time.sleep(2)