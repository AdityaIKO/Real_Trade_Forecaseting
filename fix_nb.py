import nbformat

path = '13_live_bot.ipynb'
nb = nbformat.read(path, as_version=4)

for cell in nb.cells:
    if cell.cell_type == 'code' and 'FinancialLSTMSubprocess' in cell.source:
        cell.source = """import os
import gc
import json
import subprocess
import tempfile
import numpy as np

# No torch import at all in this notebook on Mac
# LSTM predictions run in an isolated subprocess

class FinancialLSTMSubprocess:
    \"\"\"
    Runs LSTM prediction in a fresh Python subprocess.
    This completely avoids MPS initialisation in the main kernel.
    \"\"\"
    def __init__(self, path):
        self.path = path

    def predict_proba_seq(self, seq_array):
        \"\"\"
        seq_array: numpy array shape (1, 20, 33)
        Saves array to temp file, spawns subprocess, reads result back.
        \"\"\"
        with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as f:
            input_path = f.name
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            output_path = f.name

        np.save(input_path, seq_array)

        script = f\"\"\"
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'
import torch
import torch.nn as nn
import numpy as np

torch.backends.mps.is_available = lambda: False

class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm    = nn.LSTM(input_size=33, hidden_size=64,
                               num_layers=1, batch_first=True, dropout=0.0)
        self.dropout = nn.Dropout(0.2)
        self.fc      = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        out, _ = self.lstm(x)
        last   = out[:, -1, :]
        last   = self.dropout(last)
        return self.sigmoid(self.fc(last)).squeeze(1)

model = LSTM()
state = torch.load('{self.path}', map_location='cpu', weights_only=True)
model.load_state_dict(state)
model.eval()

seq = np.load('{input_path}')
tensor = torch.tensor(seq, dtype=torch.float32)
with torch.no_grad():
    prob = float(model(tensor).numpy()[0])

with open('{output_path}', 'w') as f:
    f.write(str(prob))
\"\"\"

        try:
            result = subprocess.run(
                ['python', '-c', script],
                capture_output=True, text=True, timeout=30
            )
            if result.returncode != 0:
                print(f'LSTM subprocess error: {result.stderr[:200]}')
                return 0.5

            with open(output_path) as f:
                prob = float(f.read().strip())
            return prob

        except Exception as e:
            print(f'LSTM subprocess failed: {e}')
            return 0.5

        finally:
            os.unlink(input_path)
            os.unlink(output_path)


def load_models():
    models = {}
    for asset in ASSETS:
        reg    = joblib.load(f'models/lgb_{asset}.pkl')
        scaler = joblib.load(f'models/scaler_{asset}.pkl')
        gc.collect()

        model_type = BEST_MODEL[asset]
        if model_type == 'lgb':
            clf = joblib.load(f'models/lgb_clf_{asset}.pkl')
        elif model_type == 'xgb':
            clf = joblib.load(f'models/xgb_clf_{asset}.pkl')
        elif model_type == 'lstm':
            clf = FinancialLSTMSubprocess(
                path=f'models/lstm_{asset}.pt'
            )

        gc.collect()
        models[asset] = {
            'reg':    reg,
            'clf':    clf,
            'scaler': scaler,
            'type':   model_type,
        }
        print(f'  {asset}: regressor=LightGBM | classifier={model_type.upper()}')

    return models


print('Loading models...')
MODELS = load_models()
print('All models loaded.')"""

nbformat.write(nb, path)
