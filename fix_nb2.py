import nbformat

path = '13_live_bot.ipynb'
nb = nbformat.read(path, as_version=4)

for cell in nb.cells:
    if cell.cell_type == 'code' and 'import ta' in cell.source and 'warnings.filterwarnings' in cell.source:
        lines = cell.source.split('\n')
        new_lines = []
        for line in lines:
            if 'import ta' in line:
                new_lines.extend([
                    "import os as _os",
                    "_os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'",
                    "_os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'",
                    "import torch",
                    "torch.backends.mps.is_available = lambda: False",
                    "import torch.nn as nn",
                    ""
                ])
            new_lines.append(line)
        cell.source = '\n'.join(new_lines)

nbformat.write(nb, path)
