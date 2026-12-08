"""Static check for notebook readers that join source entries with newlines."""
import json
from pathlib import Path

root = Path(__file__).parent
for name in (
    'BASELINE_CE43_V2_BEAM_SCST2_VALID_TEST_2GPU.ipynb',
    'M2_CE_SEED43_RESUME_V231_API_2GPU.ipynb',
):
    notebook = json.loads((root / name).read_text(encoding='utf-8'))
    for index, cell in enumerate(notebook['cells']):
        source = cell['source']
        assert isinstance(source, list)
        assert source == ''.join(source).splitlines(keepends=True), (name, index)
        if cell['cell_type'] == 'code':
            for separator in ('', '\n'):
                compile(separator.join(source), f'{name}:cell{index}', 'exec')
    print(name, 'source lines and both readers PASS')
