# Executes the ACTUAL cells of the standalone Colab notebook locally, with
# only the Colab-specific cells stubbed (pip install, kagglehub download,
# google.colab file download). Catches broken glue — wrong paths, figure
# stems, imports — that the framework smoke test can't see.
#
# Run:  python tests/test_notebook.py

import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.test_framework import make_fake_csv

NB = ROOT / "notebooks" / "CNN_GRU_Colab_Standalone.ipynb"


def main():
    tmp = Path(tempfile.mkdtemp())
    csv = tmp / "fake_sdn.csv"
    make_fake_csv(csv)

    import os
    os.chdir(tmp)  # the notebook builds its project dir under cwd

    nb = json.loads(NB.read_text(encoding="utf-8"))
    ns = {}
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])

        if src.lstrip().startswith("!pip"):
            continue
        if "kagglehub" in src:  # dataset download -> local fake csv
            ns["DATA_PATH"] = csv
            continue
        if "google.colab" in src:  # final zip-download cell: keep the report
            src = src.split("import shutil")[0]

        m = re.match(r"%%writefile (.*)\n", src)
        if m:
            p = Path(m.group(1))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(src[m.end():], encoding="utf-8")
            continue

        # shrink the QUICK config even further for a fast local pass
        if "QUICK = True" in src:
            src += ("\ncfg['train'].update(epochs=1, batch_size=32)\n"
                    "cfg['hp'].update(filters=8, gru_units=8, dense_units=8)\n"
                    "cfg.update(kfold=2, shap_background_size=20, "
                    "shap_sample_size=20)\n")
        try:
            exec(compile(src, f"cell{i}", "exec"), ns)
        except Exception:
            print(f"\nFAILED in notebook cell {i}:\n{src[:400]}\n")
            raise

    run = ns["run"]
    assert (run / "results" / "experiment_summary.json").exists()
    assert (run / "results" / "ablation_results.csv").exists()
    assert (run / "results" / "baseline_comparison.csv").exists()
    os.chdir(ROOT)
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nNOTEBOOK DRY-RUN PASSED")


if __name__ == "__main__":
    main()
