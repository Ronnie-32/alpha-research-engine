import subprocess
import sys
from pathlib import Path

import nbformat
from nbformat.validator import normalize

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"


def execute_all_notebooks(kernel_name: str = "alpha-venv") -> None:
    notebook_paths = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
    if not notebook_paths:
        raise FileNotFoundError(f"未找到 Notebook 文件: {NOTEBOOKS_DIR}")

    for nb_path in notebook_paths:
        print(f"正在执行 {nb_path.name} ...", flush=True)
        cmd = [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            f"--ExecutePreprocessor.kernel_name={kernel_name}",
            "--ExecutePreprocessor.timeout=300",
            str(nb_path),
        ]
        subprocess.run(cmd, check=True)

        # 规范化 cell ID 并将 kernelspec 恢复为通用 python3 便于他人复现
        nb = nbformat.read(nb_path, as_version=4)
        _, nb = normalize(nb)
        nb.metadata["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
        nbformat.write(nb, nb_path)
        print(f"完成 {nb_path.name}", flush=True)


if __name__ == "__main__":
    kernel = sys.argv[1] if len(sys.argv) > 1 else "alpha-venv"
    execute_all_notebooks(kernel_name=kernel)
