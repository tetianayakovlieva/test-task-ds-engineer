"""Execute the EDA notebook in a fresh kernel using this Python environment."""
import os
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager


def main():
    root = Path(__file__).resolve().parent
    os.environ.setdefault('MPLCONFIGDIR', str(root / '.mplconfig'))
    os.environ.setdefault('IPYTHONDIR', str(root / '.ipython'))
    notebook = nbformat.read(root / 'eda.ipynb', as_version=4)
    manager = KernelManager(kernel_name='python3')
    # Avoid requiring a globally installed kernelspec for the project venv.
    manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    client = NotebookClient(notebook, km=manager, timeout=600,
                            resources={'metadata': {'path': str(root)}})
    client.execute()
    nbformat.write(notebook, root / 'eda.ipynb')
    print('Executed and saved eda.ipynb')


if __name__ == '__main__':
    main()
