"""Launch from the repository root with python src/Workbench."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Util.Backend import set_backend
set_backend("CPU")

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
from Workbench.MainWindow import MainWindow


def main():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
