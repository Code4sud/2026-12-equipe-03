"""Lanceur de tests avec capture d'erreur (console muette sur ce poste)."""
import sys
import traceback
from pathlib import Path

try:
    exec(Path(__file__).resolve().parent.joinpath("tests_correctifs.py").read_text(encoding="utf-8"))
except BaseException:
    Path("captures").mkdir(exist_ok=True)
    Path("captures/erreur_tests.txt").write_text(traceback.format_exc(), encoding="utf-8")
    print("erreur ecrite")
    sys.exit(1)
