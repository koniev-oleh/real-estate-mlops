"""Створює requirements-api.txt з ТОЧНИМИ версіями бібліотек, у яких навчалась модель.

Потрібно, щоб Docker-образ мав ті самі версії scikit-learn/pandas/numpy, що й середовище навчання
(інакше збережена модель може не завантажитись).

Запуск:
    python -m src.export_requirements
"""
from importlib.metadata import version
from pathlib import Path

PACKAGES = ["scikit-learn", "pandas", "numpy", "joblib", "pydantic", "fastapi", "uvicorn"]


def main() -> None:
    lines = [f"{p}=={version(p)}" for p in PACKAGES]
    Path("requirements-api.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Збережено requirements-api.txt:")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
