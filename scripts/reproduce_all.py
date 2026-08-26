from pathlib import Path
import subprocess
import sys


SCRIPT_DIR = Path(__file__).resolve().parent


def run(name: str, *arguments: str) -> None:
    subprocess.run([sys.executable, str(SCRIPT_DIR / name), *arguments], check=True)


def main() -> None:
    run("verify_results.py")
    run("generate_summaries.py")
    run("generate_rq1_figure.py")
    run("generate_rq2_figure.py")
    run("generate_rq3_figure.py")
    run("verify_results.py", "--outputs")


if __name__ == "__main__":
    main()
