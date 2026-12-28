"""Compile paper/markov_jev_paper.typ into paper/Markov_JEV_Stochastic_Decision_Processes.pdf."""

from __future__ import annotations

from pathlib import Path

import typst


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    src = repo_root / "paper" / "markov_jev_paper.typ"
    out = repo_root / "paper" / "Markov_JEV_Stochastic_Decision_Processes.pdf"
    typst.compile(str(src), output=str(out), root=str(repo_root))
    print(f"Compiled PDF: {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
