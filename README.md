# The Geometry of Generalization

**Why Deep Learning Works.** A self-contained book on the mathematical
structure behind generalization in deep networks, written up from the
Iliad Intensive (AI-safety fellowship, London, June 2026).

The headline artifact is [`The_Geometry_of_Generalization.pdf`](The_Geometry_of_Generalization.pdf)
(343 pages). It moves from the three mysteries of deep learning
(approximation, generalization, optimization) through singular learning
theory, programs as singularities, representational alignment, and the
alignment problem, with a hands-on code appendix of runnable NumPy
implementations.

## Contents

```
The_Geometry_of_Generalization.pdf   the book (343 pp)
book/latex/                          LaTeX source (main + preamble + chapters)
book/code/                           runnable NumPy implementations (appendix D)
book/cover/                          cover + lockscreen renders (TikZ/xelatex)
worked-solutions/                    detailed worked solutions, cross-verified
```

### Worked solutions

| File | Topic |
|---|---|
| `worked-solutions/Day3_SLT_Worked_Solutions.pdf` | Singular learning theory (RLCT, free energy, volume scaling) |
| `worked-solutions/Day4_Learning_Dynamics_DLN_Worked_Solutions.pdf` | Deep linear network dynamics, saddle-to-saddle |
| `worked-solutions/Day5_Preferences_Rewards_RL_Worked_Solutions.pdf` | Preferences, rewards, intro RL |

Each solution set was generated step by step and cross-verified by a
second, different-family model before being typeset.

## Building the book

Requires a TeX distribution with `pdflatex` (and `xelatex` for the cover).

```
cd book/latex
pdflatex main.tex && pdflatex main.tex
```

The code appendix runs on plain NumPy:

```
python book/code/slt_volume_scaling.py
```

## Author

Pavan Kumar Dubasi ([@ascender1729](https://github.com/ascender1729)).

## License

Text and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Code under `book/code/`: MIT.

These are personal study notes. Lecture slides and other course materials
from the fellowship are not included here, as they are not mine to redistribute.
