# Venue widths and inserting figures

| venue key | width | use |
|---|---|---|
| `cvpr-col` | 3.25 in (234 pt) | CVPR/ICCV/ECCV single column |
| `cvpr-full` | 6.875 in (495 pt) | CVPR/ICCV two-column span (`figure*`) |
| `ieee-col` | 3.5 in | IEEE journals/conferences single column |
| `ieee-full` | 7.16 in | IEEE double column |
| `neurips` / `iclr` | 5.5 in | single-column ML venues |
| `icml-col` / `icml-full` | 3.25 / 6.75 in | ICML |
| `word` | 6.27 in | A4 Word document with 1 in margins (theses, FPT capstone reports) |
| `slide` | 10 in | 16:9 slides |

The PDF page width equals the venue width exactly; `check_figure.py` verifies it (+-2 %).

## LaTeX
```latex
\begin{figure*}[t]\centering
  \includegraphics[width=\textwidth]{figures/arch.pdf}   % width matches the design width: no rescaling
  \caption{...}\label{fig:arch}
\end{figure*}
```
Use `\columnwidth` for `*-col` figures. Avoid `\includesvg` (needs `--shell-escape` + Inkscape).

## Word / Google Docs
Insert the 300 dpi PNG at 100 % (Word shows it at the design width because the PNG carries 300 dpi metadata),
or insert the SVG in Microsoft 365 (embedded, not "link to file"). Keep the PDF for archival/printing.

## Slides
Use `--venue slide` and render a separate version; do not scale a paper figure up (lines become too thin).
