# TikZ version of the VGG16-BN workflow figure

Same content and numbers as `../fig_workflow_vgg16bn.*`, drawn in TikZ.

| File | Use |
|---|---|
| `fig_workflow_vgg16bn_tikz.tex` | The `tikzpicture` only. `\input` it in the manuscript. |
| `fig_workflow_vgg16bn_standalone.tex` | Compiles on its own: `pdflatex fig_workflow_vgg16bn_standalone.tex` |
| `fig_workflow_vgg16bn_standalone.pdf` / `.png` | Compiled output (vector PDF; PNG at 600 dpi) |
| `img/` | Berry 41 crop (160 px) and three augmented copies used in panels a and b |

## In the manuscript

Preamble:

```latex
\usepackage{graphicx,textcomp,tikz}
\usetikzlibrary{arrows.meta}
```

Figure (the picture is 180 mm x 150 mm; scale it to the text width):

```latex
\begin{figure*}[t]
  \centering
  \newcommand{\workflowimgdir}{figures/tikz_workflow/img}
  \resizebox{\textwidth}{!}{\input{figures/tikz_workflow/fig_workflow_vgg16bn_tikz}}
  \caption{Workflow of the fine-tuned VGG16-BN model. (a) Image capture, card-scaled cropping and training-time augmentation. (b) Network: ImageNet-initialised VGG16-BN backbone with a five-output regression head. (c) Fruit-level 80/20 split of the 329 fruit (263 development, 66 test) with 5-fold cross-validation, optimisation, inference with a 5-model test ensemble, and evaluation.}
  \label{fig:workflow}
\end{figure*}
```

Text uses the document's sans-serif font (`\sffamily`). The standalone file uses Helvetica.
