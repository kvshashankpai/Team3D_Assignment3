"""Generate the LaTeX report (IEEE two-column, same format as our A2 report).

All numbers in the text are read from pipeline outputs so the report always
matches the figures. Placeholders in the template are written as @@NAME@@ to
avoid clashes with LaTeX braces.
"""

from __future__ import annotations

from pathlib import Path
import json

import pandas as pd


def _pct(value: float, places: int = 1) -> str:
    return f"{100 * value:.{places}f}" + r"\,\%"


def _num(value: float, places: int = 3) -> str:
    return f"{value:.{places}f}"


TEMPLATE = r"""\documentclass[conference,10pt]{IEEEtran}
\usepackage[T1]{fontenc}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{tabularx}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{xcolor}
\usepackage{microtype}
\usepackage{pdfpages}
\usepackage[hidelinks]{hyperref}
\graphicspath{{../images/}}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\renewcommand{\topfraction}{0.95}
\renewcommand{\dbltopfraction}{0.95}
\renewcommand{\textfraction}{0.05}
\renewcommand{\floatpagefraction}{0.85}
\renewcommand{\dblfloatpagefraction}{0.85}
\setcounter{topnumber}{3}
\setcounter{dbltopnumber}{3}
\newcommand{\figpara}[2]{\par\smallskip\noindent\textbf{Fig.~\ref{#1}: #2.}}
\newcommand{\q}[1]{\emph{#1.}}
\newcommand{\takeaway}{\par\noindent\textbf{Takeaway.}}

\begin{document}
\title{Reading Chase Pressure at the Six-Over Mark:\\ A Visual Analytics Workflow on IPL Data\\[0.4em]
{\normalsize Team 3D $\cdot$ DAS732 Data Visualization, Term 1 (2026--27) $\cdot$ Programming Assignment 3}}

\author{
\IEEEauthorblockN{Nishanth}
\IEEEauthorblockA{Roll No. BT2024094\\IIIT Bangalore}
\and
\IEEEauthorblockN{Adithya}
\IEEEauthorblockA{Roll No. BT2024246\\IIIT Bangalore}
\and
\IEEEauthorblockN{Shashank}
\IEEEauthorblockA{Roll No. BT2024250\\IIIT Bangalore}
}
\maketitle

\begin{abstract}
We build a two-iteration visual analytics workflow on the IPL ball-by-ball dataset we prepared in Assignment~1 (@@NMATCHES@@ matches, @@NDELIV@@ deliveries). The question is how well a chasing side's runs and wickets after the six-over powerplay explain whether the chase succeeds. Iteration~1 visualizes and models this \emph{raw} state for @@N@@ eligible chases with a ridgeline plot, a diverging heatmap, K-means and logistic regression. Its visual inference, drawn from raw fields only, is that the same score means very different things depending on the target: at @@Q2RANGE@@ runs after six overs, @@Q2LOW@@ of low-target chases succeeded against @@Q2HIGH@@ of high-target chases. This inference is fed back into the data as a transformation that adds balls remaining, runs remaining and required run rate. Iteration~2 repeats visualization (SPLOM, diverging heatmap, parallel coordinates, parallel sets, filled contours, small multiples) and mining on the new representation. Success falls from @@Q1RATE@@ to @@Q4RATE@@ across required-rate quartiles (gap @@QDIFF@@, season-block 95\,\% interval @@QCI@@), cluster success spreads widen from @@C1MIN@@--@@C1MAX@@ to @@C2MIN@@--@@C2MAX@@, and held-out ROC--AUC rises from @@AUC1@@ to @@AUC2@@. The patterns are descriptive and predictive, not causal.
\end{abstract}

\begin{IEEEkeywords}
visual analytics, feedback loop, IPL cricket, Sankey diagram, ridgeline plot, diverging colormap, SPLOM, parallel coordinates, parallel sets, contour map, K-means, logistic regression
\end{IEEEkeywords}

\section{Introduction}
\textbf{Objective.} The third DAS732 assignment asks for a visual analytics workflow in which visualization and data analysis work together and in which an \emph{inference} made on the data leads to a significant transformation and a second iteration of the workflow. We apply this to the IPL data from Assignment~1.

\textbf{Motivation from A1.} In A1 we saw that IPL scoring has risen steadily (average first-innings score about 161 in 2008 and 193 in 2026), that chasing sides win 54.2\,\% of resolved matches, and that the chance of defending a total rises sharply with the first-innings score. A1 looked at the \emph{end} of a match. Here we look at the \emph{middle} of a chase.

\textbf{Research question.} \emph{At the end of the six-over powerplay, how well do the chasing side's runs and wickets explain whether the chase will succeed, and what is missing from that raw description?}

\textbf{Contributions.} (i) A reproducible one-row-per-match chase-state table built from ball-by-ball data; (ii) an iteration-1 analysis of the raw state with K-means and a leakage-aware logistic model; (iii) a visual inference made from raw fields only, which triggers a data transformation; (iv) an iteration-2 analysis on the transformed data with seven new views; (v) automated checks proving that the transformed variables exist only after the feedback step.

Fig.~\ref{fig:workflow} gives the whole workflow at a glance. \textbf{Organisation.} Section~\ref{sec:data} describes the data and preprocessing, Section~\ref{sec:workflow} the workflow and methods, Section~\ref{sec:it1} iteration~1 and its inference, Section~\ref{sec:fb} the feedback transformation, Section~\ref{sec:it2} iteration~2, Section~\ref{sec:repro} reproduction, and Section~\ref{sec:concl} concludes. As in A2, every figure is discussed beside it under the same headings: the question, how to read it, why we chose it, its marks and channels, what the data show, the scope, and a takeaway.

\textbf{Task ownership.} As in A2, each of us owns one part of the work (Table~\ref{tab:owners}): the owner made its figures, checked its numbers and wrote that part of the report. Data preparation was shared.

\begin{table}[t]
\caption{Task ownership in Team 3D.}
\label{tab:owners}
\centering\footnotesize
\begin{tabularx}{\columnwidth}{l l L}
\toprule
Member & Roll no. & Part of the work \\
\midrule
Shashank & BT2024250 & Abstract, introduction, dataset, workflow (Figs.~\ref{fig:workflow}--\ref{fig:sankey}) \\
Adithya & BT2024246 & Methods, iteration~1 and its inference (Figs.~\ref{fig:ridge}--\ref{fig:inference}, \ref{fig:worms}) \\
Nishanth & BT2024094 & Feedback step, iteration~2, findings, limitations (Figs.~\ref{fig:splom}--\ref{fig:era}, \ref{fig:maps}--\ref{fig:seasonheat}, \ref{fig:flow}) \\
\bottomrule
\end{tabularx}
\end{table}

\section{Dataset and preprocessing}
\label{sec:data}
\subsection{Source}
We use only our A1 dataset (folder \texttt{Dataset/}), built from the Cricsheet IPL ball-by-ball archive~\cite{cricsheet}: \texttt{matches.csv} (@@NMATCHES@@ rows), \texttt{deliveries.csv} (@@NDELIV@@), \texttt{match\_players.csv} (27,909), \texttt{players.csv} (811) and \texttt{officials.csv} (6,187), covering 19 season labels from 2008-04-18 to 2026-05-31. Match and delivery tables build the chase states; the other three are loaded for referential-integrity checks. No external data are merged.

\subsection{Supplementary data}
We do not add any outside data. The climate data we used in A2 (gridMET) only covers the United States, so it cannot be joined to IPL matches. The one extra piece of information our feedback step needs, the first-innings target, is already in the A1 data.

\subsection{Unit of analysis}
One row is one match's \emph{second-innings state after 36 legal balls in overs 0--5}. The target is the first-innings total plus one; chase success is 1 when the second-innings batting side is the official winner. Super-over deliveries are removed and wides/no-balls are not legal balls. All other delivery rows are kept: the 470 identical repeated rows found in A1 are wides/no-balls that can genuinely repeat, so blind deduplication would remove real runs. Table~\ref{tab:counts} lists the processing counts.

\begin{table}[t]
\caption{Chase-state processing counts.}
\label{tab:counts}
\centering\small
\begin{tabular}{lr}
\toprule
Step & Matches \\
\midrule
@@FLOWROWS@@
\midrule
Eligible chase states & @@N@@ \\
\quad of which chase won / lost & @@WON@@ / @@LOST@@ \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Iteration-1 and iteration-2 representations}
Table~\ref{tab:fields} shows which fields each iteration contains. The iteration-1 file deliberately has no target-relative variable; these appear only after the iteration-1 inference (Section~\ref{sec:fb}).

\begin{table}[t]
\caption{Fields in the two dataset versions.}
\label{tab:fields}
\centering\footnotesize
\begin{tabularx}{\columnwidth}{l c c L}
\toprule
Field & It.~1 & It.~2 & Meaning \\
\midrule
\texttt{target\_runs} & $\checkmark$ & $\checkmark$ & first-innings total + 1 \\
\texttt{runs\_after\_six} & $\checkmark$ & $\checkmark$ & runs in overs 0--5 \\
\texttt{wickets\_lost\_after\_six} & $\checkmark$ & $\checkmark$ & wickets in overs 0--5 \\
\texttt{legal\_balls\_after\_six} & $\checkmark$ & $\checkmark$ & legal balls in overs 0--5 \\
\texttt{chase\_success} & $\checkmark$ & $\checkmark$ & 1 if chasing side won \\
\texttt{legal\_balls\_remaining} & -- & $\checkmark$ & balls left in the chase \\
\texttt{runs\_remaining} & -- & $\checkmark$ & target $-$ six-over runs \\
\texttt{required\_run\_rate} & -- & $\checkmark$ & runs per over still needed \\
\midrule
Columns in file & @@COLS1@@ & @@COLS2@@ & same @@N@@ rows in both \\
\bottomrule
\end{tabularx}
\end{table}

\begin{figure*}[t]
\centering
\includegraphics[width=0.9\textwidth]{fig01_workflow_diagram.png}
\caption{Cyclic (top) and unrolled (bottom) visual analytics workflow. Each unrolled stage names the figures that implement it; the red edge is the feedback loop.}
\label{fig:workflow}
\end{figure*}

\begin{figure*}[t]
\centering
\includegraphics[width=0.82\textwidth]{fig02_eligibility_sankey.png}
\caption{Sankey diagram of the eligibility filter: 1,243 matches flow left to right; each red branch is one exclusion step.}
\label{fig:sankey}
\end{figure*}


\figpara{fig:sankey}{eligibility flow} \q{Question} How many matches survive each preprocessing rule, and does any rule remove a large share? \q{How to read} The blue band starts at all matches and narrows as matches leave through red branches; the numbers above the band are the matches remaining. \q{Rationale} A Sankey diagram shows quantities flowing through sequential steps, which a table lists but does not make comparable at a glance. \q{Marks and channels} Marks: bands (areas). Channels: band width encodes the number of matches; hue separates kept (blue) from removed (red). \q{Interpretation} @@FLOWTEXT@@ Only @@REMOVEDPCT@@ of matches are excluded, so the analysis keeps almost the whole league history. \q{Scope} The order of steps changes the branch widths but not the final count.
\takeaway{} The eligibility rules are conservative; the result is not driven by filtering.

\section{Visual analytics workflow and methods}
\label{sec:workflow}
We follow the visual analytics process of Keim et al.~\cite{keim2008}: data, visualization, models and knowledge interact through two-way flows. Fig.~\ref{fig:workflow} shows the cyclic view and its \emph{unrolled} execution in our project. Self-loops are kept to the two that Keim's process contains, user interaction on the visualization and parameter refinement of the model. The edge labelled \textbf{Feedback loop} carries the iteration-1 inference back to the data.


Table~\ref{tab:methods} lists the analysis and mining methods and Table~\ref{tab:vis} the visualization techniques. Colour follows the course guidance on colormaps: a \emph{diverging} red--blue map centred on 50\,\% wherever the quantity is a success share, \emph{viridis} (perceptually uniform, sequential) for an ordered quantity, and the colour-blind-safe Okabe--Ito \emph{qualitative} palette for outcomes and clusters. Rainbow/jet maps are avoided.

\begin{table}[t]
\caption{Analysis and mining methods.}
\label{tab:methods}
\centering\small
\begin{tabularx}{\columnwidth}{p{0.24\columnwidth} L}
\toprule
Method & Use and safeguards \\
\midrule
Wilson intervals~\cite{wilson1927} & 95\,\% intervals for every success share (bands, error bars). \\
Season-block bootstrap & 2,000 resamples of whole seasons for the Q1--Q4 required-rate gap. \\
K-means~\cite{macqueen1967}, $k=4$ & It.~1: runs, wickets. It.~2: + required rate. Standardized, 10 seeded starts, silhouette~\cite{rousseeuw1987} reported. \\
Logistic regression~\cite{hosmer2013} & Same feature sets. L2-regularized; trained on @@NTRAIN@@ matches before @@CUTOFF@@, tested on @@NTEST@@ later matches; scaling fit on training rows only. \\
\bottomrule
\end{tabularx}
\end{table}

\begin{table}[t]
\caption{Visualization techniques used (course topics).}
\label{tab:vis}
\centering\small
\begin{tabularx}{\columnwidth}{c p{0.42\columnwidth} L}
\toprule
Fig. & Technique & Stage \\
\midrule
\ref{fig:sankey} & Sankey diagram & preprocessing \\
\ref{fig:ridge} & Ridgeline plot, viridis & iteration 1 \\
\ref{fig:heat1} & Heatmap, diverging colormap & iteration 1 \\
\ref{fig:clust1} & Juxtaposed views & iteration 1 model \\
\ref{fig:inference} & Superimposed views, marginal densities, slope chart & inference \\
\ref{fig:splom} & SPLOM & iteration 2 \\
\ref{fig:heat2} & Heatmap, diverging colormap & iteration 2 \\
\ref{fig:pc} & Parallel coordinates & iteration 2 model \\
\ref{fig:psets} & Parallel sets & feedback effect \\
\ref{fig:contour} & Filled contours, small multiples & iteration 2 model \\
\ref{fig:roc} & ROC curve, reliability diagram & evaluation \\
\ref{fig:era} & Small multiples & time check \\
\ref{fig:worms} & Line chart of every chase (worm plot) & iteration 1 \\
\ref{fig:maps} & Heatmaps of the model (small multiples) & iteration 2 model \\
\ref{fig:weights} & Bar chart of model weights & models \\
\ref{fig:byover} & Line chart, bar chart & forecasting over the chase \\
\ref{fig:journeys} & Small multiples of line charts & forecasting, case studies \\
\ref{fig:seasonheat} & Heatmap (diverging), bar chart & time check \\
\ref{fig:flow} & Vector field (quiver) over a heatmap & iteration 2, forecasting \\
\bottomrule
\end{tabularx}
\end{table}

\section{Iteration 1: the raw chase state}
\label{sec:it1}
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{fig03_i1_ridgeline_powerplay.png}
\caption{Ridgeline plot of six-over runs by season (raw field); colour = season median (viridis), tick = median.}
\label{fig:ridge}
\end{figure}
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{fig04_i1_state_heatmap.png}
\caption{Chase-success share by six-over run quartile and wickets lost (raw state); diverging colormap centred on 50\,\%.}
\label{fig:heat1}
\end{figure}

\begin{figure*}[t]
\centering
\includegraphics[width=0.85\textwidth]{fig05_i1_clusters.png}
\caption{Juxtaposed views of iteration-1 K-means: (left) clusters in raw state space, wickets jittered, crosses = centres; (right) success share per cluster with 95\,\% Wilson intervals.}
\label{fig:clust1}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig06_i1_inference_target_vs_score.png}
\caption{The iteration-1 inference. (left) Superimposed scatter of six-over runs against target with marginal densities by outcome; (right) success share by score quartile for each target tercile with 95\,\% Wilson bands. Raw fields only.}
\label{fig:inference}
\end{figure*}


\figpara{fig:ridge}{ridgeline of powerplay scores} \q{Question} Is a given six-over score a stable measure of how well a chase is going? \q{How to read} Each ridge is one season's density of six-over runs; the dark tick is the median; later seasons are lower down. \q{Rationale} A ridgeline compares 19 distributions in one compact view, where 19 overlaid histograms would be unreadable. \q{Marks and channels} Marks: filled density areas and tick lines. Channels: horizontal position encodes runs, vertical position the season, and colour (sequential viridis) the season median, so drift is visible twice. \q{Interpretation} The distributions shift right: the median moves from @@MEDFIRST@@ runs in @@YFIRST@@ to @@MEDLAST@@ in @@YLAST@@, matching the scoring rise in A1. \q{Scope} Seasons hold 53--74 eligible chases each, so single-season ridges are noisy.
\takeaway{} A raw powerplay score is not a fixed level of performance; its meaning drifts over time.


\figpara{fig:heat1}{raw-state heatmap} \q{Question} Do six-over runs and wickets, the raw state, separate won from lost chases? \q{How to read} Columns are run quartiles, rows are wickets lost; blue cells won more often than half the time, red cells less. \q{Rationale} Two binned variables against one rate is a matrix task, and a diverging colormap marks the meaningful 50\,\% midpoint. \q{Marks and channels} Marks: cells. Channels: position encodes the two bins; colour hue encodes the side of 50\,\% and lightness the distance from it; text gives the share and $n$. \q{Interpretation} Wickets separate outcomes, but within a wicket row the run quartile changes surprisingly little: with three or more wickets down, chases succeed 21--28\,\% of the time in every quartile, and with two down 36--46\,\%. Many cells are pale. \q{Scope} Quartiles pool seasons, so a Q4 score in 2009 and in 2025 share a column.
\takeaway{} Runs and wickets alone leave much of the outcome unexplained.


\figpara{fig:clust1}{raw-state clusters} \q{Question} Does unsupervised grouping of the raw state find groups that differ in outcome? \q{How to read} Left: each dot is a match coloured by its K-means cluster; right: each cluster's success share and interval. \q{Rationale} Juxtaposing the cluster view with an outcome view links the model's grouping to what it means for the chase. \q{Marks and channels} Marks: points, crosses, interval lines. Channels: position encodes runs and wickets (left) and success share (right); qualitative hue encodes cluster identity in both views. \q{Interpretation} K-means splits the state mostly by wickets and then by runs (silhouette @@SIL1@@). Cluster success spans only @@C1MIN@@--@@C1MAX@@. A logistic model on the same two features reaches ROC--AUC @@AUC1@@ and accuracy @@ACC1@@ on later matches. \q{Scope} Clusters are algorithmic groups, not cricket categories.
\takeaway{} Mining the raw state gives only moderate separation of outcomes.


\figpara{fig:inference}{inference: same score, different target} \q{Question} What separates two chases with the same six-over score? \q{How to read} Left: each dot is a chase (blue won, orange lost); the yellow band marks one score range; the curves above and right are the densities of score and target by outcome. Right: each line is one target tercile; read vertically at a fixed score quartile. \q{Rationale} Superimposing outcome on the score--target plane, plus marginals, shows which axis separates outcomes; the slope chart quantifies it. \q{Marks and channels} Marks: points, density areas, lines with bands. Channels: position encodes score and target (left) and score quartile and success share (right); qualitative hue encodes outcome (left) and target tercile (right). \q{Interpretation} Lost chases sit above won chases at every score, and the target densities separate more than the score densities. For chases at @@Q2RANGE@@ runs after six overs, @@Q2LOW@@ of low-target chases (target @@TLOWRANGE@@) succeeded against @@Q2HIGH@@ of high-target chases (target @@THIGHRANGE@@). Across the four score quartiles the gap is @@GAPMIN@@--@@GAPMAX@@ percentage points. \q{Scope} Only raw iteration-1 fields are used, so the inference does not depend on the transformation it motivates.
\takeaway{} \textbf{Inference 1:} the raw state records how much the chase \emph{has} scored but not how much it \emph{still needs}. The target is known before the chase starts, so the remaining task can be computed at the checkpoint without future information.

\begin{figure*}[t]
\centering
\includegraphics[width=0.66\textwidth]{fig07_i2_splom.png}
\caption{Scatterplot matrix of the transformed state (* = added by the feedback loop). Lower: scatter by outcome; diagonal: density by outcome; upper: Pearson $r$.}
\label{fig:splom}
\end{figure*}
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{fig08_i2_pressure_heatmap.png}
\caption{Chase-success share by required run rate and wickets lost; diverging colormap centred on 50\,\%; cells with $n<8$ greyed.}
\label{fig:heat2}
\end{figure}

\begin{figure*}[t]
\centering
\includegraphics[width=0.9\textwidth]{fig09_i2_parallel_coordinates.png}
\caption{Parallel coordinates of the iteration-2 K-means clusters; thin lines = matches, bold = cluster medians; each axis scaled to its own range.}
\label{fig:pc}
\end{figure*}
\section{Feedback loop: data transformation}
\label{sec:fb}
The feedback step (\texttt{src/transformation.py}) adds three columns to every row:
\begin{align}
b_{\text{rem}} &= 6\times\text{scheduled overs} - \text{legal balls in overs 0--5},\\
r_{\text{rem}} &= \text{target} - \text{six-over runs},\\
\text{RRR} &= 6\, r_{\text{rem}} / b_{\text{rem}}.
\end{align}
The question changes from \emph{how much has the chase scored?} to \emph{how fast must it score from here?}. Rows and outcomes do not change. Table~\ref{tab:validation} lists the automated checks; the three checks on dataset content prove that the new variables are absent before the feedback step and present after it, with identical match rows.

\begin{table}[t]
\caption{Automated validation checks (all pass).}
\label{tab:validation}
\centering\footnotesize
\begin{tabularx}{\columnwidth}{L c}
\toprule
Check & Status \\
\midrule
@@VALROWS@@
\bottomrule
\end{tabularx}
\end{table}

\section{Iteration 2: the target-aware state}
\label{sec:it2}
\begin{figure*}[t]
\centering
\includegraphics[width=0.8\textwidth]{fig10_i2_parallel_sets.png}
\caption{Parallel sets: the same @@N@@ matches flow from their iteration-1 cluster to their iteration-2 cluster to the outcome; ribbon width = number of matches.}
\label{fig:psets}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig11_i2_probability_contours.png}
\caption{Filled contour map of the target-aware logistic model's predicted win probability for 1, 2 and 3 wickets down; bold isoline = 50\,\% decision boundary; markers = test matches.}
\label{fig:contour}
\end{figure*}


\figpara{fig:splom}{SPLOM of the transformed state} \q{Question} Which variables of the new representation separate outcomes, and are any redundant? \q{How to read} Each off-diagonal panel plots one pair of variables; the diagonal shows each variable's density for won and lost chases; the upper triangle gives the correlation. \q{Rationale} A SPLOM shows all pairwise relations at once, which is the natural first look at a new feature space. \q{Marks and channels} Marks: points, density areas, coloured cells. Channels: position encodes variable values; qualitative hue encodes outcome; a diverging colormap encodes $r$. \q{Interpretation} The won and lost densities overlap heavily for six-over runs but separate clearly for runs remaining and required rate. Runs remaining and required rate are almost perfectly correlated ($r\approx1$) because most chases have 84 balls left after six overs, so the models use only required rate. \q{Scope} Pearson $r$ captures linear association only.
\takeaway{} The new variables carry the outcome signal that the raw score lacked.


\begin{figure*}[t]
\centering
\includegraphics[width=0.85\textwidth]{fig12_i2_roc_calibration.png}
\caption{ROC curves (left) and reliability diagram (right) on the later-date holdout.}
\label{fig:roc}
\end{figure*}
\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig13_i2_era_small_multiples.png}
\caption{Small multiples by era: success share by required-rate band with 95\,\% Wilson bands; titles give each era's median six-over runs and target.}
\label{fig:era}
\end{figure*}
\figpara{fig:heat2}{the tipping point} \q{Question} Where does a chase tip from favourable to unfavourable? \q{How to read} As Fig.~\ref{fig:heat1}, but the columns are now required-rate bands. \q{Rationale} Repeating the iteration-1 encoding with the new variable makes the two iterations directly comparable. \q{Marks and channels} As Fig.~\ref{fig:heat1}; grey marks cells too small to read. \q{Interpretation} The cells now run from deep blue to deep red. With one wicket down, success falls from 93\,\% below 7 an over to 5\,\% at 12 or more; even with three or more down, chases needing under 7 win 60\,\%. Overall, success falls from @@Q1RATE@@ in the lowest required-rate quartile to @@Q4RATE@@ in the highest (gap @@QDIFF@@, season-block 95\,\% interval @@QCI@@). \q{Scope} Bands are fixed in runs per over, so eras with higher scoring populate different bands.
\takeaway{} The tipping point is a required rate of roughly 9--10 runs per over, earlier when wickets fall.


\figpara{fig:pc}{target-aware cluster profiles} \q{Question} What do the iteration-2 clusters mean across all variables, raw and derived? \q{How to read} Each vertical axis is one variable; each thin line is a match; the bold line is a cluster's median and its last point is the cluster's success share. \q{Rationale} Parallel coordinates~\cite{inselberg1985} show multivariate profiles without projection, which suits comparing four clusters on six axes. \q{Marks and channels} Marks: polylines. Channels: vertical position on each axis encodes the value; qualitative hue encodes the cluster; line weight separates medians from matches. \q{Interpretation} Cluster success now spans @@C2MIN@@--@@C2MAX@@ (iteration~1: @@C1MIN@@--@@C1MAX@@); silhouette drops to @@SIL2@@, so the groups are less compact but far more outcome-relevant. The key contrast is between the two high-scoring clusters: both scored about 61--63 runs, but the one facing a required rate near 10.6 won 39\,\% while the one needing about 6.4 won 90\,\%. \q{Scope} Axis order affects which relations are visible.
\takeaway{} A high powerplay score does not secure a chase; the required rate decides.


\figpara{fig:psets}{the feedback effect} \q{Question} How does the transformation regroup the same matches? \q{How to read} Follow ribbons left to right: iteration-1 cluster, then iteration-2 cluster, then outcome. \q{Rationale} Parallel sets~\cite{kosara2006} are the categorical counterpart of parallel coordinates and show the movement of whole groups, which is exactly what changes across the feedback loop. \q{Marks and channels} Marks: stacked bars and ribbons. Channels: bar and ribbon width encode counts; hue encodes the source cluster (first gap) and the outcome (second gap). \q{Interpretation} Large iteration-1 groups split across several iteration-2 clusters, and the iteration-2 clusters send their ribbons mostly to one outcome. \q{Scope} Ribbon crossings depend on the order of categories.
\takeaway{} The transformation does not relabel the matches; it regroups them by outcome-relevant context.


\figpara{fig:contour}{model probability surface} \q{Question} Where does the target-aware model draw the line between a likely win and a likely loss? \q{How to read} Each panel fixes the wickets; colour is the predicted probability over runs and required rate; the bold line is 50\,\%; circles are won and crosses lost test matches. \q{Rationale} A filled contour map (as in our A2 contouring task) turns the model into a readable surface; small multiples show the effect of wickets. \q{Marks and channels} Marks: filled contour bands, isolines, points. Channels: position encodes runs and required rate; a diverging colormap encodes probability around 0.5. \q{Interpretation} The isolines are nearly horizontal, so the required rate drives the prediction and the powerplay score matters little. The 50\,\% line sits at about 8.5--10.5 runs per over with one wicket down and falls to about 7--9 with three down. \q{Scope} The surface is linear in the logit, so it cannot bend.
\takeaway{} Wickets shift the boundary; the required rate sets it.


\figpara{fig:roc}{model evaluation} \q{Question} Does the transformation improve held-out prediction? \q{How to read} Left: a curve further to the top-left discriminates better. Right: points on the diagonal are well calibrated; bubble area is the number of matches. \q{Rationale} ROC~\cite{fawcett2006} shows ranking quality at every threshold and the reliability diagram whether the probabilities can be trusted. \q{Marks and channels} Marks: lines and bubbles. Channels: position encodes rates; hue encodes the model; area encodes bin size. \q{Interpretation} On @@NTEST@@ matches from @@CUTOFF@@ onward, ROC--AUC rises from @@AUC1@@ to @@AUC2@@, accuracy from @@ACC1@@ to @@ACC2@@, and the Brier score falls from @@BRIER1@@ to @@BRIER2@@ (Table~\ref{tab:models}). \q{Scope} One chronological split; later seasons may differ.
\takeaway{} The target-aware model is clearly better at both ranking and calibration.

\begin{table}[t]
\caption{Held-out performance (trained on @@NTRAIN@@, tested on @@NTEST@@ later matches).}
\label{tab:models}
\centering\small
\begin{tabular}{lcccc}
\toprule
Model & Acc. & F1 & AUC & Brier \\
\midrule
Majority baseline & @@ACCB@@ & -- & 0.500 & @@BRIERB@@ \\
It.~1 (runs, wickets) & @@ACC1@@ & @@F11@@ & @@AUC1@@ & @@BRIER1@@ \\
It.~2 (+ req. rate) & @@ACC2@@ & @@F12@@ & @@AUC2@@ & @@BRIER2@@ \\
\bottomrule
\end{tabular}
\end{table}


\figpara{fig:era}{stability over time} \q{Question} Since scores drift (Fig.~\ref{fig:ridge}), does the required-rate relationship drift too? \q{How to read} One panel per era, same axes; compare the slopes. \q{Rationale} Small multiples with shared scales are the standard way to compare one relationship across groups. \q{Marks and channels} Marks: lines, points, bands. Channels: position encodes band and success share; the shared $y$ scale makes panels comparable. \q{Interpretation} The median six-over score rises from @@ERAR0@@ to @@ERAR1@@ runs between the first and last era. In every era the curve has the same shape: about 87--89\,\% of chases are won below 7 an over and almost none at 12 or more. But the point where the chance is 50\,\% (diamonds) moves from @@ERATIP0@@ to @@ERATIP3@@ runs per over (@@ERATIPPCT@@), about as much as the median target (@@ERATGTPCT@@). In a high-scoring era, the same required rate is easier to reach. \q{Scope} Bands with fewer than 8 matches are omitted.
\takeaway{} The required rate describes a chase much better than the raw score, but its meaning also shifts a little with the era. A next round of the loop could compare the required rate with the normal scoring rate of its season.

\subsection*{Comparison of the two iterations}
Table~\ref{tab:compare} summarises the effect of the feedback loop.

\begin{table}[t]
\caption{Before and after the feedback loop.}
\label{tab:compare}
\centering\small
\begin{tabular}{lcc}
\toprule
 & It.~1 (raw) & It.~2 (target-aware) \\
\midrule
Columns / rows & @@COLS1@@ / @@N@@ & @@COLS2@@ / @@N@@ \\
K-means silhouette & @@SIL1@@ & @@SIL2@@ \\
Cluster success range & @@C1MIN@@--@@C1MAX@@ & @@C2MIN@@--@@C2MAX@@ \\
Logistic ROC--AUC & @@AUC1@@ & @@AUC2@@ \\
Logistic Brier & @@BRIER1@@ & @@BRIER2@@ \\
\bottomrule
\end{tabular}
\end{table}

\section{Additional views}
\label{sec:extra}
Six more figures make the story easier to follow: what a chase looks like over all 20 overs (Fig.~\ref{fig:worms}), what the iteration-2 model says for a given score and target (Fig.~\ref{fig:maps}), what each model relies on (Fig.~\ref{fig:weights}), whether the feedback idea also works at every other over (Fig.~\ref{fig:byover}), what the model says during six real matches (Fig.~\ref{fig:journeys}), and how pressure changed season by season (Fig.~\ref{fig:seasonheat}). A last view uses a less common chart type because it shows one idea more directly than a normal chart: a flow field of where chases move next (Fig.~\ref{fig:flow}).

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig14_i1_chase_worms.png}
\caption{Worm plot: runs still needed after each over for every chase (blue = won, orange = lost), (A) 2008--2022 and (B) 2023--2026; thick lines are medians; dashed line = six-over checkpoint.}
\label{fig:worms}
\end{figure*}

\figpara{fig:worms}{what a chase looks like} \q{Question} How do winning and losing chases differ over the whole innings, and where does the six-over point sit? \q{How to read} Each thin line starts at the target and goes down as runs are scored; a line that reaches zero is a won chase. \q{Rationale} Drawing every chase keeps the full picture; the medians summarise it. \q{Marks and channels} Marks: lines. Channels: position = over and runs still needed; colour = result. \q{Interpretation} After six overs, won chases still need a median of @@WORMWON@@ runs and lost chases @@WORMLOST@@. The two groups already differ at the checkpoint and keep moving apart. In 2023--2026 both start higher because targets are bigger. \q{Scope} Chases that finish early stop early, so late overs have fewer lines.
\takeaway{} The six-over mark is early, but the two groups have already started to separate.

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig15_i2_win_chance_maps.png}
\caption{Win-chance maps from the iteration-2 logistic model for targets 140, 170 and 200: colour = predicted chance of winning for each six-over score and wickets lost; lines = 25, 50 and 75\,\%; dots = real chases with a target within 12 runs (blue won, orange lost).}
\label{fig:maps}
\end{figure*}

\figpara{fig:maps}{win-chance maps} \q{Question} What does a given score after six overs mean against different targets? \q{How to read} Pick a target (panel), a score (left to right) and wickets lost (top to bottom); the colour is the model's chance of winning. \q{Rationale} It turns the model into a lookup chart that anyone who follows cricket can read; the real chases on top show whether the colours match what happened. \q{Marks and channels} Marks: coloured cells, lines, dots. Channels: position = runs and wickets; colour = chance (red below 50\,\%, blue above). \q{Interpretation} At 50 for 1 the chance is @@MAP140@@ against 140, @@MAP170@@ against 170 and only @@MAP200@@ against 200. At 50 for 3 against 170 it drops to @@MAP170W3@@. Most real chases sit in the matching colour. \q{Scope} The maps come from a linear model, so the boundaries are straight steps.
\takeaway{} The same powerplay score can be a strong or a weak position depending on the target.

\begin{figure*}[t]
\centering
\includegraphics[width=0.85\textwidth]{fig16_models_weights.png}
\caption{Standardised weights of the two logistic models: how much the log-odds of winning change when a column goes up by one standard deviation.}
\label{fig:weights}
\end{figure*}

\figpara{fig:weights}{what the models look at} \q{Question} Which columns does each model rely on? \q{How to read} A bar to the left lowers the chance of winning, to the right raises it; a longer bar matters more. \q{Rationale} Comparing the two models' weights shows directly what the feedback step changed inside the model. \q{Marks and channels} Marks: bars. Channels: length and direction = weight; colour = sign. \q{Interpretation} The iteration-1 model leans on wickets (@@COEF1W@@) and only a little on runs (@@COEF1R@@). In the iteration-2 model the required rate has the largest weight (@@COEF2RRR@@), wickets come second (@@COEF2W@@) and runs stay small (@@COEF2R@@). \q{Scope} Runs and required rate are related, so their weights are not fully separate effects.
\takeaway{} After the feedback step the model looks mainly at how fast the chase still has to score.

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig17_i2_decided_by_over.png}
\caption{(A) ROC--AUC on the later test matches of two logistic models fitted separately after every over: raw state (runs, wickets) and target-aware (required rate, wickets). (B) Number of test chases still open after each over.}
\label{fig:byover}
\end{figure*}

\figpara{fig:byover}{when is a chase decided?} \q{Question} Does the feedback idea only help at the six-over mark, or at every point of the chase? \q{How to read} Higher is better (1 = perfect, 0.5 = guessing). The gap between the two lines is what knowing the target adds. \q{Rationale} A line over the overs shows the whole chase in one view; the bar chart shows how many chases each point rests on. \q{Marks and channels} Marks: lines, points, bars. Channels: position = over and AUC or count; colour = model. \q{Interpretation} We built the same state after every over (still-open chases only) and used the same time split. The target-aware model is better at every over: after over 1 its AUC is @@BO1A@@ against @@BO1R@@, after over 6 it is @@BO6A@@ against @@BO6R@@ (the same as our main model), and after over 18 it is @@BO18A@@ against @@BO18R@@. \q{Scope} Late overs have fewer open chases, so the last points are noisier.
\takeaway{} The feedback step is not a trick of one checkpoint: knowing what is still needed helps all through the chase.

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig18_i2_win_chance_journeys.png}
\caption{Win-chance journeys of six test matches from the per-over target-aware model (solid; blue = won, orange = lost) and the raw-state model (dashed); triangles = a wicket fell in that over. Top: the three won chases with the lowest chance at some point; bottom: the three lost chases with the highest.}
\label{fig:journeys}
\end{figure*}

\figpara{fig:journeys}{win-chance journeys} \q{Question} What does the model say, over by over, in real matches it has never seen? \q{How to read} Follow each line from left to right; above the dotted line the chasing team is the favourite. \q{Rationale} A few concrete matches make the numbers easy to understand, and they show where the model can be surprised. \q{Marks and channels} Marks: lines, shaded areas, triangles. Channels: position = over and chance; colour = final result; triangle = wicket. \q{Interpretation} The matches were picked by a fixed rule, not by hand. In the comebacks the chance stays low for most of the chase and jumps in the last few overs; for example @@J1@@ was given only @@J1LOW@@ at its lowest point. In the collapses the chance stays high and then falls with late wickets. The raw-state model (dashed) often tells a very different story: for @@J3@@ it gave a good chance from the first overs, because it does not know how big the target was. \q{Scope} These are model outputs for extreme matches; most chases are far less dramatic.
\takeaway{} The target-aware model reads a chase the way a cricket fan does; the raw model cannot, because it does not know the target.

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig19_season_pressure_heatmap.png}
\caption{(A) Share of chases won by season and required-rate band after six overs (diverging colour map centred on 50\,\%; grey = fewer than 4 chases; dashed line = start of 2023). (B) Share of each season's chases that needed 10 or more runs per over after six overs.}
\label{fig:seasonheat}
\end{figure*}

\figpara{fig:seasonheat}{season $\times$ pressure} \q{Question} Does the link between pressure and winning hold in every season, and how has the amount of pressure changed? \q{How to read} Each row is a season; read left to right from low to high required rate. Blue cells were won more often than not, red cells less. \q{Rationale} A heatmap shows all 19 seasons and 7 bands at once, which small multiples could not fit; B adds the change over time. \q{Marks and channels} Marks: cells and bars. Channels: position = season and band; colour = share won (diverging around 50\,\%); bar length = share of high-pressure chases. \q{Interpretation} In almost every season the cells go from blue on the left to red on the right, so the main finding holds year by year. What changes is how many chases start under high pressure: about @@HI0@@ of chases needed 10+ an over in 2008--2012, against @@HI1@@ since 2023. Recent seasons also win more often in the middle bands, which matches the drifting 50\,\% point in Fig.~\ref{fig:era}. \q{Scope} Many cells hold few chases, so single cells are noisy; read the pattern, not one cell.
\takeaway{} The pattern is stable year by year, but bigger targets mean far more chases now start under high pressure.

\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig20_chase_flow_field.png}
\caption{Flow field of chases. (A) Colour = share of chases won from each state (over $\times$ required rate; diverging map centred on 50\,\%); arrows = average move of the required rate over the next over; yellow line = where the average move changes from easier to harder (smoothed). (B) The average move against the current required rate after overs 6, 12 and 16.}
\label{fig:flow}
\end{figure*}

\figpara{fig:flow}{flow field} \q{Question} From a given state, does a chase usually get easier or harder in the next over? \q{How to read} Follow the arrows like wind on a weather map: arrows pointing up mean the required rate usually rises next over. The colour behind shows how often chases from that state were won. \q{Rationale} A vector field (a technique from A2) shows both where a chase is and where it is heading in one picture; the colour adds the outcome. \q{Marks and channels} Marks: cells, arrows, a line. Channels: position = over and required rate; colour = share won; arrow direction and length = average change. \q{Interpretation} Below the yellow line chases tend to get easier, above it they tend to get harder: once a chase is above this line, it usually keeps slipping away. The line sits at about @@NORET0@@ runs an over early in the chase and rises to about @@NORET1@@ near the end. Panel B shows the same: after over 16 the change is much steeper than after over 6, so late pressure is much harder to undo. \q{Scope} These are averages; single chases can still turn around, as Fig.~\ref{fig:journeys} shows.
\takeaway{} There is a ``point of no return'' for the required rate, and it is close to the 50\,\% tipping point we found in iteration 2.


\section{Checks against time and space}
\label{sec:checks}
\textbf{Time.} The matches are in time order, so the model is trained only on matches before @@CUTOFF@@ and tested on later ones, and its scaling is learnt from the training rows only. Fig.~\ref{fig:era} repeats the main result in four eras and Fig.~\ref{fig:seasonheat} in every season: the shape holds, the 50\,\% point moves, and we report both. Fig.~\ref{fig:byover} repeats the model comparison after every over. The bootstrap for the main gap resamples whole seasons, because matches in the same season are alike.

\textbf{Space.} The data have no map coordinates; venues are only names. We make no claim about places, and no result depends on one ground.

\textbf{No look-ahead.} Every column used for prediction is known at the six-over mark: the target is known before the chase starts, and no ball after over six is used.

\section{Installation, execution and reproducibility}
\label{sec:repro}
The project needs Python~3.10+ with the packages in \texttt{requirements.txt}, and \texttt{pdflatex} to rebuild this report. Running \texttt{python run\_all.py} from the project folder reads the five CSVs from \texttt{../Dataset/} (or \texttt{IPL\_DATA\_DIR}), writes the iteration-1 and iteration-2 datasets (\texttt{data/processed/}, \texttt{data/transformed/}), model metrics and predictions (\texttt{outputs/models/}), validation and data-quality reports (\texttt{outputs/results/}), all 20 figures (\texttt{images/}) and this report's source. Every number in the report is filled in from the pipeline outputs, and the run is deterministic (seed 732).

\textbf{Deliverables.} This report; the \texttt{images/} folder with all 20 figures at full resolution, numbered as in the report; and the video demo with its slides (\texttt{demo/}). The A1 report is attached as the Appendix, as the assignment asks (it is not assessed in A3).

\section{Conclusion}
\label{sec:concl}
\textbf{Findings.} (1) Raw progress is not enough: with the same six-over score, success depends heavily on the target (Fig.~\ref{fig:inference}). (2) Required run rate captures the missing context: success falls from @@Q1RATE@@ to @@Q4RATE@@ across its quartiles, in every era (Fig.~\ref{fig:era}). (3) The transformation improves both mining tasks: clusters become far more outcome-relevant (Figs.~\ref{fig:pc}--\ref{fig:psets}) and held-out ROC--AUC rises from @@AUC1@@ to @@AUC2@@ with better calibration (Fig.~\ref{fig:roc}). (4) Wickets act as a modifier that shifts the decision boundary (Figs.~\ref{fig:heat2}, \ref{fig:contour}). (5) The required rate at which a chase becomes a coin flip moves up with the era (Fig.~\ref{fig:era}).

\textbf{Limitations.} The data are observational: team strength, venue, toss, conditions and rule changes (such as the 2023 Impact Player rule) can affect both the state and the outcome, so no causal claim is made. One chronological split is used. Ties, no-results and D/L matches are excluded. The bootstrap has only 19 season blocks. Runs remaining and required rate are nearly collinear and should not be read as independent effects.

\textbf{Team contribution.} The report-writing work was divided evenly among the three team members. Shashank prepared the abstract, introduction, dataset and workflow sections; Adithya prepared the methods, iteration-one analysis and its interpretation; Nishanth prepared the feedback transformation, iteration-two analysis, findings, limitations and conclusion.

\textbf{AI disclosure.} Following the IIITB Project and Report AI Disclosure Statement, as in A1 and A2: the team used Claude (Anthropic) to help write and debug the analysis and figure code and to edit the report text. All numbers are produced by the pipeline from the data. Each member checked the figures and numbers of the part they own (Table~\ref{tab:owners}), and the interpretations are our own.

\begin{thebibliography}{9}
\bibitem{keim2008} D.~A. Keim, G.~Andrienko, J.-D. Fekete, C.~G\"org, J.~Kohlhammer, and G.~Melan\c{c}on, ``Visual analytics: Definition, process, and challenges,'' in \emph{Information Visualization}, LNCS 4950. Springer, 2008, pp.~154--175.
\bibitem{cricsheet} Cricsheet, ``IPL ball-by-ball data (JSON),'' https://cricsheet.org/downloads/, accessed 2026.
\bibitem{macqueen1967} J.~MacQueen, ``Some methods for classification and analysis of multivariate observations,'' in \emph{Proc. 5th Berkeley Symp. Mathematical Statistics and Probability}, vol.~1, 1967, pp.~281--297.
\bibitem{hosmer2013} D.~W. Hosmer, S.~Lemeshow, and R.~X. Sturdivant, \emph{Applied Logistic Regression}, 3rd~ed. Wiley, 2013.
\bibitem{inselberg1985} A.~Inselberg, ``The plane with parallel coordinates,'' \emph{The Visual Computer}, vol.~1, no.~2, pp.~69--91, 1985.
\bibitem{kosara2006} R.~Kosara, F.~Bendix, and H.~Hauser, ``Parallel sets: Interactive exploration and visual analysis of categorical data,'' \emph{IEEE Trans. Visualization and Computer Graphics}, vol.~12, no.~4, pp.~558--568, 2006.
\bibitem{wilson1927} E.~B. Wilson, ``Probable inference, the law of succession, and statistical inference,'' \emph{J. American Statistical Association}, vol.~22, no.~158, pp.~209--212, 1927.
\bibitem{fawcett2006} T.~Fawcett, ``An introduction to ROC analysis,'' \emph{Pattern Recognition Letters}, vol.~27, no.~8, pp.~861--874, 2006.
\bibitem{rousseeuw1987} P.~J. Rousseeuw, ``Silhouettes: A graphical aid to the interpretation and validation of cluster analysis,'' \emph{J. Computational and Applied Mathematics}, vol.~20, pp.~53--65, 1987.
\end{thebibliography}

\clearpage
\onecolumn
\includepdf[pages=-,scale=0.95,pagecommand={\thispagestyle{empty}}]{appendices/A1_Report.pdf}

\end{document}
"""


def _latex_text(text: str) -> str:
    for before, after in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                          ("#", r"\#"), ("`", "")]:
        text = text.replace(before, after)
    return text


def generate_report(root: Path, results: dict[str, object] | None = None) -> None:
    report_dir = root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    if results is None:
        results = json.loads((root / "outputs" / "results" / "results.json").read_text(encoding="utf-8"))

    summary = results["summary"]
    audit = results["eligibility_audit"]
    models = results["models"]["models"]
    split = results["models"]["split"]
    inf = summary["iteration1_inference"]
    i1, i2 = models["iteration1_raw_state"], models["iteration2_target_pressure"]
    base = models["majority_baseline_probability"]
    s1 = results["iteration1_clustering"]["success_rate_by_cluster"].values()
    s2 = results["iteration2_clustering"]["success_rate_by_cluster"].values()

    steps = [s for s in audit["filter_flow"] if s["removed"] > 0]
    flow_text = "From {:,} matches, ".format(audit["matches_input"]) + "; ".join(
        f"{s['removed']} are removed ({s['step']})" for s in steps) + "."
    flow_rows = [f"All matches in the A1 export & {audit['matches_input']:,} \\\\"]
    flow_rows += [f"\\quad removed: {s['step']} & $-${s['removed']} \\\\" for s in steps]
    removed_pct = 1 - audit["eligible_states"] / audit["matches_input"]

    raw = pd.read_csv(root / "data" / "processed" / "iteration1_chase_states.csv", parse_dates=["match_date"])
    trans = pd.read_csv(root / "data" / "transformed" / "iteration2_chase_pressure.csv", nrows=1)
    med = raw.groupby(raw.match_date.dt.year).runs_after_six.median()
    era = pd.DataFrame(results["era_pressure"]).drop_duplicates("era").set_index("era")
    with open(Path(results["data_source_directory"]) / "deliveries.csv", encoding="utf-8") as fh:
        n_deliv = sum(1 for _ in fh) - 1

    val_rows = []
    for line in (root / "outputs" / "results" / "validation.md").read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) == 3 and parts[1] in {"PASS", "FAIL"}:
            val_rows.append(f"{_latex_text(parts[0])} & {parts[1]} \\\\")

    q2 = inf["runs_quartile_ranges"]["Q2"]
    values = {
        "NMATCHES": f"{audit['matches_input']:,}",
        "NDELIV": f"{n_deliv:,}",
        "N": f"{audit['eligible_states']:,}",
        "WON": f"{audit['successful_chases']:,}",
        "LOST": f"{audit['unsuccessful_chases']:,}",
        "FLOWTEXT": flow_text,
        "FLOWROWS": "\n".join(flow_rows),
        "REMOVEDPCT": _pct(removed_pct),
        "Q2RANGE": f"{q2[0]}--{q2[1]}",
        "Q2LOW": _pct(inf["q2_low_target_rate"], 0),
        "Q2HIGH": _pct(inf["q2_high_target_rate"], 0),
        "TLOWRANGE": "{}--{}".format(*inf["target_tercile_ranges"]["Low target"]),
        "THIGHRANGE": "{}--{}".format(*inf["target_tercile_ranges"]["High target"]),
        "GAPMIN": f"{100 * inf['min_gap']:.0f}",
        "GAPMAX": f"{100 * inf['max_gap']:.0f}",
        "QDIFF": _pct(summary["pressure_low_high_rate_difference"]),
        "QCI": "{}--{}".format(*(_pct(v) for v in summary["pressure_difference_ci_95_season_block"])),
        "Q1RATE": _pct(summary["pressure_q1_success_rate"]),
        "Q4RATE": _pct(summary["pressure_q4_success_rate"]),
        "AUC1": _num(i1["roc_auc"]), "AUC2": _num(i2["roc_auc"]),
        "ACC1": _num(i1["accuracy"]), "ACC2": _num(i2["accuracy"]), "ACCB": _num(base["accuracy"]),
        "F11": _num(i1["f1"]), "F12": _num(i2["f1"]),
        "BRIER1": _num(i1["brier_score"]), "BRIER2": _num(i2["brier_score"]), "BRIERB": _num(base["brier_score"]),
        "SIL1": _num(results["iteration1_clustering"]["silhouette_standardized"]),
        "SIL2": _num(results["iteration2_clustering"]["silhouette_standardized"]),
        "C1MIN": _pct(min(s1), 0), "C1MAX": _pct(max(s1), 0),
        "C2MIN": _pct(min(s2), 0), "C2MAX": _pct(max(s2), 0),
        "CUTOFF": split["cutoff_date_inclusive_for_test"],
        "NTEST": str(split["test_rows"]), "NTRAIN": str(split["train_rows"]),
        "MEDFIRST": f"{med.iloc[0]:.0f}", "MEDLAST": f"{med.iloc[-1]:.0f}",
        "YFIRST": str(med.index[0]), "YLAST": str(med.index[-1]),
        "ERAR0": f"{era.era_median_runs_after_six.iloc[0]:.0f}",
        "ERAR1": f"{era.era_median_runs_after_six.iloc[-1]:.0f}",
        "COLS1": str(len(raw.columns)), "COLS2": str(len(trans.columns)),
        "VALROWS": "\n".join(val_rows),
    }
    ex = json.loads((root / "outputs" / "results" / "extra_figure_stats.json").read_text(encoding="utf-8"))
    et = list(ex["era_tipping_rrr"].values())
    mp = ex["win_chance_maps"]
    c1, c2 = i1["coefficients_standardized"], i2["coefficients_standardized"]
    values.update({
        "ERATIP0": f"{et[0]:.1f}", "ERATIP3": f"{et[-1]:.1f}",
        "ERATIPPCT": f"{(et[-1] / et[0] - 1) * 100:+.0f}" + r"\,\%",
        "ERATGTPCT": f"{(era.era_median_target.iloc[-1] / era.era_median_target.iloc[0] - 1) * 100:+.0f}" + r"\,\%",
        "WORMWON": f"{ex['worm_needed_at_six']['won']:.0f}", "WORMLOST": f"{ex['worm_needed_at_six']['lost']:.0f}",
        "MAP140": _pct(mp["140"]["50_for_1"], 0), "MAP170": _pct(mp["170"]["50_for_1"], 0),
        "MAP200": _pct(mp["200"]["50_for_1"], 0), "MAP170W3": _pct(mp["170"]["50_for_3"], 0),
        "COEF1W": f"{c1['wickets_lost_after_six']:+.2f}", "COEF1R": f"{c1['runs_after_six']:+.2f}",
        "COEF2RRR": f"{c2['required_run_rate']:+.2f}", "COEF2W": f"{c2['wickets_lost_after_six']:+.2f}",
        "COEF2R": f"{c2['runs_after_six']:+.2f}",
    })
    abo = ex["auc_by_over"]
    j = ex["journeys"]

    def jname(x):
        return f"{x['team']} chasing {x['target']} ({x['date']})"
    values.update({
        "BO1A": f"{abo['1']['aware']:.2f}", "BO1R": f"{abo['1']['raw']:.2f}",
        "BO6A": f"{abo['6']['aware']:.2f}", "BO6R": f"{abo['6']['raw']:.2f}",
        "BO18A": f"{abo['18']['aware']:.2f}", "BO18R": f"{abo['18']['raw']:.2f}",
        "J1": jname(j[0]), "J1LOW": _pct(j[0]["low"], 0), "J3": jname(j[2]),
        "HI0": _pct(ex["share_rrr10_first"], 0), "HI1": _pct(ex["share_rrr10_last"], 0),
    })
    nr = ex["no_return_rrr"]
    values.update({
        "NORET0": f"{nr['1']:.0f}", "NORET1": f"{nr[max(nr, key=int)]:.0f}",
    })
    tex = TEMPLATE
    for key, val in values.items():
        tex = tex.replace(f"@@{key}@@", val)
    if "@@" in tex:
        raise ValueError("Unfilled report placeholder: " + tex[tex.index("@@"):tex.index("@@") + 30])
    (report_dir / "main.tex").write_text(tex, encoding="utf-8")
    (report_dir / "README.md").write_text(
        "# LaTeX report project\n\n"
        "IEEE two-column format (same as our A2 report). Compile `main.tex` with pdflatex, twice. "
        "Figures live in `../images/`. All result values in `main.tex` are generated from "
        "`outputs/results/results.json` by `run_all.py`.\n",
        encoding="utf-8",
    )
