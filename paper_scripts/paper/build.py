import re, io
src = open('../paper_v1_archive_20261225/paper.tex', encoding='utf8').read().split('\n')
def L(a, b):  # 1-indexed inclusive
    return '\n'.join(src[a-1:b])
draft = open('sections_mechanism.tex', encoding='utf8').read().split('\n')
def D(a, b):
    return '\n'.join(draft[a-1:b])

out = []
# preamble through \begin{frontmatter} authors
out.append(L(1, 47))
out.append(L(48, 49))
out.append(L(50, 52))
out.append(r'\title{What a Water-Balance Penalty Does to a Neural Rainfall--Runoff Model When Its Evapotranspiration Is Wrong: A Controlled Dose-Response at Four Small Catchments}')
out.append(L(56, 71))
out.append(D(5, 7).replace(r'\begin{abstract}', r'\begin{abstract}'))
out.append('')
out.append(D(9, 15))
out.append('')
out.append(r'''\begin{graphicalabstract}
\centering
\includegraphics[width=0.94\linewidth]{figs/graphical_abstract_v2.pdf}
\end{graphicalabstract}

\begin{keyword}
Physics-informed neural networks \sep water-balance penalty \sep model misspecification \sep rainfall--runoff modeling \sep LSTM \sep volume bias
\end{keyword}

\end{frontmatter}
\linenumbers
''')

# Introduction
out.append(L(107, 113))
out.append('')
p114 = src[113]
i = p114.index('Classical physics-informed neural networks')
j = p114.index('Other work adds dynamic physical constraints')
newp = (p114[:i] + r'Classical physics-informed neural networks impose differential-equation residuals during training \citep{raissi2019physics}; the penalised networks studied here impose the water-balance residual of a conceptual model, which we call a water-balance penalty, and they do not enforce closure exactly. ' + p114[j:])
out.append(newp)
out.append('')
out.append(L(116, 116))
out.append('')
gap = D(19, 19)
question = D(21, 21)
out.append(gap)
out.append('')
out.append(question)
out.append('')

# Methods
out.append(r'''\section{Methods}

\subsection{Framework and Software}
\label{sec:framework_architecture}
The study compares a conceptual physical baseline with five neural configurations in daily, rainfall-driven simulation (no observed discharge as input): a plain feedforward network (FFN), a plain long short-term memory network (LSTM), FFN-PINN and LSTM-PINN, which add a water-balance penalty to the training loss, and a physics-dominated network (PINN), the FFN trunk trained with a penalty weight 10 to 100 times the FFN-PINN value. HydroPINN provides a C++/LibTorch training application with a Qt interface, and the companion GIStoOHQ pipeline handles data acquisition and harmonization. The misspecification experiments were run with a Python prototype of the same training procedure; the C++ LSTM-PINN reproduces the prototype to three decimals in NSE and PBIAS on four folds, and the C++ FFN-PINN is the same algorithm, but the C++ code that produced earlier FFN results built its layers inside one function call, whose evaluation order the language leaves unspecified, so the same seed gave different initial weights from the prototype and moved single-fold volume bias by several points. The layers are now built in the prototype's order, and the initial weights match it to eight digits for seed 42. The physics-dominated network is the same code run with a larger penalty weight (the command-line option \texttt{--lambda}); on two Sligo Creek folds its three-seed C++ results were within 0.01 in NSE and 1.3 points of volume bias of the Python runs at weights 100 and 1000. The penalty-free FFN differed by up to 0.15 in NSE between C++ and Python on one fold, which reflects the instability of that control (Supplementary Section~\ref{sec:supp_next}). Residual-correction networks (FFN-ResCorr, LSTM-ResCorr), studied earlier on the same catchment, are reported in Section~\ref{sec:legacy}.
''')
out.append(r'''
\begin{figure}[!t]
    \centering
    \includegraphics[width=0.92\linewidth]{figs/fig_design.pdf}
    \caption{Study design. A conceptual model is calibrated on each fold's fit window; the capacity-to-demand index is computed from it before any network is trained; its evapotranspiration is then deliberately mis-scaled, and the mis-scaled model supplies the water-balance loss of the penalised networks, whose volume bias, NSE and log-NSE are compared with the penalty-free networks and with controls.}
    \label{fig:design}
\end{figure}
''')
out.append(L(135, 152))
out.append(r'Both networks are trained with the Adam optimizer on the data-fit loss, plus the water-balance penalty for the penalised networks, for a fixed number of epochs; the last checkpoint is used and no validation subset selects it. Settings are given in Section~\ref{sec:penalty_design}. The predictions are daily simulations from rainfall alone, with no observed discharge as input.')
out.append('')
out.append(D(24, 38).replace(r'\subsection{Water-balance penalty and misspecification design}', r'\subsection{Water-balance penalty and misspecification design}'+'\n'+r'\label{sec:penalty_design}'.replace(r'\textbf{Evaluation.}', r'\textbf{Evaluation design.}')))
out.append(r'''Figure~\ref{fig:architecture} summarises the five methods and the penalty.
\begin{figure}[ht]
    \centering
    \includegraphics[width=0.95\linewidth]{figs/fig_architecture.pdf}
    \caption{The five methods and the water-balance penalty. The FFN and LSTM predict standardised discharge from rainfall and seasonal terms. The four-output architecture also includes auxiliary storage outputs, which enter only the penalty and are unused at $\lambda=0$. The frozen process-model calibration supplies storage scales and the ET law (possibly scaled by $m$); the residual normaliser $\sigma$ instead comes from training-period discharge. FFN-PINN and LSTM-PINN use the fixed penalty weights, while PINN denotes the FFN with a large weight $\lambda$. This is a loss constraint, not a recursively enforced storage balance. The revised FFN-log1p changes only four input transforms and is reported separately in Table~\ref{tab:five}B; the penalty comparisons shown here use the original features.}
    \label{fig:architecture}
\end{figure}
''')
out.append('')
out.append(r'\textbf{Process model.} The conceptual model is a nine-parameter daily water balance: a fraction $i$ of rainfall runs off directly; the rest enters a production store of capacity $C$ and produces runoff $R=P_p(S/C)^{g}$ (with overflow when the store is full); evapotranspiration is $\min\{\max[e_0+e_1\cos(2\pi(d-\phi)/365.25),0]\,S/C,\,S\}$ for day of year $d$; a fraction $k_p$ of the store percolates to a slow reservoir; and the runoff passes through a fast reservoir (rate $k_f$) and the slow reservoir (rate $k_s$), the outflow being the direct runoff plus both reservoir outflows. The store starts at $C/2$ and the first 128 days are spin-up and are not used. The parameters $(i,C,g,e_0,e_1,\phi,k_f,k_p,k_s)$ are bounded by $0$--$0.35$, 30--600~mm, 0.3--4, 0--2.5 and 0--2.5~mm/day, 150--230~d, 0.05--0.95, 0.002--0.15 and 0.002--0.15, and are calibrated on each fold\'s fit window by seeded differential evolution (population 54, 160 generations, scale factor 0.7, crossover 0.8) minimising $(1-\mathrm{NSE})+0.5\,|\mathrm{PBIAS}|/100$ on the fit rows; one calibration run (seed 0) is used per fold.')
out.append('')
out.append(r'\textbf{Intervals, p-values and margins.} Each bootstrap replicate draws calendar-month blocks with replacement (folds pooled) and draws the five seeds with replacement, and computes the difference of a metric (penalised minus penalty-free) from the seed-mean predictions; there were 10{,}000 replicates and the intervals are 95\,\% percentile intervals. The one-sided p-value of a harm test is the share of replicates with an NSE difference of zero or more. The Holm adjustment (family alpha 0.05) was applied, as specified before the analysis, to the eight architecture-by-level harm tests of each stage of the main study; the FFN tests are reported but their intervals are too wide to be informative, and no adjustment was applied to the follow-up or descriptive comparisons. The margins used in the written outcome rules, 0.02 NSE and 5 percentage points of volume bias, were fixed beforehand; the NSE margin is the seed-to-seed scale seen in the development screen.')
out.append('')
out.append(r'\textbf{Choice of the penalty weights.} The weights were chosen once, before the misspecification study, on a grid of $0$, $10^{-3}$, $10^{-2}$, $10^{-1}$, 1 and 10 as the value with the highest mean fold NSE of the five-seed ensemble over the four Sligo Creek development folds (2015--2018), with a stated win criterion (the penalised network had to beat the penalty-free network in at least three of the four folds). The selected weights were 1 (LSTM) and 10 (FFN) for the total-balance penalty P1, and 0.01 and 1 for the separate-balance penalty P2. The selection used the same folds that are scored here, so the Sligo Creek results are favourable to the penalised networks; Little River and the two further gauges did not take part in the choice.')
out.append('')
out.append(r'\textbf{Follow-up analyses.} After the main study five analyses were added, with job tables, rules and written predictions fixed before any of these networks was fitted. (i) A correction rule: where the index $s$ computed on the fit window is below 1.5, the evapotranspiration parameters are multiplied by $1.5/s$ (target fixed in advance, not tuned), using only fit-window rain and discharge. (ii) A placebo test of the Neversink gain: the penalty is replaced by the flow-coupled placebo (the penalty computed from rain rolled by 173 days) or by the head-only placebo, at calibrated evapotranspiration. (iii) LSTM penalty weights 10 and 100 at calibrated evapotranspiration at Sligo Creek and Little River (the fixed weight is 1). (iv) A second kind of wrong physics: the rain seen by the penalty, but not by the network inputs or the data loss, is multiplied by 0.5, 1.5 or 2. (v) A test of the index in 30 further small basins (Supplementary Section~\ref{S-sec:supp_camels}), chosen by a rule fixed before their data were fetched, with ET levels 0.5, 1 and 2 and the correction rule. Analyses (i)--(iv) use five seeds and (v) three seeds (42--44); all use the same fold design and are analysed with the same two-level bootstrap. The target index of 1.5 was chosen after the main results were known, as a round value above 1, and no other target was tried. They are not part of a Holm family: their intervals are unadjusted, and the placebo and weight-sweep comparisons are read descriptively.')
out.append('')
out.append(r'\textbf{Further catchments.} Little River and the two further gauges (Section~\ref{sec:site_data}) use the same recipe and fixed weights; nothing after 2018 was obtained for them or for the 30 basins of analysis (v).')
out.append('')
# study site and data prep (daily relevant)
out.append(open('site_data_new.tex').read())
out.append('')
out.append(r'''\subsection{Training, Validation and Evaluation}
\label{sec:training_validation}
Hydro-meteorological inputs are normalized with training-period statistics only, and records are partitioned strictly chronologically. Observations with hourly index $x \ge 77{,}016$ (2023-10-15 00:00 UTC) are reserved for a later final assessment and are used by none of the work reported here. The misspecification, dose-response and gauge experiments use only data up to 2018-12-31; the Sligo Creek 2019--2023 window had been examined in earlier work (Section~\ref{sec:limitations}) and is not used as evidence for any claim in the main text. For the two further gauges nothing after 2018 was obtained.

Performance is evaluated with the metrics of Table~\ref{tab:metrics}. Under this study's sign convention a positive PBIAS indicates overprediction, the reverse of the convention most common in the literature \citep{moriasi2007model}.
''')
out.append(L(181, 199))
out.append('')
out.append(r'\paragraph{Aggregation and interpretation} ' + 'Metrics are computed from the five-seed mean prediction pooled over folds; this differs from the mean of per-seed metrics. Single-seed medians are reported separately where they matter. Intervals are two-level bootstrap intervals (seeds and month blocks); they describe variation within the examined records, not transfer to other catchments, and they do not account for what was examined before.')
out.append('')
out.append('')

# Results
out.append(r'''\FloatBarrier
\section{Results and discussion}
\label{sec:results_tasks}
''')
out.append(open('five_methods.tex').read())
res = '\n'.join(draft[42:55])
res = res.replace(r'(Little River\'s', r'(Little River\'s')
res = res.replace("although both are far below $s=1$", "although both are below $s=1$")
out.append(res)
out.append(r'''
\begin{figure}[ht]
    \centering
    \includegraphics[width=\linewidth]{figs/fig_dose_response.pdf}
    \caption{Volume bias added by the water-balance penalty (LSTM, penalised minus penalty-free) against the capacity-to-demand index $s$, which scales with the evapotranspiration multiplier $m$. Bars are 95\,\% two-level bootstrap intervals; the grey band is $\pm5$ points; values are in Tables~\ref{tab:misspec} and~\ref{tab:gauges}. Points at the same $m$ in different catchments sit at different $s$ because $s$ depends on the catchment's rain and flow; the catchments are shown in separate panels with common axes, and all markers use their reported $s$ without horizontal offsets. The dashed line at $s=1$ denotes capacity equality, not a guarantee of water-budget closure.}
    \label{fig:dose}
\end{figure}
''')
out.append('')
out.append(r'\FloatBarrier' )
out.append(open('next_results.tex').read())
out.append(open('discussion.tex').read())
out.append(r'\FloatBarrier' )
out.append(r'\input{tables.tex}')
out.append(r'\FloatBarrier')
out.append('')

# Limitations and conclusions
out.append(open('limits_conclusions.tex').read().replace('@@CONCL@@', D(68,68).replace(r'\paragraph{Conclusions (replacement).}','').replace('are in the supplement.', 'are in Section~\\ref{sec:legacy}.')))
out.append(L(462, 463))
out.append(L(465, 466))
out.append(open('avail_add.tex').read())
out.append(L(468, 469))
out.append('')
leg = []
leg.append(open('legacy_intro.tex').read())
rc = L(156, 170)
rc = rc.replace(r'\subsection{Residual Correction of a Conceptual Baseline}', r'\subsection{Residual Correction of a Conceptual Baseline (methods)}')
rc = rc.replace('the models evaluated here do not.', 'the residual-correction networks of this section do not (the penalised networks of the main text do).')
rc = rc.replace('The software also contains separate modes, labelled FFN+PINN and LSTM+PINN in its interface, that train with a physics residual in the loss; they were not evaluated here and are not used to explain these results. A comparison with a physics residual in the loss and a published conceptual baseline is left for future work.', 'The software modes labelled FFN+PINN and LSTM+PINN train with a physics residual in the loss and are the penalised networks of the main text; this section does not report them.')
leg.append(rc)
leg.append(L(254, 254))
leg.append(L(262, 432))
leg.append(L(434, 445).replace(r'\section{Limitations}', r'\subsection{Limitations of the residual-correction comparison}').replace(r'\label{sec:limitations}', r'\label{sec:limitations_legacy}'))
leg.append(L(446, 456).replace(r'\section{Conclusions}', r'\subsection{Summary of the residual-correction comparison}'))
leg.append(L(457, 460).replace(r'\section*{Implications for Practice}', r'\paragraph{Implications for practice (residual-correction comparison)}'))
legtxt = open('misspec_supp.tex').read() + '\n' + '\n'.join(leg)
tail = L(470, 479)
main = '\n'.join(out) + '\n' + tail
# main: import labels of the supplement
main = main.replace('\\begin{document}', '\\usepackage{xr-hyper}\n\\externaldocument[S-]{supplement}\n\\begin{document}', 1)
legacy_labels = set(re.findall(r'\\label\{([^}]+)\}', legtxt))
def fix_refs(m):
    cmd, lab = m.group(1), m.group(2)
    return '\\' + cmd + '{S-' + lab + '}' if lab in legacy_labels else m.group(0)
main = re.sub(r'\\(ref|eqref)\{([^}]+)\}', fix_refs, main)
main = main.replace('Section~\\ref{S-sec:legacy}', 'Supplementary Section~\\ref{S-sec:legacy}')
_old1 = 'Source observations and forcings are distributed by USGS NWIS/NLDI, NOAA MRMS through the Iowa Environmental Mesonet archive, NASA POWER, and the NOAA AORC version~1.1 public archive; CAMELSH supplies the donor-basin data cited in the Methods. The study-site map uses USGS 3DEP elevation, NHDPlus HR streams and the Chesapeake Bay land use/land cover database.'
assert main.count(_old1) == 1
main = main.replace(_old1, 'Streamflow is distributed by USGS NWIS, basin outlines by the USGS NLDI, and gridded rainfall by the NOAA AORC version~1.1 public archive; the data used in this study are described in the data section. The map of the four catchments uses the project basin outlines and a public US state boundary file.')
open('paper.tex', 'w', encoding='utf8').write(main)
pre = L(1, 47).replace('\\begin{document}', '\\usepackage{placeins}\n\\usepackage{xr-hyper}\n\\externaldocument{paper}\n\\renewcommand{\\thesection}{S\\arabic{section}}\n\\renewcommand{\\thetable}{S\\arabic{table}}\n\\renewcommand{\\thefigure}{S\\arabic{figure}}\n\\begin{document}')
legtxt = legtxt.replace('\\appendix\n', '')
pre = pre.replace('\\begin{document}', '\\usepackage{longtable}\n\\begin{document}', 1)
sup = pre + '\n\\begin{center}{\\large\\bfseries Supplementary material: misspecification study, follow-up analyses and the earlier residual-correction comparison}\\end{center}\n' + legtxt + '\n\\bibliography{ascexmpl-new.bib}\n\\end{document}\n'
sup = sup.replace('disclosed in the study record', 'disclosed in the supplement')
open('supplement.tex', 'w', encoding='utf8').write(sup)
print('written')
