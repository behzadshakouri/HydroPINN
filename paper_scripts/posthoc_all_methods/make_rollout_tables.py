"""Generates rollout_panelB.tex (rows of main Table 4 panel B) and rollout_supp.tex (supplement section) from analysis_20261224_misspec/rollout_analysis_report.json. No fitting."""
import json
d = json.load(open('/home/arash/Dropbox/HydroPINN paper/analysis_20261224_misspec/rollout_analysis_report.json')); m = d['metrics']; c = d['contrasts']
ST = ['sligo', 'lr', 'ny', 'nc']; SN = {'sligo': 'Sligo Creek', 'lr': 'Little River', 'ny': 'Neversink', 'nc': 'Reddies River'}
CFG = [('FFN', 'FFN-log1p', 'FFN'), ('LSTM', 'LSTM-log1p', 'LSTM'), ('FFN-PINN', 'FFN-PINN-log1p (weight 10)', 'FFN-PINN (weight 10)'), ('LSTM-PINN', 'LSTM-PINN-log1p (weight 1)', 'LSTM-PINN (weight 1)'), ('PINN-100', 'PINN-log1p, weight 100', 'PINN, weight 100'), ('PINN-1000', 'PINN-log1p, weight 1000', 'PINN, weight 1000')]
def sg(x, p=1): return ('$+$' if x >= 0 else '$-$') + f'{abs(x):.{p}f}'
def nm2(x): return f'{x:.2f}' if x >= 0 else f'$-${abs(x):.2f}'
def nm(x): return f'{x:.3f}' if x >= 0 else f'$-${abs(x):.3f}'
rows = []
for k, lab, _ in CFG:
    rows.append(lab + ' & ' + ' & '.join(f"{nm(m[f'{s}|{k}']['revised']['nse'])} & {sg(m[f'{s}|{k}']['revised']['pbias'])}" for s in ST) + r' \\')
open('rollout_panelB.tex', 'w').write('\n'.join(rows) + '\n')
# supplement
T = []
T.append(r'''\FloatBarrier
\subsection{All methods and catchments with logarithmic rainfall inputs (post hoc)}
\label{sec:supp_rollout}
After the Neversink FFN feature test (Section~\ref{sec:supp_neversink_features}), every neural method of Table~\ref{tab:five} was refitted at all four catchments with logarithmically transformed rainfall inputs, at the calibrated evapotranspiration (no misspecification), with the original folds (Sligo Creek 2015--2018; the others 2016--2018) and seeds 42--46. The FFN replaces the four squared short-memory rainfall filters by $\log(1+x)$ of the filter in mm/day (the recipe of the Neversink test); the LSTM replaces the standardised rainfall channel of its 90-day input by the standardised $\log(1+\text{rain})$, with mean and standard deviation from the fit window, and keeps its two seasonal channels. Architectures, optimiser, epochs, last-checkpoint rule, penalty weights (FFN-PINN 10, LSTM-PINN 1, PINN 100 and 1000) and standardisation of the discharge target are unchanged. Physical rainfall in the water-balance penalty, the process-model parameters and the process model itself are unchanged and were not refitted; the process-model rows of Table~\ref{tab:five} therefore apply to both recipes. The recipe was fixed before any of these fits and was applied identically to every plain and penalised pair; no catchment-specific choice was made after results. The LSTM change is new and had not been tested before this run.

The run comprised 375 new fits; the 15 Neversink plain FFN fits of Section~\ref{sec:supp_neversink_features} were reused unchanged (390 cells, 65 fold--seed cells per configuration), and none failed. Each fit saved its weights, fitted scalers and configuration, and every scored and fit-window prediction was reproduced exactly from the saved files in a fresh process that read only rainfall and dates. An independent read-only check of all 390 cells found identical support and observations to the original fits, fit windows ending before the scored year, and finite network outputs before clipping. Nine further training runs on the same development data (all years up to 2018) were made only to confirm that the modified code reproduces archived original fits and the Neversink fits bit for bit; none is a result. All of these data had been examined in the original study and the Neversink test, so these results are development-data comparisons, not confirmation.''')
T.append(r'''
\begin{table}[ht]
\centering
\caption{Revised (log rainfall input) against original recipe, calibrated evapotranspiration, five-seed ensembles pooled over folds. NSE, PBIAS (\%; positive is overprediction), logarithmic NSE (offset 0.01~mm/h), mean absolute error (MAE, mm/day), bias of the highest 5\,\% of observed days (\%), fraction of days with simulated flow below 0.01~mm/day, range of single-seed pooled NSE, and the fit-window NSE minus the scored NSE (gap). The original NSE and PBIAS are those of Table~\ref{tab:five}A.}
\label{tab:supp_rollout}
\scriptsize
\renewcommand{\arraystretch}{1.05}
\begin{tabular}{@{}ll rr rr r r r r r r r@{}}
\toprule
 & Method & NSE & Orig. & PBIAS & Orig. & log-NSE & MAE & High-flow & Near-0 & Seed range & Gap \\
\midrule''')
for s in ST:
    T.append(r'\multicolumn{12}{@{}l}{\emph{' + SN[s] + r'}}\\')
    for k, lab, ol in CFG:
        r, o = m[f'{s}|{k}']['revised'], m[f'{s}|{k}']['original']
        T.append(f" & {lab.replace('-log1p','').replace(', weight',' ').replace(' (weight','(w').replace(')','') if False else k.replace('PINN-','PINN ')} & {nm(r['nse'])} & {nm(o['nse'])} & {sg(r['pbias'])} & {sg(o['pbias'])} & {nm2(r['lognse'])} & {r['mae_mm_day']:.2f} & {sg(r['high_flow_bias_pct'],0)} & {r['near_zero_fraction']:.3f} & {r['seed_nse_min']:.2f} to {r['seed_nse_max']:.2f} & {(r['train_minus_eval'] if abs(r['train_minus_eval'])>=0.005 else 0.0):.2f} \\\\")
T.append(r'''\bottomrule
\end{tabular}
\end{table}''')
T.append(r'''
Across the 24 catchment--method cells, the revised input changed NSE as follows. For the plain FFN it rose at Sligo Creek (0.532 to 0.617) and Neversink (0.029 to 0.302) and fell slightly at Little River (0.772 to 0.745) and Reddies River (0.554 to 0.547). For the FFN-PINN it changed by 0.042 or less (Neversink $+0.042$, Reddies River $+0.030$, Little River $-0.003$, Sligo Creek $+0.001$), and for the physics-dominated networks by at most 0.083 (Reddies River, weight 1000: 0.116 to 0.033). The LSTM, plain and penalised, scored lower under the revised input at all four catchments: plain LSTM 0.802, 0.784, 0.447 and 0.582 against 0.811, 0.862, 0.535 and 0.633 (Sligo Creek, Little River, Neversink, Reddies River); LSTM-PINN 0.785, 0.844, 0.599 and 0.498 against 0.827, 0.871, 0.651 and 0.694. The logarithmic rainfall channel therefore did not improve the LSTM at any catchment, and the original LSTM rows remain the reference of the main text. The largest fall was the LSTM-PINN at Reddies River ($-0.196$; 2016 fold $-0.07$ against $0.46$). The fit-window gap remained large for the plain FFN and LSTM (0.08 to 0.61) and near zero (0.00 to 0.08) for the FFN-PINN and LSTM-PINN, the same pattern as before. At Neversink on 24 and 25 July 2018 the revised FFN simulated 34.2 and 35.4~mm/day (original 53.4 and 56.7) against 18.1 and 15.8~mm/day observed, and the revised LSTM 5.9 and 7.5~mm/day.''')
T.append(r'''
\begin{table}[ht]
\centering
\caption{Penalty minus plain-network NSE difference under the original and the revised input recipe (five-seed ensembles; interval from the same two-level bootstrap over seeds and month blocks, 10\,000 replicates, as in the main study; no multiplicity correction; all entries descriptive and post hoc). The FFN rows are descriptive because the plain FFN is unstable across seeds.}
\label{tab:supp_rollout_contrast}
\small
\begin{tabular}{@{}ll rr rr@{}}
\toprule
 & & \multicolumn{2}{c}{Original} & \multicolumn{2}{c}{Revised}\\
Catchment & Contrast & $\Delta$NSE & 95\,\% interval & $\Delta$NSE & 95\,\% interval\\
\midrule''')
for s in ST:
    for nmc in ('LSTM-PINN minus LSTM', 'FFN-PINN minus FFN'):
        o, r = c[f'{s}|{nmc}|orig'], c[f'{s}|{nmc}|rev']
        T.append(f"{SN[s]} & {nmc} & {sg(o['dNSE'],3)} & ({sg(o['ci'][0],3)}, {sg(o['ci'][1],3)}) & {sg(r['dNSE'],3)} & ({sg(r['ci'][0],3)}, {sg(r['ci'][1],3)}) \\\\")
T.append(r'''\bottomrule
\end{tabular}
\end{table}

The original LSTM-PINN minus LSTM differences were small and positive at all four catchments, with intervals that excluded zero at Neversink only. With the revised input the sign changed at Sligo Creek ($-0.017$) and Reddies River ($-0.084$), and the difference grew at Little River ($+0.059$, interval excluding zero) and Neversink ($+0.152$). The penalty-minus-control difference in NSE at the calibrated evapotranspiration thus depends on the input recipe, in size and, at two catchments, in sign; the main-text contrasts and all misspecification tests use the original recipe, which was fixed before the study, and were not rerun with the revised input. The dose-response, placebo, rain-error and 30-basin experiments are likewise original-recipe results and are not relabelled.''')
open('rollout_supp.tex', 'w').write('\n'.join(T) + '\n'); print('written')
