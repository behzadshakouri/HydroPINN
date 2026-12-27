"""Generate a post hoc supplementary note from the completed independent review."""
import argparse,json
from pathlib import Path

def main(root,output):
    root=Path(root);d=json.loads((root/'independent_review.json').read_text());old=d['original'];new=d['candidate'];cfg=json.loads((root/'ny_ffn_log1p_2018_42/bundle/config.json').read_text());pseed=[s['nse'] for s in d['seed_candidate']];oseed=[s['nse'] for s in d['seed_original']]
    gate='All four prospective development gates passed.' if all(d['gates'].values()) else 'The candidate did not pass all four prospective development gates and was not advanced.'
    rows=[]
    for y,f in d['folds'].items():
        a,b=f['original'],f['candidate'];rows.append(f"{y} & {a['n']} & {a['nse']:.3f} & {b['nse']:.3f} & ${a['pbias']:+.1f}$ & ${b['pbias']:+.1f}$ \\\\")
    rows.append(f"Pooled & {old['n']} & {old['nse']:.3f} & {new['nse']:.3f} & ${old['pbias']:+.1f}$ & ${new['pbias']:+.1f}$ \\\\")
    text=r'''\FloatBarrier
\subsection{Neversink FFN feature-response test (post hoc)}
\label{sec:supp_neversink_features}
The original squared-feature FFN's pooled NSE of 0.029 is not a transcription error. Its 2018 fold contributed 68.4\,\% of pooled squared error; 24--25 July 2018 contributed 26.5\,\% of that pooled error. The original ensemble simulated 53.39 and 56.74~mm/day, respectively, against observed 18.14 and 15.82~mm/day. On those days the short-memory rain filters and their squares exceeded their fit-window ranges; the largest standardised feature was 14.3 and 19.6 training standard deviations. Daily rain and discharge maxima in 2018 were nevertheless below the respective training maxima. In 2016--2017 most error occurred within the marginal training-feature ranges, so extrapolation does not explain the whole failure. Winter accounted for 66.5\,\% and 44.7\,\% of annual squared error in those years; this does not establish a snow or timing mechanism.

After these errors were examined, one alternative feature recipe was declared before new fitting: replace the four squared short-memory rain filters by $\log(1+x/(1\,\mathrm{mm/day}))$, retaining the nine unsquared filters, seasonal terms, 15-input architecture and all other training settings. This revised recipe is named FFN-log1p and is included explicitly in main Table~\ref{tab:five}B. It is a feature-response intervention without a physics penalty; FFN-original remains the control for all primary matched comparisons in panel A. Exactly 15 new fits were run: three original folds (2016--2018), five seeds (42--46), 600 fixed epochs, width32, Adam at $2\times10^{-3}$ with weight decay $10^{-4}$, batch128, and the last checkpoint. The original fifteen controls were reused without fitting. Scalers use only valid fit-window observations after the 128-day spin-up. No post-2018 input, new acquisition, calibration, width/epoch sweep, retry or output rescaling was used.

The prospective development gates were a pooled NSE gain of at least 0.10, absolute pooled PBIAS at most 10\,\%, no fold NSE loss greater than 0.02, and at least a 25\,\% reduction of squared error on the two diagnosed July days. @@GATE@@ The paired fold scores and the five-seed mean are in Table~\ref{tab:supp_neversink_features}. Single-seed pooled NSE ranges are @@OLDSEED@@ (original) and @@NEWSEED@@ (candidate); they are descriptive, not confidence intervals. The two diagnosed days' squared error changed by @@JULY@@\,\% relative to the original recipe.

\begin{table}[ht]
\centering
\caption{Neversink feature-response test, reused development. Metrics are computed from the five-seed mean prediction on identical scored days, then pooled without averaging fold NSE. PBIAS is positive for overprediction. Original controls remain the ones used in the primary study.}
\label{tab:supp_neversink_features}
\small
\begin{tabular}{@{}lrrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{NSE} & \multicolumn{2}{c}{PBIAS (\%)}\\
Fold & Days & Original & Log1p & Original & Log1p\\
\midrule
@@ROWS@@
\bottomrule
\end{tabular}
\end{table}

The new runs save weights, fitted feature/target scalers, input identities and exact configurations, and every scored prediction and saved TRAIN prediction agrees exactly after target-free reload in a fresh process. A fabricated two-epoch fixture passed 25 checks, including actual parameter change, scalar filter agreement, legacy-network initialisation/gradient agreement, nonfinite rejection, corruption rejection and future-rain causality. Per-fit claims and completion receipts, source/input hashes and bounded resource usage are retained. The new environment uses PyTorch @@TORCH@@ and NumPy @@NUMPY@@; historical control runtime versions were not recorded, so this is not a perfectly runtime-controlled feature ablation. The original networks cannot be reloaded and their final TRAIN NSE cannot be inferred exactly from logged minibatch loss. This post hoc comparison reuses examined development years, folds share training history, and no independent confirmation or statistical significance is claimed. It neither alters the original evapotranspiration dose-response results nor establishes a universal physics advantage.

\begin{figure}[ht]
\centering
\includegraphics[width=\linewidth]{figs/fig_neversink_features.pdf}
\caption{Post hoc Neversink feature-response test. (a) Five-seed ensemble NSE by fold; (b) pooled single-seed NSE (symbols) and ensemble NSE (open diamonds); (c) the previously diagnosed July 2018 wet spell. The alternative changes only four engineered rain-feature transforms; the displayed original controls and primary paper outcomes are retained. These panels are descriptive reused-development diagnostics, not independent confirmation.}
\label{fig:supp_neversink_features}
\end{figure}
\FloatBarrier
'''
    text=text.replace('@@GATE@@',gate).replace('@@OLDSEED@@',f"{min(oseed):.3f} to {max(oseed):.3f}").replace('@@NEWSEED@@',f"{min(pseed):.3f} to {max(pseed):.3f}").replace('@@JULY@@',f"{100*(d['diagnosed_days_sse_ratio']-1):+.1f}").replace('@@ROWS@@','\n'.join(rows)).replace('@@TORCH@@',str(cfg['torch_version'])).replace('@@NUMPY@@',str(cfg['numpy_version']))
    extra=json.loads((root/'extra_review.json').read_text())
    train=extra['candidate_exact_saved_train_metrics']
    paragraph=(f"The new candidate's exact final-checkpoint TRAIN ensemble NSE was {train['2016']['ensemble_train']['nse']:.3f}, {train['2017']['ensemble_train']['nse']:.3f} and {train['2018']['ensemble_train']['nse']:.3f} in the three folds, against scored-fold NSE {d['folds']['2016']['candidate']['nse']:.3f}, {d['folds']['2017']['candidate']['nse']:.3f} and {d['folds']['2018']['candidate']['nse']:.3f}. The remaining generalisation gap is therefore large; improved pooled NSE is not evidence of an adequate model. ")
    text=text.replace('The new runs save weights,',paragraph+'The new runs save weights,')
    Path(output).write_text(text)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args();main(a.root,a.output)
