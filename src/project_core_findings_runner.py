"""
Put this file in `missing_data_pub/src/`.

Usage
-----
Baseline core findings:
    cd src && python project_core_findings_runner.py --baseline

Augmentation evaluation (after running run_data_imputations_freqsplit.py):
    cd src && python project_core_findings_runner.py --augmentation

Both:
    cd src && python project_core_findings_runner.py --baseline --augmentation

This script is intentionally focused on the *locked core findings package*:
- Table 3
- Table 4
- Table 5
- Figure 11
- Figure 14

It uses the repo's own classes for the baseline outputs whenever possible.
For the augmentation, it creates project-specific outputs in `../images-pdfs/project_core/`.
"""

import matplotlib
matplotlib.use('Agg')

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import imputation_utils
from plots_and_tables import section_5 as s5
from plots_and_tables import section_6 as s6
from run_data_imputations_freqsplit import build_update_chars, char_groupings, char_map

PROJECT_DIR = Path("../images-pdfs/project_core")
PROJECT_DIR.mkdir(parents=True, exist_ok=True)


def load_main_data(npz_path="../data/raw_rank_trunk_chars.npz"):
    data = np.load(npz_path)
    return {
        "percentile_rank_chars": data["rank_chars"],
        "regular_chars": data["raw_chars"],
        "chars": data["chars"],
        "dates": data["dates"],
        "return_panel": data["returns"],
        "permnos": data["permnos"],
        "rts": data["rfs"],
        "monthly_updates": data["monthly_updates"],
    }


def save_tex(df: pd.DataFrame, name: str, sigfigs: int = 3, index: bool = True):
    tex = df.to_latex(index=index, float_format=f"%.{sigfigs}f")
    path = PROJECT_DIR / f"{name}.tex"
    path.write_text(tex)
    print(f"wrote {path}")


def combine_methods(group, tag):
    data = None
    for fname in group:
        arr = imputation_utils.load_imputation(fname + tag)
        if data is None:
            data = arr
        else:
            mask = np.isnan(data)
            data[mask] = arr[mask]
    return data


def get_eval_chars(tag, percentile_rank_chars, chars, monthly_updates):
    update_chars = build_update_chars(percentile_rank_chars, chars, monthly_updates)
    eval_maps = {
        '_out_of_sample_MAR': "MAR_eval_data",
        '_out_of_sample_logit': "logit_eval_data",
        '_out_of_sample_block': 'prob_block_eval_data',
    }
    fit_maps = {
        '_out_of_sample_MAR': "MAR_fit_data",
        '_out_of_sample_logit': "logit_fit_data",
        '_out_of_sample_block': 'prob_block_fit_data',
    }
    if tag == '_in_sample':
        eval_chars = np.copy(update_chars)
        lt_10_mask = np.sum(~np.isnan(percentile_rank_chars), axis=2) < 1
    else:
        eval_chars = imputation_utils.load_imputation(eval_maps[tag])
        lt_10_mask = np.sum(~np.isnan(imputation_utils.load_imputation(fit_maps[tag])), axis=2) < 1
    eval_chars[lt_10_mask, :] = np.nan
    return eval_chars


def run_baseline_core_outputs(data):
    print("Running locked baseline core findings package...")
    percentile_rank_chars = data["percentile_rank_chars"]
    regular_chars = data["regular_chars"]
    chars = data["chars"]
    dates = data["dates"]
    return_panel = data["return_panel"]
    permnos = data["permnos"]
    rts = data["rts"]
    monthly_updates = data["monthly_updates"]

    # Table 3 (both panels)
    obj = s5.AggregateImputationErrorsFullDataset()
    obj.setup(percentile_rank_chars=percentile_rank_chars, chars=chars, monthly_updates=monthly_updates)
    obj.run(loud=False)

    obj = s5.AggregateImputationR2FullDataset()
    obj.setup(percentile_rank_chars=percentile_rank_chars, chars=chars, monthly_updates=monthly_updates)
    obj.run(loud=False)

    # Table 4
    obj = s5.ImputationErrorsByCharQuintileFullDS()
    obj.setup(percentile_rank_chars=percentile_rank_chars, chars=chars, monthly_updates=monthly_updates)
    obj.run(loud=False)

    # Table 5: start / middle / end
    for cls in [s5.ImputationErrorsByMissingTypeStart, s5.ImputationErrorsByMissingTypeMiddle, s5.ImputationErrorsByMissingTypeEnd]:
        obj = cls()
        obj.setup(percentile_rank_chars=percentile_rank_chars, chars=chars, monthly_updates=monthly_updates)
        obj.run(loud=False)

    # Figure 11 (setup saves figure files)
    obj = s5.ImputationErrorPlots()
    obj.setup(percentile_rank_chars=percentile_rank_chars, chars=chars, monthly_updates=monthly_updates, dates=dates, plot_over_time=False, table_1=True)

    # Figure 14 (setup saves figure files)
    obj = s6.IPCASharpeDiff()
    obj.setup(
        percentile_rank_chars=percentile_rank_chars,
        chars=chars,
        return_panel=return_panel,
        char_groupings=char_groupings,
        regular_chars=regular_chars,
        dates=dates,
        permnos=permnos,
        rts=rts,
        char_map=char_map,
        monthly_updates=monthly_updates,
    )
    print("Baseline core findings package complete.")


FREQ_ROWS = [
    ("global baseline BF-XS, B-XS, XS", ['global_fwbw', 'global_bw', 'global_xs']),
    ("local baseline B-XS, XS", ['local_bw', 'local_xs']),
    ("global freq-split BF-XS, B-XS, XS", ['global_fwbw_freqsplit', 'global_bw_freqsplit', 'global_xs_freqsplit']),
    ("local freq-split B-XS, XS", ['local_bw_freqsplit', 'local_xs_freqsplit']),
]


def build_table3_freqsplit(percentile_rank_chars, chars, monthly_updates):
    tags = ['_in_sample', '_out_of_sample_MAR', '_out_of_sample_block', '_out_of_sample_logit']
    data_rows = []
    columns = []
    for row_name, group in FREQ_ROWS:
        row = []
        for tag in tags:
            eval_chars = get_eval_chars(tag, percentile_rank_chars, chars, monthly_updates)
            metrics = imputation_utils.get_imputation_metrics(
                combine_methods(group, tag),
                eval_char_data=eval_chars,
                monthly_update_mask=None,
                char_groupings=char_groupings,
                norm_func=None,
            )
            row.extend([np.sqrt(np.nanmean(x)) for x in metrics])
        data_rows.append(row)
    columns = sum([[x + tag for x in ['aggregate', 'quarterly', 'monthly']] for tag in tags], [])
    df = pd.DataFrame(data_rows, index=[x[0] for x in FREQ_ROWS], columns=columns)
    save_tex(df, 'project_table3_freqsplit', sigfigs=3)
    return df


def build_table4_freqsplit(percentile_rank_chars, chars, monthly_updates):
    tags = ['_in_sample', '_out_of_sample_MAR', '_out_of_sample_block', '_out_of_sample_logit']
    update_chars = build_update_chars(percentile_rank_chars, chars, monthly_updates)
    eval_maps = {
        '_out_of_sample_MAR': "MAR_eval_data",
        '_out_of_sample_block': "prob_block_eval_data",
        '_out_of_sample_logit': "logit_eval_data",
    }
    rows = []
    indexs = []
    columns = sum([[x + tag for x in ['all', 'quarterly', 'monthly']] for tag in tags], [])

    for dec in range(5):
        for row_name, group in FREQ_ROWS:
            row = []
            for tag in tags:
                if tag == '_in_sample':
                    eval_chars = np.copy(update_chars)
                else:
                    eval_chars = imputation_utils.load_imputation(eval_maps[tag])
                eval_chars = np.copy(eval_chars)
                filt = np.logical_and(eval_chars >= (-0.5 + dec * 0.2), eval_chars <= (-0.5 + (dec + 1) * 0.2))
                eval_chars[~filt] = np.nan
                metrics = imputation_utils.get_imputation_metrics(
                    combine_methods(group, tag),
                    eval_char_data=eval_chars,
                    monthly_update_mask=None,
                    char_groupings=char_groupings,
                    norm_func=None,
                )
                row.extend([np.sqrt(np.nanmean(x)) for x in metrics])
            rows.append(row)
            indexs.append((dec + 1, row_name))

    df = pd.DataFrame(rows, index=indexs, columns=columns)
    save_tex(df, 'project_table4_freqsplit', sigfigs=3)
    return df


def build_table5_freqsplit(percentile_rank_chars, chars, monthly_updates, flag_val, outname):
    tags = ['_in_sample', '_out_of_sample_MAR', '_out_of_sample_block', '_out_of_sample_logit']
    update_chars = build_update_chars(percentile_rank_chars, chars, monthly_updates)
    eval_maps = {
        '_out_of_sample_MAR': "MAR_eval_data",
        '_out_of_sample_block': "prob_block_eval_data",
        '_out_of_sample_logit': "logit_eval_data",
    }
    flag_maps = {
        '_out_of_sample_MAR': "MAR_flag_panel",
        '_out_of_sample_block': "prob_block_flag_panel",
        '_out_of_sample_logit': "logit_flag_panel",
    }
    fit_maps = {
        '_out_of_sample_MAR': "MAR_fit_data",
        '_out_of_sample_logit': "logit_fit_data",
        '_out_of_sample_block': 'prob_block_fit_data',
    }

    data_rows = []
    columns = sum([[x + tag for x in ['aggregate', 'quarterly', 'monthly']] for tag in tags], [])
    for row_name, group in FREQ_ROWS:
        row = []
        for tag in tags:
            if tag == '_in_sample':
                flags = imputation_utils.get_present_flags(percentile_rank_chars)
                eval_chars = np.copy(update_chars)
                lt_10_mask = np.sum(np.isnan(percentile_rank_chars), axis=2) > 35
            else:
                flags = imputation_utils.load_imputation(flag_maps[tag])
                eval_chars = imputation_utils.load_imputation(eval_maps[tag])
                lt_10_mask = np.sum(np.isnan(imputation_utils.load_imputation(fit_maps[tag])), axis=2) > 35
            eval_chars = np.copy(eval_chars)
            eval_chars[lt_10_mask] = np.nan
            eval_chars[flags != flag_val] = np.nan
            metrics = imputation_utils.get_imputation_metrics(
                combine_methods(group, tag),
                eval_char_data=eval_chars,
                monthly_update_mask=None,
                char_groupings=char_groupings,
                norm_func=None,
            )
            row.extend([np.sqrt(np.nanmean(x)) for x in metrics])
        data_rows.append(row)
    df = pd.DataFrame(data_rows, index=[x[0] for x in FREQ_ROWS], columns=columns)
    save_tex(df, outname, sigfigs=3)
    return df


def build_figure11_freqsplit(percentile_rank_chars, chars, monthly_updates, dates):
    """
    Project-version analogue of Figure 11, but restricted to the four most important rows.
    This is intentionally narrower than the paper figure so that it is easy to interpret.
    """
    date_vals = np.array(dates) // 10000 + ((np.array(dates) // 100) % 100) / 12
    update_chars = build_update_chars(percentile_rank_chars, chars, monthly_updates)
    mean_vols = np.nanmean(np.nanstd(update_chars, axis=0), axis=0)

    eval_maps = {
        '_out_of_sample_MAR': "MAR_eval_data",
        '_out_of_sample_logit': "logit_eval_data",
        '_out_of_sample_block': 'prob_block_eval_data',
    }
    tags = ['_in_sample', '_out_of_sample_MAR', '_out_of_sample_block', '_out_of_sample_logit']

    plot_rows = [
        ("global baseline", ['global_fwbw', 'global_bw', 'global_xs']),
        ("local baseline", ['local_bw', 'local_xs']),
        ("global freq-split", ['global_fwbw_freqsplit', 'global_bw_freqsplit', 'global_xs_freqsplit']),
        ("local freq-split", ['local_bw_freqsplit', 'local_xs_freqsplit']),
    ]

    for tag in tags:
        eval_chars = update_chars if tag == '_in_sample' else imputation_utils.load_imputation(eval_maps[tag])
        metrics = []
        labels = []
        for label, group in plot_rows:
            metric = imputation_utils.get_imputation_metrics(
                combine_methods(group, tag),
                eval_char_data=np.copy(eval_chars),
                monthly_update_mask=None,
                char_groupings=char_groupings,
                norm_func=None,
            )
            metrics.append(metric)
            labels.append(label)

        # save into the same style as Figure 11 but project-named
        imputation_utils.plot_metrics_by_mean_vol(
            mean_vols,
            metrics,
            labels,
            chars=chars,
            save_name=f'project_freqsplit_figure11{tag}',
        )


def build_imputed_panel(method_bw_name, method_xs_name, percentile_rank_chars):
    imputed_chars = imputation_utils.load_imputation(method_bw_name)
    imputed_chars = np.copy(imputed_chars)
    imputed_chars[~np.isnan(percentile_rank_chars)] = percentile_rank_chars[~np.isnan(percentile_rank_chars)]
    mask = np.isnan(imputed_chars)
    imputed_chars[mask] = imputation_utils.load_imputation(method_xs_name)[mask]
    return imputed_chars


def build_figure14_freqsplit(data):
    percentile_rank_chars = data["percentile_rank_chars"]
    regular_chars = data["regular_chars"]
    chars = data["chars"]
    dates = data["dates"]
    return_panel = data["return_panel"]
    permnos = data["permnos"]
    rts = data["rts"]
    monthly_updates = data["monthly_updates"]

    helper = s6.IPCASharpeDiff()
    num_elements = 7
    sharpes = []

    baseline_imputed = build_imputed_panel('local_bw_in_sample', 'local_xs_in_sample', percentile_rank_chars)
    freq_imputed = build_imputed_panel('local_bw_freqsplit_in_sample', 'local_xs_freqsplit_in_sample', percentile_rank_chars)

    for i in range(3, 3 + num_elements):
        fully_obs, baseline = helper.get_sharpes(
            percentile_rank_chars, baseline_imputed, chars, return_panel, char_groupings,
            regular_chars, dates, permnos, np.array(rts), char_map, monthly_updates, nfactor=i
        )
        _, freq = helper.get_sharpes(
            percentile_rank_chars, freq_imputed, chars, return_panel, char_groupings,
            regular_chars, dates, permnos, np.array(rts), char_map, monthly_updates, nfactor=i
        )
        sharpes.append((fully_obs, baseline, freq))

    x_locs = [i * 4 + j for i in range(num_elements) for j in range(3)]
    is_heights = sum([[sharpes[i][0][0], sharpes[i][1][0], sharpes[i][2][0]] for i in range(num_elements)], [])
    oos_heights = sum([[sharpes[i][0][1], sharpes[i][1][1], sharpes[i][2][1]] for i in range(num_elements)], [])
    colors = sum([['orange', 'blue', 'green'] for _ in range(num_elements)], [])

    import matplotlib.patches as mpatches
    orange_patch = mpatches.Patch(color='orange', label='Fully Observed')
    blue_patch = mpatches.Patch(color='blue', label='Baseline Imputed')
    green_patch = mpatches.Patch(color='green', label='Freq-Split Imputed')

    plt.figure(figsize=(11, 9))
    plt.legend(handles=[orange_patch, blue_patch, green_patch], fontsize=18)
    plt.bar(x_locs, is_heights, color=colors)
    plt.xticks([i * 4 + 1 for i in range(num_elements)], labels=[f"K={i+3}" for i in range(num_elements)])
    plt.minorticks_off()
    plt.gca().tick_params(axis='both', which='major', labelsize=16)
    plt.ylabel("Sharpe ratio")
    plt.title("Project Figure 14 analogue: in-sample IPCA Sharpe ratios")
    plt.savefig(PROJECT_DIR / 'project_figure14_freqsplit_in_sample.pdf', bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(11, 9))
    plt.legend(handles=[orange_patch, blue_patch, green_patch], fontsize=18)
    plt.bar(x_locs, oos_heights, color=colors)
    plt.xticks([i * 4 + 1 for i in range(num_elements)], labels=[f"K={i+3}" for i in range(num_elements)])
    plt.minorticks_off()
    plt.gca().tick_params(axis='both', which='major', labelsize=16)
    plt.ylabel("Sharpe ratio")
    plt.title("Project Figure 14 analogue: out-of-sample IPCA Sharpe ratios")
    plt.savefig(PROJECT_DIR / 'project_figure14_freqsplit_out_of_sample.pdf', bbox_inches='tight')
    plt.close()


def run_augmentation_outputs(data):
    print("Running augmentation evaluation package...")
    percentile_rank_chars = data["percentile_rank_chars"]
    chars = data["chars"]
    dates = data["dates"]
    monthly_updates = data["monthly_updates"]

    build_table3_freqsplit(percentile_rank_chars, chars, monthly_updates)
    build_table4_freqsplit(percentile_rank_chars, chars, monthly_updates)
    build_table5_freqsplit(percentile_rank_chars, chars, monthly_updates, flag_val=-1, outname='project_table5_start_freqsplit')
    build_table5_freqsplit(percentile_rank_chars, chars, monthly_updates, flag_val=-2, outname='project_table5_middle_freqsplit')
    build_table5_freqsplit(percentile_rank_chars, chars, monthly_updates, flag_val=-3, outname='project_table5_end_freqsplit')
    build_figure11_freqsplit(percentile_rank_chars, chars, monthly_updates, dates)
    build_figure14_freqsplit(data)
    print("Augmentation evaluation package complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--augmentation', action='store_true')
    args = parser.parse_args()

    if not args.baseline and not args.augmentation:
        args.baseline = True
        args.augmentation = True

    data = load_main_data()

    if args.baseline:
        run_baseline_core_outputs(data)
    if args.augmentation:
        run_augmentation_outputs(data)


if __name__ == '__main__':
    main()
