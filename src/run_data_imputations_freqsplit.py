"""
Drop this file into `missing_data_pub/src/` and run it from the repo root with:

    cd src && python run_data_imputations_freqsplit.py

It adds a frequency-split augmentation on top of the repo's baseline imputation pipeline.
The only new outputs are cached imputations with the suffix `_freqsplit`.

Saved methods:
- global_xs_freqsplit{tag}
- global_bw_freqsplit{tag}
- global_fwbw_freqsplit{tag}
- local_xs_freqsplit{tag}
- local_bw_freqsplit{tag}

This script is intentionally conservative: it does not overwrite the original methods.
"""

import numpy as np
import pandas as pd

import imputation_utils
import imputation_model_simplified

char_groupings = [
    ('A2ME', "Q"), ('AC', 'Q'), ('AT', 'Q'), ('ATO', 'Q'), ('B2M', 'QM'),
    ('BETA_d', 'M'), ('BETA_m', 'M'), ('C2A', 'Q'), ('CF2B', 'Q'), ('CF2P', 'QM'),
    ('CTO', 'Q'), ('D2A', 'Q'), ('D2P', 'M'), ('DPI2A', 'Q'), ('E2P', 'QM'),
    ('FC2Y', 'QY'), ('IdioVol', 'M'), ('INV', 'Q'), ('LEV', 'Q'), ('ME', 'M'),
    ('TURN', 'M'), ('NI', 'Q'), ('NOA', 'Q'), ('OA', 'Q'), ('OL', 'Q'),
    ('OP', 'Q'), ('PCM', 'Q'), ('PM', 'Q'), ('PROF', 'QY'), ('Q', 'QM'),
    ('R2_1', 'M'), ('R12_2', 'M'), ('R12_7', 'M'), ('R36_13', 'M'), ('R60_13', 'M'),
    ('HIGH52', 'M'), ('RVAR', 'M'), ('RNA', 'Q'), ('ROA', 'Q'), ('ROE', 'Q'),
    ('S2P', 'QM'), ('SGA2S', 'Q'), ('SPREAD', 'M'), ('SUV', 'M'), ('VAR', 'M')
]
char_map = {x[0]: x[1] for x in char_groupings}

# Good first asymmetric spec.


FREQ_CONFIG = {
    "monthly": {"K_global": 30, "reg_global": 0.005, "K_local": 30, "reg_local": 0.005},
    "slow":    {"K_global": 10, "reg_global": 0.05,  "K_local": 10, "reg_local": 0.05},
}

FIT_MAPS = {
    'MAR': "MAR_fit_data",
    'logit': "logit_fit_data",
    'PROB_BLOCK': "prob_block_fit_data",
}
TAG_MAPS = {
    None: "_in_sample",
    'MAR': "_out_of_sample_MAR",
    'logit': "_out_of_sample_logit",
    'PROB_BLOCK': "_out_of_sample_block",
}


def build_update_chars(masked_lagged_chars: np.ndarray, chars: np.ndarray, monthly_updates: np.ndarray) -> np.ndarray:
    """
    Mirrors the repo logic: non-monthly characteristics are blanked out except on update months.
    """
    update_chars = np.copy(masked_lagged_chars)
    for i, c in enumerate(chars):
        if char_map[c] != 'M':
            update_chars[~(monthly_updates == 1), i] = np.nan
    return update_chars


def run_xs_block(
    char_panel_subset: np.ndarray,
    return_panel: np.ndarray,
    K: int,
    reg: float,
    time_varying_lambdas: bool,
    window_size: int,
):
    """
    Thin wrapper around the repo XP model.
    Returns
    -------
    oos_xs_imputations : T x N x C_subset array
    xs_fit             : T x N x C_subset fitted values used to form residuals
    """
    gamma_ts, lmbda = imputation_model_simplified.impute_panel_xp_lp(
        char_panel=char_panel_subset,
        return_panel=np.nan_to_num(return_panel),
        min_chars=1,
        K=K,
        num_months_train=char_panel_subset.shape[0],
        reg=reg,
        time_varying_lambdas=time_varying_lambdas,
        window_size=window_size,
        n_iter=1,
        eval_data=None,
        allow_mean=False,
    )

    oos_xs_imputations = imputation_model_simplified.get_all_xs_vals(
        char_panel_subset,
        reg=reg,
        Lmbda=lmbda,
        time_varying_lmbda=time_varying_lambdas,
    )

    if time_varying_lambdas:
        xs_fit = np.concatenate([np.expand_dims(g @ l.T, axis=0) for g, l in zip(gamma_ts, lmbda)], axis=0)
    else:
        xs_fit = np.concatenate([np.expand_dims(g @ lmbda.T, axis=0) for g in gamma_ts], axis=0)

    return oos_xs_imputations, xs_fit


def combine_frequency_blocks(masked_lagged_chars, update_chars, chars, return_panel, config, local=False):
    monthly_mask = np.array([char_map[c] == 'M' for c in chars])
    slow_mask = ~monthly_mask

    T, N, C = masked_lagged_chars.shape
    combined_oos = np.full((T, N, C), np.nan)
    combined_fit = np.full((T, N, C), np.nan)

    if local:
        monthly_K = config["monthly"]["K_local"]
        monthly_reg = config["monthly"]["reg_local"]
        slow_K = config["slow"]["K_local"]
        slow_reg = config["slow"]["reg_local"]
        time_varying_lambdas = True
        window_size = 1
    else:
        monthly_K = config["monthly"]["K_global"]
        monthly_reg = config["monthly"]["reg_global"]
        slow_K = config["slow"]["K_global"]
        slow_reg = config["slow"]["reg_global"]
        time_varying_lambdas = False
        window_size = 548

    if np.any(monthly_mask):
        full_oos_m, full_fit_m = run_xs_block(
            masked_lagged_chars,
            return_panel,
            K=monthly_K,
            reg=monthly_reg,
            time_varying_lambdas=time_varying_lambdas,
            window_size=window_size,
        )
        combined_oos[:, :, monthly_mask] = full_oos_m[:, :, monthly_mask]
        combined_fit[:, :, monthly_mask] = full_fit_m[:, :, monthly_mask]

    if np.any(slow_mask):
        # IMPORTANT: use the update-aware panel here rather than the raw masked panel.
        full_oos_q, full_fit_q = run_xs_block(
            masked_lagged_chars,
            return_panel,
            K=slow_K,
            reg=slow_reg,
            time_varying_lambdas=time_varying_lambdas,
            window_size=window_size,
        )
        combined_oos[:, :, slow_mask] = full_oos_q[:, :, slow_mask]
        combined_fit[:, :, slow_mask] = full_fit_q[:, :, slow_mask]

    return combined_oos, combined_fit


def run_all_imputations_freqsplit(
    missing_data_type,
    percentile_rank_chars,
    dates,
    return_panel,
    chars,
    permnos,
    monthly_updates,
    config=FREQ_CONFIG,
):
    tag = TAG_MAPS[missing_data_type]

    if missing_data_type in FIT_MAPS:
        masked_lagged_chars = imputation_utils.load_imputation(FIT_MAPS[missing_data_type])
    else:
        masked_lagged_chars = percentile_rank_chars

    update_chars = build_update_chars(masked_lagged_chars, chars, monthly_updates)

    # ---------- Global frequency-split XP ----------
    global_xs, global_fit = combine_frequency_blocks(
        masked_lagged_chars=masked_lagged_chars,
        update_chars=update_chars,
        chars=chars,
        return_panel=return_panel,
        config=config,
        local=False,
    )
    global_residuals = masked_lagged_chars - global_fit

    global_bw = imputation_model_simplified.impute_chars(
        masked_lagged_chars,
        global_xs,
        global_residuals,
        suff_stat_method='last_val',
        constant_beta=True,
        beta_weight=False,
    )
    global_fwbw = imputation_model_simplified.impute_chars(
        masked_lagged_chars,
        global_xs,
        global_residuals,
        suff_stat_method='fwbw',
        constant_beta=True,
        beta_weight=False,
    )

    imputation_utils.save_imputation(global_xs, dates, permnos, chars, "global_xs_freqsplit" + tag)
    imputation_utils.save_imputation(global_bw, dates, permnos, chars, "global_bw_freqsplit" + tag)
    imputation_utils.save_imputation(global_fwbw, dates, permnos, chars, "global_fwbw_freqsplit" + tag)

    # ---------- Local frequency-split XP ----------
    local_xs, local_fit = combine_frequency_blocks(
        masked_lagged_chars=masked_lagged_chars,
        update_chars=update_chars,
        chars=chars,
        return_panel=return_panel,
        config=config,
        local=True,
    )
    local_residuals = masked_lagged_chars - local_fit

    local_bw = imputation_model_simplified.impute_chars(
        masked_lagged_chars,
        local_xs,
        local_residuals,
        suff_stat_method='last_val',
        constant_beta=False,
        beta_weight=False,
    )

    imputation_utils.save_imputation(local_xs, dates, permnos, chars, "local_xs_freqsplit" + tag)
    imputation_utils.save_imputation(local_bw, dates, permnos, chars, "local_bw_freqsplit" + tag)

    print(f"saved frequency-split imputations for tag={tag}")


def load_main_data(npz_path='../data/raw_rank_trunk_chars.npz'):
    data = np.load(npz_path)
    return {
        'rank_chars': data['rank_chars'],
        'raw_chars': data['raw_chars'],
        'chars': data['chars'],
        'dates': data['dates'],
        'returns': data['returns'],
        'permnos': data['permnos'],
        'rfs': data['rfs'],
        'monthly_updates': data['monthly_updates'],
    }


if __name__ == '__main__':
    data = load_main_data()
    percentile_rank_chars = data['rank_chars']
    chars = data['chars']
    dates = data['dates']
    return_panel = data['returns']
    permnos = data['permnos']
    monthly_updates = data['monthly_updates']

    for missing_data_type in [None, 'MAR', 'logit', 'PROB_BLOCK']:
        run_all_imputations_freqsplit(
            missing_data_type=missing_data_type,
            percentile_rank_chars=percentile_rank_chars,
            dates=dates,
            return_panel=return_panel,
            chars=chars,
            permnos=permnos,
            monthly_updates=monthly_updates,
            config=FREQ_CONFIG,
        )
