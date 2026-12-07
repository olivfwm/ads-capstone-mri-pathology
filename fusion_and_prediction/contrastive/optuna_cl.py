"""Optuna hyperparameter search for contrastive MRI-pathology alignment (plan C targets, v2 folds).

Objective (maximized) uses INNER-VALIDATION patients only - test patients never influence the search:
    per fold: (chance rank - inner-val mean rank at the early-stopping epoch); averaged over folds, weighted by n_val.
    Units: rank positions better than chance (0 = chance).
Held-out test retrieval is recorded per trial as a user attribute for the final report, but never read by the search.

Control: run the same study with --shuffle-pairs (each patient gets another patient's pathology target). A real
signal should give a clearly better best-trial than the shuffled study; otherwise the "best" setting is search luck.

Parallel workers: several processes (e.g. a Slurm job array) share one study through a journal file on scratch.
    python optuna_cl.py --study C_optuna_real    --n-trials 15
    python optuna_cl.py --study C_optuna_shuffle --n-trials 15 --shuffle-pairs
    python optuna_cl.py --study C_optuna_real --report          (best settings, top trials, confirmation command)
"""
import argparse, json, os, subprocess, sys, time
import numpy as np, pandas as pd
import optuna

HERE = os.path.dirname(os.path.abspath(__file__)); EMB = os.path.dirname(HERE)


def space(trial):
    """Search space. Both sides learn a projection into a shared space (two-head, CLIP-style 'middle ground')."""
    return {
        "lr-net": trial.suggest_float("lr_net", 1e-5, 1e-3, log=True),
        "lr-head": trial.suggest_float("lr_head", 1e-4, 1e-2, log=True),
        "tau": trial.suggest_float("tau", 0.03, 0.5, log=True),
        "fixed-tau": trial.suggest_categorical("fixed_tau", [True, False]),
        "wd": trial.suggest_float("wd", 1e-5, 1e-1, log=True),
        "proj-dim": trial.suggest_categorical("proj_dim", [4, 8, 16, 32, 64, 128]),
        "proj-hidden": trial.suggest_categorical("proj_hidden", [0, 256]),
        "unfreeze": trial.suggest_categorical("unfreeze", ["none", "last1", "last2", "decoder"]),
        "pres-weight": trial.suggest_float("pres_weight", 0.1, 10.0, log=True),
        "loss": trial.suggest_categorical("loss", ["infonce", "both"]),
    }


def to_flags(p):
    f = []
    for k, v in p.items():
        if k == "fixed-tau":
            f += ["--fixed-tau"] if v else []
        else:
            f += [f"--{k}", str(v)]
    return f


def score_run(out):
    """Inner-val objective and (report-only) test retrieval from a finished training run."""
    R = pd.read_csv(os.path.join(out, "test_retrieval_summary.csv"))
    gains, w = [], []
    for _, r in R.iterrows():
        L = pd.read_csv(os.path.join(out, f"fold_{int(r.fold)}", "train_log.csv"))
        best = L.loc[L.epoch == int(r.best_epoch), "val_mean_rank"]
        v = float(best.iloc[0]) if len(best) else float(L.val_mean_rank.min())
        gains.append((r.n_val + 1) / 2 - v); w.append(r.n_val)
    obj = float(np.average(gains, weights=w))
    test_gain = float(np.average(R.chance_mean_rank - R.test_mean_rank, weights=R.n_test))
    return obj, test_gain, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--n-trials", type=int, default=15, help="trials run by THIS worker")
    ap.add_argument("--shuffle-pairs", action="store_true")
    ap.add_argument("--seed", type=int, default=2026, help="training seed for every trial (sampler seed differs per worker)")
    ap.add_argument("--path-dir", default=os.path.join(EMB, "conch_v2_meanpool_pca16"))
    ap.add_argument("--raw-dir", default=os.path.join(EMB, "Dataset001_ProstatempMRI", "imagesTr"))
    ap.add_argument("--model-dir", default="/gpfs/data/torcasso-lab/PERSONAL/mahima/nnunet_models/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres")
    ap.add_argument("--mat-dir", default="/gpfs/data/torcasso-lab/DATA/HM-MRI_and_PATH_MSADS2026/HM-MRI_data")
    ap.add_argument("--storage-dir", default=os.path.join(HERE, "optuna"))
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--control", default=None, help="with --report: name of the shuffled-pairs study to compare against")
    a = ap.parse_args()

    os.makedirs(a.storage_dir, exist_ok=True)
    from optuna.storages import JournalStorage
    try:
        from optuna.storages.journal import JournalFileBackend as Backend
    except ImportError:
        from optuna.storages import JournalFileStorage as Backend
    storage = JournalStorage(Backend(os.path.join(a.storage_dir, f"{a.study}.log")))

    if a.report:
        st = optuna.load_study(study_name=a.study, storage=storage)
        df = st.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
        df = df[df.state == "COMPLETE"].sort_values("value", ascending=False)
        df.to_csv(os.path.join(a.storage_dir, f"{a.study}_trials.csv"), index=False)
        pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
        cols = ["number", "value"] + [c for c in df.columns if c.startswith("params_")]
        print(f"{a.study}: {len(df)} completed trials. Objective = inner-val positions better than chance.")
        print(df[cols].head(10).round(4).to_string(index=False))
        b = st.best_trial
        print(f"\nbest trial {b.number}: inner-val gain {b.value:.3f}; params {json.dumps(b.params)}")
        if a.control:
            from scipy.stats import mannwhitneyu
            ct = optuna.load_study(study_name=a.control, storage=JournalStorage(Backend(os.path.join(a.storage_dir, f"{a.control}.log"))))
            cv = np.array([t.value for t in ct.trials if t.state == optuna.trial.TrialState.COMPLETE])
            rv = df.value.values
            u = mannwhitneyu(rv, cv, alternative="greater")
            print(f"\nControl ({a.control}, shuffled pairs, {len(cv)} trials): best {cv.max():.3f}, median {np.median(cv):.3f}")
            print(f"Real study: best {rv.max():.3f}, median {np.median(rv):.3f}; real > shuffled across trials: Mann-Whitney p = {u.pvalue:.3f}")
            print("Real signal = real best clearly above the shuffled best AND real trials better overall (small p). "
                  "Otherwise the best setting is search luck.")
        flags = " ".join(to_flags({k.replace('_', '-'): v for k, v in b.params.items()}))
        print("\nConfirm with 2 more seeds (held-out evaluation only after this step):")
        print(f"  sbatch --array=1-2 run_v2_meanpool.sbatch custom {a.study}_best {flags}")
        return

    sampler = optuna.samplers.TPESampler(n_startup_trials=15, multivariate=True,
                                         seed=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) + (1000 if a.shuffle_pairs else 0))
    st = optuna.create_study(study_name=a.study, storage=storage, direction="maximize", sampler=sampler, load_if_exists=True)
    st.set_user_attr("shuffle_pairs", a.shuffle_pairs)

    def objective(trial):
        p = space(trial)
        out = os.path.join(HERE, "outputs", a.study, f"trial_{trial.number:03d}")
        cmd = [sys.executable, "-u", os.path.join(HERE, "train_mri_contrastive.py"), "--path-enc", "conch",
               "--path-dir", a.path_dir, "--raw-dir", a.raw_dir, "--model-dir", a.model_dir, "--mat-dir", a.mat_dir,
               "--folds", "0", "1", "2", "3", "4", "--seed", str(a.seed), "--path-proj", "mlp", "--select-metric", "rank",
               "--out", out, "--overwrite"] + to_flags(p) + (["--shuffle-pairs"] if a.shuffle_pairs else [])
        t0 = time.time()
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "run.log"), "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            raise optuna.TrialPruned(f"training failed (exit {rc}); see {out}/run.log")
        obj, test_gain, R = score_run(out)
        trial.set_user_attr("test_gain_REPORT_ONLY", test_gain)
        trial.set_user_attr("seg_agreement_min", float(R.dice_orig_vs_ft.min()))
        trial.set_user_attr("best_epochs", ",".join(map(str, R.best_epoch)))
        trial.set_user_attr("minutes", round((time.time() - t0) / 60, 1))
        print(f"trial {trial.number}: inner-val gain {obj:.3f} | {json.dumps(trial.params)}", flush=True)
        return obj

    st.optimize(objective, n_trials=a.n_trials)


if __name__ == "__main__":
    main()
