from re import X
import gc
import glob
import math
import warnings
import numpy as np
import pandas as pd
from typing import List
import os

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except Exception:
    HAS_CAT = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = torch.cuda.is_available()
    if HAS_TORCH:
        print(f"[GPU] PyTorch CUDA: {torch.cuda.get_device_name(0)}")
except Exception:
    HAS_TORCH = False

DATA_DIR = "."
OUT_DIR = "."
N_SPLITS = 5
SEED = 42

XGB_PARAMS_BASE = dict(
    objective="binary:logistic",
    eval_metric="auc",
    tree_method="hist",
    device="cuda",
    learning_rate=0.02,
    max_depth=7,
    min_child_weight=20,
    subsample=0.85,
    colsample_bytree=0.7,
    reg_alpha=0.2,
    reg_lambda=1.0,
    n_estimators=10000,
    max_bin=256,
)

CAT_PARAMS = dict(
    iterations=6000,
    learning_rate=0.04,
    depth=8,
    l2_leaf_reg=5.0,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=SEED,
    od_type="Iter",
    od_wait=200,
    task_type="GPU",
    devices="0",
    bootstrap_type="Bernoulli",
    subsample=0.85,
    verbose=False,
)

TRANSFORMER_CONFIG = dict(
    cat_emb_dim=12,
    d_model=128,
    n_heads=8,
    n_layers=4,
    dim_ff=256,
    dropout=0.2,
    attn_dropout=0.1,
    batch_size=8192,
    lr=1e-3,
    weight_decay=1e-4,
    epochs=15,
    patience=3,
    max_seq_len=20,
    warmup_frac=0.05,
)


def list_parts(prefix: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(DATA_DIR, f"{prefix}*.parquet")))
    if not files:
        raise FileNotFoundError(f"No files for prefix {prefix}")
    return files


def downcast_pdf(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if df[c].dtype == "int64":
            mx, mn = df[c].max(), df[c].min()
            if mn >= 0 and mx < 255:
                df[c] = df[c].astype("uint8")
            elif mn >= 0 and mx < 65535:
                df[c] = df[c].astype("uint16")
            else:
                df[c] = df[c].astype("int32")
    return df


def load_parquet_concat(files: List[str]) -> pd.DataFrame:
    dfs = [downcast_pdf(pd.read_parquet(f)) for f in files]
    out = pd.concat(dfs, ignore_index=True)
    del dfs; gc.collect()
    return out


def get_feature_columns(df: pd.DataFrame):
    cols = list(df.columns)
    flag_cols = [c for c in cols if c.startswith("is_zero") or c in ("pclose_flag", "fclose_flag")]
    enc_cols = [c for c in cols if c.startswith("enc_")]
    paym_cols = sorted(
        [c for c in cols if c.startswith("enc_paym_")],
        key=lambda x: int(x.replace("enc_paym_", "")),
    )
    enc_cat_cols = [c for c in enc_cols if c not in paym_cols]
    pre_cols = [c for c in cols if c.startswith("pre_")]
    return pre_cols, enc_cat_cols, paym_cols, flag_cols


def aggregate_sequences(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["id", "rn"]).reset_index(drop=True)
    pre_cols, enc_cat_cols, paym_cols, flag_cols = get_feature_columns(df)

    num_for_agg = pre_cols + flag_cols + paym_cols
    cast_map = {c: "float32" for c in num_for_agg}
    df_num = df[["id"] + num_for_agg].astype(cast_map)

    g = df_num.groupby("id", sort=False)
    agg = g.agg(["mean", "max", "min", "sum", "std"])
    agg.columns = [f"{a}__{b}" for a, b in agg.columns]
    agg = agg.astype("float32")

    base = df.groupby("id", sort=False).agg({"rn": ["size", "max"]})
    base.columns = ["n_products", "max_rn"]

    df_sorted = df.sort_values(["id", "rn"])

    last = df_sorted.groupby("id", sort=False).tail(1).set_index("id")
    first = df_sorted.groupby("id", sort=False).head(1).set_index("id")
    last_cols_in = pre_cols + flag_cols + enc_cat_cols + paym_cols
    last = last[last_cols_in].add_suffix("__last")
    first = first[last_cols_in].add_suffix("__first")

    window_aggs = []
    for k in (3, 5, 10):
        df_w = df_sorted.groupby("id", sort=False).tail(k)
        cols_w = pre_cols + paym_cols
        df_w_num = df_w[["id"] + cols_w].astype({c: "float32" for c in cols_w})
        w_agg = df_w_num.groupby("id", sort=False).agg(["mean", "max", "min"])
        w_agg.columns = [f"{a}__w{k}_{b}" for a, b in w_agg.columns]
        window_aggs.append(w_agg.astype("float32"))

    pen = df_sorted.groupby("id", sort=False).tail(2).groupby("id", sort=False).head(1)
    pen = pen.set_index("id")
    pen = pen[paym_cols + pre_cols].add_suffix("__pen")

    enc_nunique = df.groupby("id", sort=False)[enc_cat_cols].nunique().add_suffix("__nunique")
    enc_cast = {c: "float32" for c in enc_cat_cols}
    enc_stats = df[["id"] + enc_cat_cols].astype(enc_cast).groupby("id", sort=False).agg(["mean", "max", "min"])
    enc_stats.columns = [f"{a}__{b}" for a, b in enc_stats.columns]
    enc_stats = enc_stats.astype("float32")

    paym_vals = df[paym_cols].values
    ids_arr = df["id"].values
    paym_share = []
    for status in (0, 1, 2, 3):
        mask = (paym_vals == status).astype(np.float32)
        s = pd.DataFrame({"id": ids_arr, "v": mask.sum(axis=1)}).groupby("id", sort=False)["v"].sum()
        paym_share.append(s.rename(f"paym_status{status}_sum"))
    paym_share_df = pd.concat(paym_share, axis=1)
    total = paym_share_df.sum(axis=1).replace(0, 1)
    for c in list(paym_share_df.columns):
        paym_share_df[c + "_ratio"] = (paym_share_df[c] / total).astype("float32")
    paym_share_df = paym_share_df.astype("float32")

    n_months = len(paym_cols)
    half = n_months // 2
    early_cols = paym_cols[:half]
    late_cols = paym_cols[half:]
    early_mean = df.groupby("id", sort=False)[early_cols].mean().mean(axis=1).rename("paym_early_mean").astype("float32")
    late_mean = df.groupby("id", sort=False)[late_cols].mean().mean(axis=1).rename("paym_late_mean").astype("float32")
    early_max = df.groupby("id", sort=False)[early_cols].max().max(axis=1).rename("paym_early_max").astype("float32")
    late_max = df.groupby("id", sort=False)[late_cols].max().max(axis=1).rename("paym_late_max").astype("float32")
    paym_trend_df = pd.concat([early_mean, late_mean, early_max, late_max], axis=1)
    paym_trend_df["paym_trend_diff"] = (paym_trend_df["paym_late_mean"] - paym_trend_df["paym_early_mean"]).astype("float32")

    paym_bad_raw = (df[paym_cols] >= 2).astype("uint8")
    paym_bad_raw["id"] = df["id"].values
    paym_bad_per_loan = paym_bad_raw.groupby("id", sort=False).sum().sum(axis=1).rename("paym_bad_total").astype("float32")
    paym_bad_share_per_loan = paym_bad_raw.groupby("id", sort=False).mean().mean(axis=1).rename("paym_bad_share_avg").astype("float32")
    paym_bad_max_loan = paym_bad_raw.drop(columns=["id"]).sum(axis=1).groupby(df["id"].values).max().rename("paym_bad_max_per_loan").astype("float32")
    paym_bad_df = pd.concat([paym_bad_per_loan, paym_bad_share_per_loan, paym_bad_max_loan], axis=1)

    last_records = df_sorted.groupby("id", sort=False).tail(1)
    last_max = last_records[paym_cols].max(axis=1)
    last_max.index = last_records["id"].values
    last_mean = last_records[paym_cols].mean(axis=1)
    last_mean.index = last_records["id"].values
    last_bad_df = pd.concat(
        [last_max.rename("paym_last_loan_max").astype("float32"),
         last_mean.rename("paym_last_loan_mean").astype("float32")],
        axis=1,
    )
    last_bad_df.index.name = "id"

    overdue_cols = [c for c in ["pre_loans5", "pre_loans530", "pre_loans3060",
                                "pre_loans6090", "pre_loans90"] if c in df.columns]
    overdue_sum = None
    if overdue_cols:
        overdue_sum = df.groupby("id", sort=False)[overdue_cols].sum().add_suffix("__sumtotal").astype("float32")
        overdue_sum["overdue_any_sum"] = overdue_sum.sum(axis=1).astype("float32")
        weights = {"pre_loans5": 1, "pre_loans530": 3, "pre_loans3060": 6,
                   "pre_loans6090": 12, "pre_loans90": 20}
        weighted = sum(overdue_sum[f"{c}__sumtotal"] * w for c, w in weights.items()
                       if f"{c}__sumtotal" in overdue_sum.columns)
        overdue_sum["overdue_weighted"] = weighted.astype("float32")

    frames = [base, agg, last, first, pen, enc_nunique, enc_stats,
              paym_share_df, paym_trend_df, paym_bad_df, last_bad_df]
    frames.extend(window_aggs)
    if overdue_sum is not None:
        frames.append(overdue_sum)

    out = pd.concat(frames, axis=1)
    out.index.name = "id"
    out = out.reset_index()

    std_cols = [c for c in out.columns if c.endswith("__std")]
    out[std_cols] = out[std_cols].fillna(0).astype("float32")
    out = out.fillna(0)
    print(f"   total features: {out.shape[1]-1}")
    return out


def train_xgb_gpu(X, y, X_test, folds, params, tag="XGB", use_pos_weight=True):
    oof = np.zeros(len(X), dtype=np.float32)
    pred = np.zeros(len(X_test), dtype=np.float32)
    feats = X.columns.tolist()
    importances = np.zeros(len(feats))
    dtest = xgb.DMatrix(X_test.values)
    p = dict(params)
    if use_pos_weight:
        pos = float(y.sum()); neg = float(len(y) - pos)
        p["scale_pos_weight"] = neg / max(pos, 1)
    for fold, (tr, va) in enumerate(folds):
        print(f"[{tag}] Fold {fold+1}/{len(folds)}")
        dtr = xgb.DMatrix(X.iloc[tr].values, label=y.iloc[tr].values)
        dva = xgb.DMatrix(X.iloc[va].values, label=y.iloc[va].values)
        booster = xgb.train(
            p, dtr, num_boost_round=p["n_estimators"],
            evals=[(dva, "valid")], early_stopping_rounds=300,
            verbose_eval=300,
        )
        oof[va] = booster.predict(dva, iteration_range=(0, booster.best_iteration + 1))
        pred += booster.predict(dtest, iteration_range=(0, booster.best_iteration + 1)) / len(folds)
        score = booster.get_score(importance_type="gain")
        for i, f in enumerate(feats):
            importances[i] += score.get(f"f{i}", 0.0) / len(folds)
        print(f"   AUC fold {fold+1}: {roc_auc_score(y.iloc[va], oof[va])}  best_iter={booster.best_iteration}")
        del booster, dtr, dva; gc.collect()

    print(f"[{tag}] OOF AUC: {roc_auc_score(y, oof)}")
    imp_df = pd.DataFrame({"feature": feats, "importance": importances}).sort_values("importance", ascending=False)
    return oof, pred, imp_df


def train_cat_gpu(X, y, X_test, folds):
    oof = np.zeros(len(X), dtype=np.float32)
    pred = np.zeros(len(X_test), dtype=np.float32)
    for fold, (tr, va) in enumerate(folds):
        print(f"[CAT-GPU] Fold {fold+1}/{len(folds)}")
        model = CatBoostClassifier(**CAT_PARAMS)
        model.fit(X.iloc[tr], y.iloc[tr], eval_set=(X.iloc[va], y.iloc[va]), use_best_model=True)
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        pred += model.predict_proba(X_test)[:, 1] / len(folds)
        print(f"   AUC fold {fold+1}: {roc_auc_score(y.iloc[va], oof[va])}")
        del model; gc.collect()
    print(f"[CAT-GPU] OOF AUC: {roc_auc_score(y, oof)}")
    return oof, pred


class TransformerSeqModel(nn.Module):
    def __init__(self, n_num, cat_cardinalities, cat_emb_dim=12, d_model=128,
                 n_heads=8, n_layers=4, dim_ff=256, dropout=0.2,
                 attn_dropout=0.1, max_seq_len=20):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(card + 1, cat_emb_dim, padding_idx=0) for card in cat_cardinalities
        ])
        in_dim = n_num + cat_emb_dim * len(cat_cardinalities)
        self.input_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_seq_len + 1, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        for layer in [encoder_layer]:
            for module in layer.modules():
                if isinstance(module, nn.MultiheadAttention):
                    module.dropout = attn_dropout

        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x_num, x_cat, mask):
        B, L, _ = x_num.shape
        embs = [emb(x_cat[..., i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_num] + embs, dim=-1)
        x = self.input_proj(x) # [B, L, d_model]
        cls = self.cls_token.expand(B, -1, -1) # [B, 1, d_model]
        x = torch.cat([cls, x], dim=1) # [B, L+1, d_model]
        x = x + self.pos_emb[:, : L + 1, :]
        cls_keep = torch.zeros(B, 1, device=mask.device, dtype=mask.dtype)
        full_mask = torch.cat([cls_keep, 1.0 - mask], dim=1).bool()
        all_pad = full_mask.all(dim=1)
        if all_pad.any():
            full_mask[all_pad, 0] = False
        x = self.encoder(x, src_key_padding_mask=full_mask)
        cls_out = self.final_norm(x[:, 0]) # [B, d_model]
        return self.head(self.dropout(cls_out)).squeeze(-1)


def build_padded_tensors(raw_df, num_cols, cat_cols, id_order, max_len, scaler_stats=None):
    raw_df = raw_df.sort_values(["id", "rn"]).reset_index(drop=True)
    Xn_all = raw_df[num_cols].astype(np.float32).values
    Xc_all = raw_df[cat_cols].astype(np.int32).values + 1
    if scaler_stats is None:
        mean = Xn_all.mean(axis=0).astype(np.float32)
        std = Xn_all.std(axis=0).astype(np.float32) + 1e-6
        scaler_stats = (mean, std)
    mean, std = scaler_stats
    Xn_all = (Xn_all - mean) / std
    ids = raw_df["id"].values
    uniq, idx = np.unique(ids, return_index=True)
    order = np.argsort(idx)
    uniq, idx = uniq[order], idx[order]
    ends = np.append(idx[1:], len(ids))
    id_to_range = dict(zip(uniq.astype(np.int64), zip(idx.tolist(), ends.tolist())))
    N = len(id_order)
    F_num = len(num_cols)
    F_cat = len(cat_cols)
    Xn = np.zeros((N, max_len, F_num), dtype=np.float32)
    Xc = np.zeros((N, max_len, F_cat), dtype=np.int32)
    mask = np.zeros((N, max_len), dtype=np.float32)
    for i, _id in enumerate(id_order):
        rng = id_to_range.get(int(_id))
        if rng is None:
            continue
        s, e = rng
        L = min(e - s, max_len)
        Xn[i, :L] = Xn_all[e - L:e]
        Xc[i, :L] = Xc_all[e - L:e]
        mask[i, :L] = 1.0
    return Xn, Xc, mask, scaler_stats


def train_transformer_on_raw(train_files, test_files, target_df, sample_df, folds_ids):
    device = torch.device("cuda")
    cfg = TRANSFORMER_CONFIG
    max_len = cfg["max_seq_len"]
    train_raw = pd.concat([pd.read_parquet(f) for f in train_files], ignore_index=True)
    test_raw = pd.concat([pd.read_parquet(f) for f in test_files], ignore_index=True)
    all_cols = [c for c in train_raw.columns if c not in ("id", "rn")]
    cat_cols = [c for c in all_cols if c.startswith("enc_") and not c.startswith("enc_paym_")]
    num_cols = [c for c in all_cols if c not in cat_cols]
    cat_cardinalities = [
        int(max(train_raw[c].max(), test_raw[c].max())) + 1 for c in cat_cols
    ]
    target_ids = target_df["id"].values
    target_labels = target_df["flag"].values.astype(np.float32)
    sample_ids = sample_df["id"].values
    Xn_tr, Xc_tr, M_tr, scaler_stats = build_padded_tensors(
        train_raw, num_cols, cat_cols, target_ids, max_len
    )
    del train_raw; gc.collect()
    Xn_te, Xc_te, M_te, _ = build_padded_tensors(
        test_raw, num_cols, cat_cols, sample_ids, max_len, scaler_stats=scaler_stats
    )
    del test_raw; gc.collect()
    print(f"[TF] Xn train: {Xn_tr.nbytes/1e9:.2f} GB, Xc train: {Xc_tr.nbytes/1e9:.2f} GB")
    Xn_tr_t = torch.from_numpy(Xn_tr).to(device)
    Xc_tr_t = torch.from_numpy(Xc_tr).long().to(device)
    M_tr_t = torch.from_numpy(M_tr).to(device)
    Y_tr_t = torch.from_numpy(target_labels).to(device)
    del Xn_tr, Xc_tr, M_tr; gc.collect()
    Xn_te_t = torch.from_numpy(Xn_te).to(device)
    Xc_te_t = torch.from_numpy(Xc_te).long().to(device)
    M_te_t = torch.from_numpy(M_te).to(device)
    del Xn_te, Xc_te, M_te; gc.collect()
    F_num = len(num_cols); F_cat = len(cat_cols)
    BS = cfg["batch_size"]
    N_test = Xn_te_t.size(0)

    @torch.no_grad()
    def predict(model, Xn, Xc, M):
        model.eval()
        N = Xn.size(0)
        preds = torch.empty(N, dtype=torch.float32, device=device)
        for i in range(0, N, BS):
            with torch.cuda.amp.autocast(dtype=torch.float16):
                logit = model(Xn[i:i+BS], Xc[i:i+BS], M[i:i+BS])
            preds[i:i+BS] = torch.sigmoid(logit.float())
        return preds.cpu().numpy()

    oof = np.zeros(len(target_ids), dtype=np.float32)
    pred = np.zeros(N_test, dtype=np.float32)
    for fold, (tr_idx, va_idx) in enumerate(folds_ids):
        print(f"[TF] Fold {fold+1}/{len(folds_ids)}")
        tr_idx_t = torch.from_numpy(np.asarray(tr_idx, dtype=np.int64)).to(device)
        va_idx_t = torch.from_numpy(np.asarray(va_idx, dtype=np.int64)).to(device)
        tr_y_np = target_labels[tr_idx]
        va_y_np = target_labels[va_idx]
        model = TransformerSeqModel(
            n_num=F_num,
            cat_cardinalities=cat_cardinalities,
            cat_emb_dim=cfg["cat_emb_dim"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            dim_ff=cfg["dim_ff"],
            dropout=cfg["dropout"],
            attn_dropout=cfg["attn_dropout"],
            max_seq_len=max_len,
        ).to(device)
        loss_fn = nn.BCEWithLogitsLoss()
        optim = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            betas=(0.9, 0.98),
        )
        n_tr = len(tr_idx)
        steps_per_epoch = math.ceil(n_tr / BS)
        total_steps = steps_per_epoch * cfg["epochs"]
        warmup_steps = max(1, int(total_steps * cfg["warmup_frac"]))

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)
        scaler = torch.cuda.amp.GradScaler()
        best_auc, best_va_pred, best_test_pred, no_improve = 0, None, None, 0
        for epoch in range(cfg["epochs"]):
            model.train()
            perm = tr_idx_t[torch.randperm(n_tr, device=device)]
            running_loss = 0.0
            n_batches = 0
            for i in range(0, n_tr, BS):
                b = perm[i:i+BS]
                optim.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    logit = model(Xn_tr_t[b], Xc_tr_t[b], M_tr_t[b])
                    loss = loss_fn(logit, Y_tr_t[b])
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
                sched.step()
                running_loss += loss.item()
                n_batches += 1

            model.eval()
            va_preds = torch.empty(len(va_idx), dtype=torch.float32, device=device)
            with torch.no_grad():
                for i in range(0, len(va_idx), BS):
                    b = va_idx_t[i:i+BS]
                    with torch.cuda.amp.autocast(dtype=torch.float16):
                        logit = model(Xn_tr_t[b], Xc_tr_t[b], M_tr_t[b])
                    va_preds[i:i+BS] = torch.sigmoid(logit.float())
            va_preds_np = va_preds.cpu().numpy()
            auc = roc_auc_score(va_y_np, va_preds_np)
            print(f"   epoch {epoch+1}: loss={running_loss/n_batches}  AUC={auc}")

            if auc > best_auc:
                best_auc = auc
                best_va_pred = va_preds_np.copy()
                best_test_pred = predict(model, Xn_te_t, Xc_te_t, M_te_t)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= cfg["patience"]:
                    print(f"   early stop at epoch {epoch+1}")
                    break

        oof[va_idx] = best_va_pred
        pred += best_test_pred / len(folds_ids)
        print(f"   best fold AUC: {best_auc}")
        del model, tr_idx_t, va_idx_t; gc.collect()
        torch.cuda.empty_cache()
    del Xn_tr_t, Xc_tr_t, M_tr_t, Y_tr_t, Xn_te_t, Xc_te_t, M_te_t
    torch.cuda.empty_cache()
    print(f"[TF] OOF AUC: {roc_auc_score(target_labels, oof)}")
    return oof, pred


def stack_with_logreg(oofs, preds, y, names):
    Z_oof = np.column_stack(oofs)
    Z_test = np.column_stack(preds)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    stack_oof = np.zeros(len(y))
    stack_test = np.zeros(Z_test.shape[0])
    for tr, va in skf.split(Z_oof, y):
        meta = LogisticRegression(C=1.0, max_iter=1000)
        meta.fit(Z_oof[tr], y.iloc[tr])
        stack_oof[va] = meta.predict_proba(Z_oof[va])[:, 1]
        stack_test += meta.predict_proba(Z_test)[:, 1] / 5
    auc = roc_auc_score(y, stack_oof)
    print(f"   Stacked OOF AUC: {auc}")
    meta = LogisticRegression(C=1.0, max_iter=1000).fit(Z_oof, y)
    print(f"   Meta coefs: {dict(zip(names, meta.coef_[0].round(4)))}, intercept: {meta.intercept_[0]}")
    return stack_oof, stack_test, auc


def rank_average(preds_list):
    n = len(preds_list[0])
    avg = np.zeros(n)
    for p in preds_list:
        avg += rankdata(p) / n
    return avg / len(preds_list)


def stack_with_logreg_on_ranks(oofs, preds, y, names):
    n_oof = len(y); n_test = len(preds[0])
    Z_oof = np.column_stack([rankdata(o) / n_oof for o in oofs])
    Z_test = np.column_stack([rankdata(p) / n_test for p in preds])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    stack_oof = np.zeros(n_oof); stack_test = np.zeros(n_test)
    for tr, va in skf.split(Z_oof, y):
        meta = LogisticRegression(C=1.0, max_iter=1000)
        meta.fit(Z_oof[tr], y.iloc[tr])
        stack_oof[va] = meta.predict_proba(Z_oof[va])[:, 1]
        stack_test += meta.predict_proba(Z_test)[:, 1] / 5
    auc = roc_auc_score(y, stack_oof)
    print(f"   Stacked-on-ranks OOF AUC: {auc}")
    meta = LogisticRegression(C=1.0, max_iter=1000).fit(Z_oof, y)
    print(f"   Meta coefs: {dict(zip(names, meta.coef_[0].round(4)))}")
    return stack_oof, stack_test, auc


def main():
    print(">> Loading train data...")
    train_files = list_parts("train_data")
    test_files = list_parts("test_data")

    train_raw = load_parquet_concat(train_files)
    print(f"   train_raw: {train_raw.shape}")
    print(">> Aggregating train sequences...")
    train_feat = aggregate_sequences(train_raw)
    del train_raw; gc.collect()

    test_raw = load_parquet_concat(test_files)
    print(f"   test_raw: {test_raw.shape}")
    print(">> Aggregating test sequences...")
    test_feat = aggregate_sequences(test_raw)
    del test_raw; gc.collect()

    target = pd.read_csv(os.path.join(DATA_DIR, "train_target.csv"))
    sample = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    print(f"   target: {target.shape}, positive rate: {target['flag'].mean()}")

    train_full = target.merge(train_feat, on="id", how="left").fillna(0)
    test_full = sample[["id"]].merge(test_feat, on="id", how="left").fillna(0)
    del train_feat, test_feat; gc.collect()

    y = train_full["flag"].astype(np.int8)
    feat_cols = [c for c in train_full.columns if c not in ("id", "flag")]
    X = train_full[feat_cols].astype("float32")
    X_test = test_full[feat_cols].astype("float32")
    test_ids = test_full["id"].values
    print(f"   features: {X.shape[1]}, train: {len(X)}, test: {len(X_test)}")
    del train_full, test_full; gc.collect()

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = list(skf.split(X, y))
    oofs, preds, names = [], [], []

    if HAS_TORCH:
        try:
            oof_tf, pred_tf = train_transformer_on_raw(train_files, test_files, target, sample, folds)
            oofs.append(oof_tf); preds.append(pred_tf); names.append("TF")
        except Exception as e:
            print(f"[!] Transformer failed: {e}")
            import traceback; traceback.print_exc()

    if HAS_XGB:
        p1 = dict(XGB_PARAMS_BASE); p1["random_state"] = SEED; p1["max_depth"] = 7
        oof_xgb1, pred_xgb1, imp_df = train_xgb_gpu(
            X, y, X_test, folds, p1, tag="XGB-bal", use_pos_weight=True
        )
        imp_df.head(100).to_csv(os.path.join(OUT_DIR, "feature_importance_top100.csv"), index=False)
        print(">> Top-15 features (XGB-bal):")
        print(imp_df.head(15).to_string(index=False))
        oofs.append(oof_xgb1); preds.append(pred_xgb1); names.append("XGB_bal")

        p2 = dict(XGB_PARAMS_BASE)
        p2["random_state"] = SEED + 7
        p2["max_depth"] = 8
        p2["learning_rate"] = 0.025
        p2["colsample_bytree"] = 0.65
        p2["subsample"] = 0.8
        oof_xgb2, pred_xgb2, _ = train_xgb_gpu(
            X, y, X_test, folds, p2, tag="XGB-nobal", use_pos_weight=False
        )
        oofs.append(oof_xgb2); preds.append(pred_xgb2); names.append("XGB_nobal")
        p3 = dict(XGB_PARAMS_BASE)
        p3["random_state"] = SEED + 101
        p3["max_depth"] = 7
        p3["learning_rate"] = 0.03
        p3["colsample_bytree"] = 0.75
        p3["subsample"] = 0.85
        p3["min_child_weight"] = 30
        oof_xgb3, pred_xgb3, _ = train_xgb_gpu(X, y, X_test, folds, p3, tag="XGB-nobal2", use_pos_weight=False)
        oofs.append(oof_xgb3); preds.append(pred_xgb3); names.append("XGB_nobal2")

    if HAS_CAT:
        try:
            oof_cat, pred_cat = train_cat_gpu(X, y, X_test, folds)
            oofs.append(oof_cat); preds.append(pred_cat); names.append("CAT")
        except Exception as e:
            print(f"[!] CatBoost failed: {e}")

    candidates = []
    simple_oof = np.mean(oofs, axis=0)
    simple_test = np.mean(preds, axis=0)
    candidates.append(("simple_mean", roc_auc_score(y, simple_oof), simple_oof, simple_test))

    rank_oof = rank_average(oofs)
    rank_test = rank_average(preds)
    candidates.append(("rank_avg", roc_auc_score(y, rank_oof), rank_oof, rank_test))

    if len(oofs) >= 2:
        stk_oof, stk_test, stk_auc = stack_with_logreg(oofs, preds, y, names)
        candidates.append(("stack_lr", stk_auc, stk_oof, stk_test))

        stk_r_oof, stk_r_test, stk_r_auc = stack_with_logreg_on_ranks(oofs, preds, y, names)
        candidates.append(("stack_lr_ranks", stk_r_auc, stk_r_oof, stk_r_test))

    print("\n>> Blending candidates:")
    for nm, auc, _, _ in candidates:
        print(f"   {nm}: {auc}")

    best = max(candidates, key=lambda x: x[1])
    print(f"\n>> Selected: {best[0]} (AUC {best[1]})")
    final_pred = best[3]

    sub = pd.DataFrame({"id": test_ids, "flag": final_pred})
    sub = sample[["id"]].merge(sub, on="id", how="left")
    sub["flag"] = sub["flag"].fillna(sub["flag"].mean())
    out_path = os.path.join(OUT_DIR, "submission.csv")
    sub.to_csv(out_path, index=False)
    print(f"\n>> Submission saved to {out_path}")


if __name__ == "__main__":
    main()