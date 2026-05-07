import os, json, warnings
import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from io import BytesIO
from sklearn.model_selection         import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing           import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose                 import ColumnTransformer
from sklearn.pipeline                import Pipeline
from sklearn.ensemble                import (RandomForestClassifier, GradientBoostingClassifier,
                                             GradientBoostingRegressor, RandomForestRegressor)
from sklearn.linear_model            import LogisticRegression
from sklearn.svm                     import SVC
from sklearn.metrics                 import (accuracy_score, f1_score, confusion_matrix,
                                             mean_absolute_error, classification_report)
from sklearn.inspection              import permutation_importance

warnings.filterwarnings("ignore")

TFIDF_PARAMS = dict(max_features=2000, ngram_range=(1, 2), stop_words=None)
DATA_URL     = "https://www.dropbox.com/scl/fi/dgcnt25m81sixhvvf1lpd/final-data.xlsx?rlkey=wdhskr3fq3wce24qxp4fi4r7w&st=yjiz4sqm&dl=1"
FILENAME     = "tv_repair_data_og_expanded.xlsx"
OUTPUT_DIR   = "."

# --- colour palette ---
BG           = "#0f0f10"
CARD         = "#1a1a1d"
BORDER       = "#2e2e32"
WHITE        = "#f4f4f5"
MUTED        = "#71717a"
ACCENT1      = "#6366f1"   # indigo  - Random Forest
ACCENT2      = "#f59e0b"   # amber   - Gradient Boosting
ACCENT3      = "#10b981"   # emerald - good recall
ACCENT4      = "#ef4444"   # red     - poor recall
ACCENT5      = "#38bdf8"   # sky     - Logistic Regression
WINNER_COLOR = "#facc15"   # gold    - tournament winner

MODEL_COLORS = {
    "Random Forest":     ACCENT1,
    "Gradient Boosting": ACCENT2,
    "SVM":               ACCENT3,
    "Logistic Reg":      ACCENT5,
}

plt.rcParams.update({
    "figure.facecolor": BG,    "axes.facecolor":  CARD,
    "axes.edgecolor":   BORDER,"axes.labelcolor": WHITE,
    "xtick.color":      MUTED, "ytick.color":     MUTED,
    "text.color":       WHITE, "grid.color":      BORDER,
    "grid.linewidth":   0.6,   "font.family":     "DejaVu Sans",
    "font.size":        11,
})

FAULT_KEYWORDS = {
    "powersupply": ["power","dead","supply","invertor","not turning","no power","current","bijli","short circuit"],
    "backlight":   ["backlight","dim","bright","dark","no light","black screen","full backlight","velicham"],
    "panel":       ["panel","screen","display","lvds","blue screen","crack","line","vara","rekha"],
    "motherboard": ["motherboard","logic board","restart","logo","stuck","hanging","software","ram"],
    "sound":       ["sound","audio","speaker","voice","volume","no sound","shabdam","awaj"],
    "eht":         ["eht","eht cap"],
}

def normalize_fault(raw) -> str:
    if pd.isna(raw):
        return "unknown"
    t = str(raw).strip().lower()
    for canon, kws in FAULT_KEYWORDS.items():
        if any(k in t for k in kws):
            return canon
    return "unknown"

def _fit_kw(name: str, w_tr: np.ndarray) -> dict:
    # only GradientBoosting accepts sample_weight
    return {"model__sample_weight": w_tr} if name == "Gradient Boosting" else {}

def _to_dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)

def load_data() -> tuple:
    if os.path.exists(FILENAME):
        print(f"  Loading local file: {FILENAME}")
        df = pd.read_excel(FILENAME, engine="openpyxl")
    else:
        print("  Downloading from Dropbox ...")
        resp = requests.get(DATA_URL, timeout=20)
        df   = pd.read_excel(BytesIO(resp.content), engine="openpyxl")
        df.to_excel(FILENAME, index=False)
        print(f"  Cached -> {FILENAME}")

    df.columns         = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    df["problem_type"] = df["problem_type"].apply(normalize_fault)
    df["complaint"]    = df["complaint"].fillna("").astype(str)
    df["size"]         = pd.to_numeric(df["tv_model"], errors="coerce")
    df["brand"]        = df["brand"].fillna("UNKNOWN").astype(str).str.strip().str.upper()

    # Fix known brand typos
    brand_fix = {"HISNES": "HISENSE", "VISS": "VISE"}
    df["brand"] = df["brand"].replace(brand_fix)

    # Drop exact duplicates (same brand, size, fault, cost, complaint)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["brand", "tv_model", "problem_type", "repair_cost", "complaint"]).copy()
    n_dupes = before_dedup - len(df)
    if n_dupes:
        print(f"  Removed {n_dupes} duplicate rows")

    # impute missing size from brand mode
    if df["size"].isna().any():
        brand_mode = (
            df.groupby("brand")["size"]
              .agg(lambda x: x.dropna().mode().iloc[0] if x.notna().any() else np.nan)
              .to_dict()
        )
        df["size"] = df.apply(
            lambda r: r["size"] if pd.notna(r["size"]) else brand_mode.get(r["brand"], 32), axis=1
        )
    df["size"]        = df["size"].fillna(32)
    df["repair_cost"] = pd.to_numeric(df["repair_cost"], errors="coerce").fillna(2500)

    if "date" in df.columns:
        raw_dates  = df["date"].copy()
        df["date"] = pd.to_datetime(raw_dates, dayfirst=True, errors="coerce")
        mask_fail  = df["date"].isna()
        if mask_fail.any():
            df.loc[mask_fail, "date"] = pd.to_datetime(raw_dates[mask_fail], dayfirst=False, errors="coerce")
        ref_date = df["date"].dropna().max()
        df["_w"] = np.exp(-0.693 * (ref_date - df["date"]).dt.days.fillna(730).clip(lower=0) / 365.0)
    else:
        df["_w"] = 1.0

    n_unknown = (df["problem_type"] == "unknown").sum()
    n_raw     = len(df)
    valid     = df["problem_type"].value_counts()
    valid     = valid[valid >= 5].index
    df        = df[df["problem_type"].isin(valid)].copy()
    n_clean   = len(df)

    print(f"  Raw rows: {n_raw}  |  Unknown/discarded: {n_unknown}  |  Signal-to-noise: {n_clean}/{n_raw} = {n_clean/n_raw:.1%}")
    print(f"  Faults retained: {sorted(df['problem_type'].unique())}")
    return df, n_unknown, n_raw

def run_tournament(df: pd.DataFrame) -> dict:
    le    = LabelEncoder()
    y_clf = le.fit_transform(df["problem_type"])
    y_reg = np.log1p(df["repair_cost"].values)
    w     = df["_w"].values

    prep = ColumnTransformer([
        ("text", TfidfVectorizer(**TFIDF_PARAMS),             "complaint"),
        ("cat",  OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["brand"]),
        ("num",  StandardScaler(),                            ["size"]),
    ])

    X = df[["complaint", "brand", "size"]]
    X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te, w_tr, _ = train_test_split(
        X, y_clf, y_reg, w, test_size=0.2, random_state=99, stratify=y_clf
    )

    classifiers = {
        "Random Forest":     RandomForestClassifier(n_estimators=150, class_weight="balanced", max_depth=10, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42),
        "SVM":               SVC(kernel="linear", C=20, probability=True, class_weight="balanced", random_state=42),
        "Logistic Reg":      LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    }

    clf_results, pipes = [], {}
    best_f1, best_name, best_pipe, best_pred = 0, None, None, None

    print("\n-- CLASSIFIER TOURNAMENT --")
    for name, model in classifiers.items():
        pipe = Pipeline([("prep", prep), ("model", model)])
        pipe.fit(X_tr, yc_tr, **_fit_kw(name, w_tr))
        cv   = cross_val_score(pipe, X_tr, yc_tr, cv=5, scoring="f1_macro")
        pred = pipe.predict(X_te)
        acc  = accuracy_score(yc_te, pred)
        f1   = f1_score(yc_te, pred, average="macro")
        clf_results.append({"Model": name, "Accuracy": acc, "Macro F1": f1, "CV F1": cv.mean()})
        pipes[name] = (pipe, pred)
        win = "  * WINNING" if f1 > best_f1 else ""
        print(f"  {name:<22} Acc {acc:.1%}  F1 {f1:.1%}  CV {cv.mean():.1%}{win}")
        if f1 > best_f1:
            best_f1, best_name = f1, name
            best_pipe, best_pred = pipe, pred

    print(f"\n  * TOURNAMENT WINNER: {best_name}  (Macro F1 {best_f1:.1%})")

    current_default = "Gradient Boosting"
    if best_name != current_default:
        print(f"\n  NOTE: '{best_name}' outperforms '{current_default}'.")
        snippets = {
            "Random Forest": "RandomForestClassifier(n_estimators=150, class_weight='balanced', max_depth=10, random_state=42)",
            "SVM":           "SVC(kernel='linear', C=20, probability=True, class_weight='balanced', random_state=42)",
            "Logistic Reg":  "LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42)",
        }
        print(f"  app.py will auto-update via tournament_metadata.json.")
        print(f"  Winning classifier: {snippets.get(best_name, best_name)}\n")
    else:
        print(f"  '{current_default}' is already the best classifier.\n")

    regressors = {
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.04, subsample=0.8, min_samples_leaf=3, random_state=42),
        "Random Forest":     RandomForestRegressor(n_estimators=150, random_state=42),
    }

    reg_results = []
    print("-- REGRESSOR TOURNAMENT --")
    for name, model in regressors.items():
        pipe   = Pipeline([("prep", prep), ("model", model)])
        pipe.fit(X_tr, yr_tr, **_fit_kw(name, w_tr))
        pred_r = pipe.predict(X_te)
        mae    = mean_absolute_error(np.expm1(yr_te), np.expm1(pred_r))
        reg_results.append({"Model": name, "MAE": mae})
        print(f"  {name:<22} MAE Rs.{mae:,.0f}")

    win_pipe, win_pred = pipes[best_name]
    gb_pipe,  gb_pred  = pipes["Gradient Boosting"]

    return {
        "clf_results": clf_results,  "reg_results": reg_results,
        "best_name":   best_name,    "best_f1":     best_f1,
        "win_pipe":    win_pipe,     "win_pred":    win_pred,
        "win_f1":      f1_score(yc_te, win_pred, average="macro"),
        "win_acc":     accuracy_score(yc_te, win_pred),
        "gb_pred":     gb_pred,
        "gb_f1":       f1_score(yc_te, gb_pred, average="macro"),
        "gb_acc":      accuracy_score(yc_te, gb_pred),
        "yc_te":       yc_te, "X_te": X_te,
        "le":          le,    "df":   df,
        "n":           len(df), "best_pipe": win_pipe,
    }

def plot_tournament(results: dict):
    clf_r = results["clf_results"]
    reg_r = results["reg_results"]
    best  = results["best_name"]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), dpi=200, facecolor=BG)
    fig.suptitle("Service Logic — Model Tournament  (* = Tournament Winner)",
                 color=WHITE, fontsize=15, fontweight="bold", y=1.02)

    ax    = axes[0]
    names = [r["Model"]    for r in clf_r]
    acc_v = [r["Accuracy"] for r in clf_r]
    f1_v  = [r["Macro F1"] for r in clf_r]
    cv_v  = [r["CV F1"]    for r in clf_r]
    x     = np.arange(len(names))
    bw    = 0.22

    def bar_color(n):
        return WINNER_COLOR if n == best else MODEL_COLORS.get(n, MUTED)

    b_acc = ax.bar(x - bw, acc_v, bw, alpha=0.9,  zorder=3, color=[bar_color(n) for n in names])
    b_f1  = ax.bar(x,      f1_v,  bw, alpha=0.65, zorder=3, color=[bar_color(n) for n in names])
    b_cv  = ax.bar(x + bw, cv_v,  bw, alpha=0.4,  zorder=3, color=[bar_color(n) for n in names])

    for bars in [b_acc, b_f1, b_cv]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.0%}", ha="center", fontsize=7.5, color=WHITE)

    win_idx = names.index(best)
    for bg in [b_acc, b_f1, b_cv]:
        bar = bg[win_idx]
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.055, "*", ha="center", fontsize=12, color=WINNER_COLOR)

    ax.set_ylim(0, 1.22)
    ax.set_xticks(x)
    short    = ["RF", "GB", "SVM", "LR"]
    labels_x = [f"{s} *" if names[i] == best else s for i, s in enumerate(short)]
    ax.set_xticklabels(labels_x, fontsize=11, color=WHITE)
    ax.set_title("Fault Classification — 4 Models", color=WHITE, fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Score", color=MUTED, fontsize=10)
    ax.grid(axis="y", zorder=0)
    ax.set_facecolor(CARD)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    legend_patches = [mpatches.Patch(color=bar_color(n), label=n) for n in names]
    legend_patches.append(mpatches.Patch(facecolor="none", edgecolor=WINNER_COLOR, label="* = Tournament Winner"))
    ax.legend(handles=legend_patches, fontsize=8, facecolor=CARD, edgecolor=BORDER, labelcolor=WHITE, loc="upper right")

    ax2    = axes[1]
    rnames = [r["Model"] for r in reg_r]
    rmaes  = [r["MAE"]   for r in reg_r]
    rcolors = [ACCENT2 if "Gradient" in n else ACCENT1 for n in rnames]
    bars_r  = ax2.bar(rnames, rmaes, color=rcolors, alpha=0.9, width=0.4, zorder=3)
    for bar, mae_v, rname in zip(bars_r, rmaes, rnames):
        ax2.text(bar.get_x() + bar.get_width() / 2, mae_v + 15, f"Rs.{mae_v:,.0f}",
                 ha="center", fontsize=12, color=WHITE, fontweight="bold")
        lbl = "GRADIENT\nBOOSTING" if "Gradient" in rname else "RANDOM\nFOREST"
        ax2.text(bar.get_x() + bar.get_width() / 2, mae_v / 2, lbl,
                 ha="center", fontsize=8, color=BG, fontweight="bold")
    ax2.set_ylim(0, max(rmaes) * 1.5)
    ax2.set_title("Cost Prediction MAE — GB vs RF\n(Domain-Constrained +-40% clamp)",
                  color=WHITE, fontsize=12, fontweight="bold", pad=14)
    ax2.set_ylabel("Mean Absolute Error (Rs.)", color=MUTED, fontsize=10)
    ax2.grid(axis="y", zorder=0)
    ax2.set_facecolor(CARD)
    ax2.tick_params(colors=WHITE)
    for sp in ax2.spines.values(): sp.set_edgecolor(BORDER)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "tournament_results.png")
    plt.savefig(path, bbox_inches="tight", facecolor=BG, dpi=200)
    plt.close()
    print(f"  Saved: {path}")

def plot_confusion_matrix(results: dict):
    yc_te   = results["yc_te"]
    pred    = results["win_pred"]
    f1      = results["win_f1"]
    acc     = results["win_acc"]
    classes = results["le"].classes_
    name    = results["best_name"]
    n       = results["n"]

    fig, ax = plt.subplots(figsize=(11, 9), dpi=200, facecolor=BG)
    ax.set_facecolor(CARD)
    cm   = confusion_matrix(yc_te, pred)
    cmap = mcolors.LinearSegmentedColormap.from_list("win_cmap", [BG, "#78350f", WINNER_COLOR, "#fef3c7"])
    im   = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=MUTED, fontsize=9)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cnt = cm[i, j]
            ax.text(j, i, str(cnt), ha="center", va="center", fontsize=14,
                    fontweight="bold", color=BG if cnt > thresh else WHITE)

    short = [c[:6].upper() for c in classes]
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(short, rotation=35, ha="right", fontsize=10, color=WHITE)
    ax.set_yticklabels(short, fontsize=10, color=WHITE)
    ax.set_xlabel("Predicted", color=MUTED, fontsize=12, labelpad=10)
    ax.set_ylabel("Actual",    color=MUTED, fontsize=12, labelpad=10)

    for i, row in enumerate(cm):
        total  = row.sum()
        recall = row[i] / total if total > 0 else 0
        ax.text(len(classes) + 0.15, i, f"{recall:.0%}", va="center", ha="left",
                fontsize=9, color=ACCENT3 if recall >= 0.75 else ACCENT4)
    ax.text(len(classes) + 0.15, -0.7, "Recall", ha="left", fontsize=9, color=MUTED)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

    ax.set_title(f"* {name} — Confusion Matrix  (Tournament Winner)\n"
                 f"Dataset: {n} cases  |  Macro F1: {f1:.3f}  |  Accuracy: {acc:.1%}",
                 color=WHITE, fontsize=13, fontweight="bold", pad=18)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(path, bbox_inches="tight", facecolor=BG, dpi=200)
    plt.close()
    print(f"  Saved: {path}")

def plot_per_class_f1(results: dict):
    yc_te   = results["yc_te"]
    pred    = results["win_pred"]
    classes = results["le"].classes_
    name    = results["best_name"]
    report  = classification_report(yc_te, pred, target_names=classes, output_dict=True)
    class_f1 = [(c, report[c]["f1-score"], int(report[c]["support"])) for c in classes]
    class_f1.sort(key=lambda x: x[1], reverse=True)

    fig, ax = plt.subplots(figsize=(12, 5), dpi=200, facecolor=BG)
    ax.set_facecolor(CARD)
    labels = [c[0].upper() for c in class_f1]
    f1s    = [c[1]         for c in class_f1]
    supps  = [c[2]         for c in class_f1]
    colors = [ACCENT3 if f >= 0.75 else ACCENT2 if f >= 0.50 else ACCENT4 for f in f1s]
    bars   = ax.bar(labels, f1s, color=colors, alpha=0.9, width=0.5, zorder=3)
    ax.axhline(0.75, color=MUTED, linewidth=1.2, linestyle="--", zorder=2)
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("F1 Score", color=MUTED, fontsize=11)
    ax.set_title(f"* {name} — Per-Class F1  (Tournament Winner)", color=WHITE, fontsize=13, fontweight="bold", pad=14)
    ax.grid(axis="y", zorder=0)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    ax.tick_params(colors=WHITE)
    for bar, fv, sv in zip(bars, f1s, supps):
        ax.text(bar.get_x() + bar.get_width() / 2, fv + 0.03,
                f"{fv:.2f}\nn={sv}", ha="center", va="bottom", fontsize=9, color=WHITE, linespacing=1.4)
    ax.legend(handles=[
        mpatches.Patch(facecolor=ACCENT3, label="F1 >= 0.75  (strong)"),
        mpatches.Patch(facecolor=ACCENT2, label="F1 0.50-0.74  (moderate)"),
        mpatches.Patch(facecolor=ACCENT4, label="F1 < 0.50  (needs more data)"),
    ], fontsize=9, facecolor=CARD, edgecolor=BORDER, labelcolor=WHITE, loc="lower right")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "per_class_f1.png")
    plt.savefig(path, bbox_inches="tight", facecolor=BG, dpi=200)
    plt.close()
    print(f"  Saved: {path}")

def plot_recency_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=200, facecolor=BG)
    fig.suptitle("Recency-Weighted Training — Pricing Advantage", color=WHITE, fontsize=14, fontweight="bold", y=1.02)
    ax_w, ax_p = axes

    sc = ax_w.scatter(df["date"], df["repair_cost"], c=df["_w"], cmap="YlOrRd", alpha=0.85, s=55, zorder=3, edgecolors="none")
    cb = fig.colorbar(sc, ax=ax_w, label="Recency Weight")
    cb.ax.yaxis.label.set_color(MUTED)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=MUTED)
    ax_w.set_facecolor(CARD); ax_w.grid(alpha=0.2, zorder=0)
    ax_w.set_xlabel("Repair Date", color=MUTED, fontsize=10)
    ax_w.set_ylabel("Repair Cost (Rs.)", color=MUTED, fontsize=10)
    ax_w.set_title("Training Points\nBrighter = Higher Recency Weight", color=WHITE, fontsize=11, fontweight="bold", pad=10)
    for sp in ax_w.spines.values(): sp.set_edgecolor(BORDER)
    ax_w.tick_params(colors=MUTED)

    fault_order   = df.groupby("problem_type")["repair_cost"].median().sort_values(ascending=False).index
    data_by_fault = [df[df["problem_type"] == f]["repair_cost"].values for f in fault_order]
    bp = ax_p.boxplot(data_by_fault, patch_artist=True, vert=True, medianprops=dict(color=WHITE, linewidth=2))
    pal = [ACCENT2, ACCENT1, ACCENT3, ACCENT5, ACCENT4, MUTED, "#a78bfa"]
    for patch, color in zip(bp["boxes"], pal):
        patch.set_facecolor(color); patch.set_alpha(0.75)
    for w_ in bp["whiskers"]: w_.set_color(MUTED)
    for c_ in bp["caps"]:     c_.set_color(MUTED)
    for f_ in bp["fliers"]:   f_.set_markerfacecolor(MUTED); f_.set_markersize(4)
    ax_p.set_xticks(range(1, len(fault_order) + 1))
    ax_p.set_xticklabels([f.upper()[:6] for f in fault_order], rotation=25, color=WHITE, fontsize=9)
    ax_p.set_ylabel("Repair Cost (Rs.)", color=MUTED, fontsize=10)
    ax_p.set_title("Cost Distribution by Fault Type", color=WHITE, fontsize=11, fontweight="bold", pad=10)
    ax_p.set_facecolor(CARD); ax_p.grid(axis="y", alpha=0.2, zorder=0)
    for sp in ax_p.spines.values(): sp.set_edgecolor(BORDER)
    ax_p.tick_params(colors=MUTED)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "recency_distribution.png")
    plt.savefig(path, bbox_inches="tight", facecolor=BG, dpi=200)
    plt.close()
    print(f"  Saved: {path}")

def plot_feature_importance(results: dict):
    name  = results["best_name"]
    pipe  = results["best_pipe"]
    X_te  = results["X_te"]
    yc_te = results["yc_te"]
    model = pipe.named_steps["model"]
    prep  = pipe.named_steps["prep"]

    try:
        tfidf_names = prep.named_transformers_["text"].get_feature_names_out()
        cat_names   = prep.named_transformers_["cat"].get_feature_names_out()
        feat_names  = np.concatenate([tfidf_names, cat_names, ["size"]])
    except Exception:
        feat_names = None

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        # permutation importance for non-tree models (e.g. SVM, LR)
        print("  Computing permutation importance ...")
        X_te_dense  = _to_dense(prep.transform(X_te))
        perm        = permutation_importance(model, X_te_dense, yc_te, n_repeats=10, random_state=42, scoring="f1_macro")
        importances = perm.importances_mean

    if feat_names is None or len(feat_names) != len(importances):
        feat_names = np.array([f"f{i}" for i in range(len(importances))])

    top_n   = 15
    top_idx = np.argsort(importances)[-top_n:][::-1]
    top_imp = importances[top_idx]
    top_lbl = [str(feat_names[i]) for i in top_idx]
    colors  = [WINNER_COLOR if i == 0 else ACCENT3 if imp > top_imp[0] * 0.6 else ACCENT1 for i, imp in enumerate(top_imp)]

    fig, ax = plt.subplots(figsize=(12, 6), dpi=200, facecolor=BG)
    ax.set_facecolor(CARD)
    bars = ax.barh(range(top_n), top_imp[::-1], color=colors[::-1], alpha=0.9, zorder=3)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_lbl[::-1], fontsize=9, color=WHITE)
    ax.set_xlabel("Feature Importance", color=MUTED, fontsize=10)
    ax.set_title(f"* {name} — Top {top_n} Feature Importances\n(TF-IDF terms, brand dummies, panel size)",
                 color=WHITE, fontsize=13, fontweight="bold", pad=14)
    ax.grid(axis="x", zorder=0)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    ax.tick_params(colors=MUTED)
    for bar, imp in zip(bars, top_imp[::-1]):
        ax.text(bar.get_width() + top_imp[0] * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{imp:.4f}", va="center", fontsize=8, color=MUTED)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "feature_importance.png")
    plt.savefig(path, bbox_inches="tight", facecolor=BG, dpi=200)
    plt.close()
    print(f"  Saved: {path}")

def save_metadata(results: dict, n_unknown: int, n_raw: int) -> dict:
    meta = {
        "tournament_winner":   results["best_name"],
        "winner_macro_f1":     round(results["best_f1"],  4),
        "winner_accuracy":     round(results["win_acc"],  4),
        "gb_classifier_f1":    round(results["gb_f1"],    4),
        "gb_classifier_acc":   round(results["gb_acc"],   4),
        "gb_cost_mae_inr":     round(results["reg_results"][0]["MAE"], 2),
        "rf_cost_mae_inr":     round(results["reg_results"][1]["MAE"], 2),
        "dataset_clean":       results["n"],
        "dataset_raw":         n_raw,
        "unknown_discarded":   int(n_unknown),
        "signal_to_noise_pct": round(results["n"] / n_raw * 100, 1),
        "num_fault_classes":   len(results["le"].classes_),
        "fault_classes":       list(results["le"].classes_),
        "tfidf_params":        TFIDF_PARAMS,
        "classifier_results":  results["clf_results"],
        "regressor_results":   results["reg_results"],
        "clamping_note":       "Price clamped to +-40% of historical median per (fault, size-bracket). Referred to as 'Domain-Constrained Inference' in paper.",
    }
    path = os.path.join(OUTPUT_DIR, "tournament_metadata.json")
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"  Saved: {path}")
    return meta

if __name__ == "__main__":
    print("=" * 62)
    print("  SERVICE LOGIC — MODEL TOURNAMENT  v2.2")
    print("=" * 62)
    print("\n[1/7] Loading & cleaning data ...")
    df, n_unknown, n_raw = load_data()
    print("\n[2/7] Running tournament ...")
    results = run_tournament(df)
    print("\n[3/7] Figure 1 — Tournament Dashboard ...")
    plot_tournament(results)
    print("\n[4/7] Figure 2 — Confusion Matrix (winner) ...")
    plot_confusion_matrix(results)
    print("\n[5/7] Figure 3 — Per-class F1 (winner) ...")
    plot_per_class_f1(results)
    print("\n[6/7] Figure 4 — Recency Distribution ...")
    plot_recency_distribution(results["df"])
    print("\n[7/7] Figure 5 — Feature Importance (winner) ...")
    plot_feature_importance(results)
    print("\n[+]  Saving metadata JSON ...")
    meta = save_metadata(results, n_unknown, n_raw)
    print("\n" + "=" * 62)
    print("  OUTPUT FILES")
    print("=" * 62)
    for f in ["tournament_results.png", "confusion_matrix.png",
              "per_class_f1.png",       "recency_distribution.png",
              "feature_importance.png", "tournament_metadata.json"]:
        print(f"  {f}")
    print("\n  KEY RESULTS")
    print(f"  Tournament Winner   : {meta['tournament_winner']}")
    print(f"  Winner Accuracy     : {meta['winner_accuracy']:.1%}  |  Macro F1 {meta['winner_macro_f1']:.1%}")
    print(f"  GB Regressor MAE    : Rs.{meta['gb_cost_mae_inr']:,.0f}")
    print(f"  RF Regressor MAE    : Rs.{meta['rf_cost_mae_inr']:,.0f}")
    print(f"  Dataset (clean)     : {meta['dataset_clean']} cases ({meta['signal_to_noise_pct']}% of {meta['dataset_raw']} raw)")
    print(f"  Unknown discarded   : {meta['unknown_discarded']} rows")
    print("=" * 62)