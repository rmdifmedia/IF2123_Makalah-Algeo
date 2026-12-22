"""Eksperimen untuk Bab IV makalah."""
import argparse
import itertools
import os
import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  

from data import load_data           
from recommender import Recommender  

# Keluarga genre: satu "selera" = satu keluarga (label genre di dataset terlalu halus)
FAMILIES = {
    "metal":      ["metal", "heavy-metal", "black-metal", "death-metal", "grindcore", "metalcore"],
    "rock":       ["rock", "alt-rock", "hard-rock", "punk-rock", "punk", "grunge", "psych-rock",
                   "rock-n-roll", "rockabilly", "emo", "j-rock"],
    "pop":        ["pop", "indie-pop", "power-pop", "synth-pop", "pop-film", "k-pop", "j-pop",
                   "cantopop", "mandopop"],
    "electronic": ["edm", "electronic", "house", "deep-house", "progressive-house", "chicago-house",
                   "techno", "detroit-techno", "minimal-techno", "trance", "dance", "club",
                   "dubstep", "drum-and-bass", "breakbeat", "electro", "hardstyle", "idm"],
    "hip-hop":    ["hip-hop", "trip-hop"],
    "folk":       ["acoustic", "folk", "singer-songwriter", "songwriter", "guitar", "bluegrass",
                   "country", "honky-tonk"],
    "classical":  ["classical", "opera", "piano"],
    "jazz-soul":  ["jazz", "blues", "soul", "funk", "r-n-b", "groove"],
    "latin":      ["latin", "latino", "salsa", "samba", "tango", "brazil", "mpb", "pagode",
                   "forro", "sertanejo", "reggaeton", "spanish"],
    "ambient":    ["ambient", "chill", "sleep", "study", "new-age"],
}
KS = [None, 2, 3, 5, 7]
KLABEL = lambda k: "tanpa PCA" if k is None else f"k={k}"   # noqa: E731
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hasil")


def family_masks(songs):
    return {f: songs["genres"].apply(lambda gs: any(g in gl for g in gs)).to_numpy()
            for f, gl in FAMILIES.items()}


def sample_user(rng, masks, fams, n_liked=30, frac_input=0.8):
    """30 lagu favorit (rata antar keluarga), 80% jadi input, 20% disembunyikan."""
    per = n_liked // len(fams)
    liked = []
    for f in fams:
        liked += list(rng.choice(np.where(masks[f])[0], per, replace=False))
    liked = np.array(list(dict.fromkeys(liked)))
    rng.shuffle(liked)
    cut = int(frac_input * len(liked))
    return liked[:cut], liked[cut:]


def union_mask(masks, fams):
    return np.any([masks[f] for f in fams], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    reps = 5 if args.quick else args.reps
    rng = np.random.default_rng(args.seed)
    os.makedirs(OUT, exist_ok=True)

    songs = load_data(verbose=False)
    masks = family_masks(songs)
    recs = {"std": Recommender(songs, standardize=True), "raw": Recommender(songs, standardize=False)}
    print(f"{len(songs)} lagu, reps={reps}")
    for f, mk in masks.items():
        print(f"  keluarga {f:<11}: {mk.sum():>6} lagu ({mk.mean() * 100:.1f}% katalog)")

    #  Eksperimen 1: metrik, standardisasi, k 
    t0 = time.time()
    users = []   # (tipe, keluarga)
    for f in FAMILIES:
        users += [("1 keluarga", (f,))] * reps
    names = list(FAMILIES)
    for nf, label in ((2, "2 keluarga"), (3, "3 keluarga")):
        combos = list(itertools.combinations(names, nf))
        for _ in range(5 * reps):
            users.append((label, tuple(combos[rng.integers(len(combos))])))

    rows = []
    for u, (utype, fams) in enumerate(users):
        inp, hidden = sample_user(rng, masks, fams)
        target = union_mask(masks, fams)
        for variant, metric, k in itertools.product(("std", "raw"), ("cosine", "euclid"), KS):
            idx, _ = recs[variant].recommend(inp, n=100, metric=metric, k=k)
            rows.append(dict(tipe=utype, keluarga="+".join(fams), variant=variant, metric=metric,
                             k=KLABEL(k), prec10=target[idx[:10]].mean(),
                             recall100=np.isin(hidden, idx).mean(), acak=target.mean()))
        if (u + 1) % 100 == 0:
            print(f"  eksperimen 1: {u + 1}/{len(users)} user  ({time.time() - t0:.0f}s)")
    df1 = pd.DataFrame(rows)
    df1.to_csv(os.path.join(OUT, "eksperimen1_semua.csv"), index=False)

    korder = [KLABEL(k) for k in KS]
    print("\n" + "=" * 72 + "\nEKSPERIMEN 1: genre precision@10 (rata-rata), makin tinggi makin baik\n" + "=" * 72)
    summary1 = {}
    for utype, g in df1.groupby("tipe"):
        piv = g.pivot_table(index=["variant", "metric"], columns="k", values="prec10", aggfunc="mean")[korder]
        piv["acak"] = g["acak"].mean()
        summary1[utype] = piv
        print(f"\nUser {utype}  ({g.groupby(['variant', 'metric']).size().iloc[0]} user)")
        print(piv.round(3).to_string())
    pd.concat(summary1, names=["tipe"]).round(4).to_csv(os.path.join(OUT, "eksperimen1_ringkasan.csv"))

    s1 = df1[(df1.tipe == "1 keluarga") & (df1.variant == "std") & (df1.k == "tanpa PCA")]
    print("\nPrecision@10 per keluarga (std, tanpa PCA):")
    per_fam = s1.pivot_table(index="keluarga", columns="metric", values="prec10", aggfunc="mean")
    per_fam["acak"] = s1.groupby("keluarga")["acak"].mean()
    print(per_fam.round(3).to_string())
    r100 = df1[(df1.variant == "std") & (df1.k == "tanpa PCA")].groupby(["tipe", "metric"])["recall100"].mean()
    print("\nRecall@100 lagu tersembunyi (std, tanpa PCA):\n" + r100.round(4).to_string())

    #  Eksperimen 2: satu taste vector vs Daily Mix 
    print("\n" + "=" * 72 + "\nEKSPERIMEN 2: 1 taste vector vs Daily Mix (user 2 dan 3 keluarga)\n" + "=" * 72)
    rec = recs["std"]
    rows2 = []
    multi = [(t, f) for t, f in users if t != "1 keluarga"]
    for utype, fams in multi:
        inp, _ = sample_user(rng, masks, fams)
        target = union_mask(masks, fams)
        idx, _ = rec.recommend(inp, n=10, metric="cosine")
        rows2.append(dict(tipe=utype, metode="1 taste vector", n_mix=1,
                          prec_union=target[idx].mean(), prec_dominan=np.nan))
        for center in ("catalog", "user"):
            mixes = rec.daily_mixes(inp, n=10, metric="cosine", min_size=2, max_mixes=4, center=center)
            if not mixes:
                continue
            pu, pd_ = [], []
            for mix in mixes:
                pu.append(target[mix["idx"]].mean())
                cnt = {f: masks[f][mix["members"]].sum() for f in fams}
                dom = max(cnt, key=cnt.get)
                pd_.append(masks[dom][mix["idx"]].mean())
            rows2.append(dict(tipe=utype, metode=f"Daily Mix (pusat={center})", n_mix=len(mixes),
                              prec_union=np.mean(pu), prec_dominan=np.mean(pd_)))
    df2 = pd.DataFrame(rows2)
    df2.to_csv(os.path.join(OUT, "eksperimen2_semua.csv"), index=False)
    s2 = df2.groupby(["tipe", "metode"]).agg(user=("n_mix", "size"), rata2_jumlah_mix=("n_mix", "mean"),
                                            prec_union=("prec_union", "mean"),
                                            prec_dominan=("prec_dominan", "mean"))
    print(s2.round(3).to_string())
    print("\nprec_union   = top-10 cocok dengan SEMUA genre user\n"
          "prec_dominan = top-10 sebuah mix cocok dengan keluarga yang dominan di mix itu")
    s2.round(4).to_csv(os.path.join(OUT, "eksperimen2_ringkasan.csv"))

    # Grafik
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, utype in zip(axes, ["1 keluarga", "2 keluarga", "3 keluarga"]):
        g = df1[df1.tipe == utype]
        for (variant, metric), gg in g.groupby(["variant", "metric"]):
            m = gg.groupby("k")["prec10"].mean()[korder]
            se = (gg.groupby("k")["prec10"].std() / np.sqrt(gg.groupby("k").size()))[korder]
            ax.errorbar(range(len(korder)), m, yerr=se, marker="o", capsize=2,
                        ls="-" if variant == "std" else "--",
                        label=f"{metric}, {'standardisasi' if variant == 'std' else 'fitur mentah'}")
        ax.axhline(g["acak"].mean(), color="gray", ls=":", label="acak")
        ax.set_xticks(range(len(korder)))
        ax.set_xticklabels(korder, rotation=20)
        ax.set_title(f"User {utype}")
        ax.set_xlabel("Ruang kemiripan")
    axes[0].set_ylabel("Genre precision@10")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "grafik1_k_metrik.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4))
    per_fam[["cosine", "euclid"]].plot.barh(ax=ax)
    ax.scatter(per_fam["acak"], range(len(per_fam)), color="k", marker="|", s=200, label="acak", zorder=3)
    ax.set_xlabel("Genre precision@10 (std, tanpa PCA)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "grafik2_per_keluarga.png"), dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, utype in zip(axes, ["2 keluarga", "3 keluarga"]):
        g = df2[df2.tipe == utype].groupby("metode")[["prec_union", "prec_dominan"]].mean()
        g.plot.bar(ax=ax, rot=15)
        ax.set_title(f"User {utype}")
        ax.set_xlabel("")
    axes[0].set_ylabel("Precision@10")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "grafik3_mix.png"), dpi=150)

    # PCA: variansi dan peta 2D
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ratio = rec.pca.explained_variance_ratio_
    ax.bar(range(1, len(ratio) + 1), ratio * 100, label="per komponen")
    ax.plot(range(1, len(ratio) + 1), np.cumsum(ratio) * 100, "o-", color="C1", label="kumulatif")
    ax.set_xlabel("Komponen utama")
    ax.set_ylabel("Variansi (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "grafik4_variansi_pca.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6, 5))
    sub = rng.choice(len(songs), 6000, replace=False)
    ax.scatter(rec.Z_[sub, 0], rec.Z_[sub, 1], s=2, color="lightgray")
    for f, c in zip(["classical", "metal", "electronic", "hip-hop"], ["C0", "C3", "C2", "C1"]):
        pts = np.where(masks[f])[0]
        pts = rng.choice(pts, min(300, len(pts)), replace=False)
        ax.scatter(rec.Z_[pts, 0], rec.Z_[pts, 1], s=4, color=c, label=f)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=4)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "grafik5_peta_pca.png"), dpi=150)

    print(f"\nSelesai dalam {time.time() - t0:.0f}s. File ada di folder: {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()