
import numpy as np
from itertools import combinations, chain
from sklearn.datasets import load_iris, load_wine, load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.base import clone
import warnings
warnings.filterwarnings("ignore")


# 1. CHARGEMENT DU JEU DE DONNÉES

DATASETS = {
    "Iris":   load_iris,
    "Wine":   load_wine,
    "Digits": load_digits,
}

def load_dataset(name: str):
    """Charge et retourne (X, y, class_names)."""
    loader = DATASETS[name]
    data = loader()
    return data.data, data.target, list(data.target_names)


# 2. CLASSIFIEURS DE BASE

def build_classifiers():
    return {
        "SVM":             SVC(kernel="rbf", probability=True, random_state=42),
        "Arbre Décision":  DecisionTreeClassifier(max_depth=5, random_state=42),
        "k-NN":            KNeighborsClassifier(n_neighbors=5),
    }


# 3. MASSES DE CROYANCE

def proba_to_mass(proba: np.ndarray, alpha: float = 0.9) -> dict:
    n = len(proba)
    classes = tuple(range(n))
    omega = frozenset(classes)   # ensemble complet = ignorance totale

    # Laplace smoothing : évite les probabilités nulles qui causent K=1
    epsilon = 1e-6
    proba_smooth = np.array(proba, dtype=float) + epsilon
    proba_smooth /= proba_smooth.sum()   # re-normalise après lissage

    masses = {}
    for c, p in enumerate(proba_smooth):
        key = frozenset([c])
        masses[key] = alpha * float(p)

    masses[omega] = 1.0 - alpha   # masse résiduelle sur Ω
    return masses



# 4. RÈGLE DE COMBINATION DE DEMPSTER

def dempster_combine(mass_list: list[dict]) -> dict:
    combined = mass_list[0]

    for m2 in mass_list[1:]:
        new_combined = {}
        conflict = 0.0                            # K = conflit

        for A, mA in combined.items():
            for B, mB in m2.items():
                intersection = A & B
                product = mA * mB
                if not intersection:              # ∅ → accumule le conflit
                    conflict += product
                else:
                    new_combined[intersection] = new_combined.get(intersection, 0.0) + product

        # Normalisation — fallback si conflit total (K ≈ 1)
        normalization = 1.0 - conflict
        if normalization < 1e-10:
            # Fallback : masse uniforme sur Ω (ignorance totale)
            omega = frozenset(range(max(len(A) for A in list(combined.keys()) + list(m2.keys()))))
            combined = {omega: 1.0}
        else:
            combined = {k: v / normalization for k, v in new_combined.items()}

    return combined


def bba_to_decision(combined: dict, n_classes: int) -> int:
    pignistic = np.zeros(n_classes)
    for focal, mass in combined.items():
        for c in focal:
            pignistic[c] += mass / len(focal)
    return int(np.argmax(pignistic))


# 5. VOTE MAJORITAIRE

def majority_vote(predictions: list[int]) -> int:
    """Retourne la classe la plus votée (ties → indice le plus bas)."""
    counts = np.bincount(predictions)
    return int(np.argmax(counts))


# 6. ÉVALUATION COMPLÈTE

def evaluate(dataset_name: str, alpha: float = 0.9, n_splits: int = 5, verbose: bool = True):
 
    X, y, class_names = load_dataset(dataset_name)
    n_classes = len(class_names)

    scaler = StandardScaler()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Accumulateurs
    scores = {name: [] for name in build_classifiers()}
    scores["DS Fusion"] = []
    scores["Vote Majoritaire"] = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        X_train_s = scaler.fit_transform(X_train)
        X_test_s  = scaler.transform(X_test)

        classifiers = build_classifiers()

        # Entraînement
        for clf in classifiers.values():
            clf.fit(X_train_s, y_train)

        # Prédictions individuelles
        ind_preds = {}
        for name, clf in classifiers.items():
            preds = clf.predict(X_test_s)
            ind_preds[name] = preds
            scores[name].append(accuracy_score(y_test, preds))

        # Fusion DS + Vote Majoritaire
        ds_preds    = []
        vote_preds  = []

        for i in range(len(X_test_s)):
            # Masses de croyance de chaque classifieur
            masses = []
            for clf in classifiers.values():
                proba = clf.predict_proba(X_test_s[i:i+1])[0]
                masses.append(proba_to_mass(proba, alpha=alpha))

            # Fusion DS
            combined = dempster_combine(masses)
            ds_preds.append(bba_to_decision(combined, n_classes))

            # Vote majoritaire
            votes = [ind_preds[name][i] for name in classifiers]
            vote_preds.append(majority_vote(votes))

        scores["DS Fusion"].append(accuracy_score(y_test, ds_preds))
        scores["Vote Majoritaire"].append(accuracy_score(y_test, vote_preds))

    mean_scores = {k: np.mean(v) for k, v in scores.items()}
    std_scores  = {k: np.std(v)  for k, v in scores.items()}

    if verbose:
        print(f"\n{'═'*58}")
        print(f"  Jeu de données : {dataset_name}   |   α = {alpha}   |   {n_splits}-fold CV")
        print(f"{'═'*58}")
        print(f"  {'Méthode':<22}  {'Précision moy.':<16}  {'Écart-type'}")
        print(f"  {'-'*52}")
        for name in list(build_classifiers().keys()) + ["Vote Majoritaire", "DS Fusion"]:
            bar = "◀ MEILLEUR" if name == max(mean_scores, key=mean_scores.get) else ""
            print(f"  {name:<22}  {mean_scores[name]:.4f}          ±{std_scores[name]:.4f}  {bar}")
        print(f"{'═'*58}\n")

    return mean_scores, std_scores


# ─────────────────────────────────────────────
# 7. DÉMONSTRATION SUR UN EXEMPLE UNIQUE
# ─────────────────────────────────────────────

def demo_single_example(dataset_name: str = "Iris", alpha: float = 0.9):
    X, y, class_names = load_dataset(dataset_name)
    n_classes = len(class_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    classifiers = build_classifiers()
    for clf in classifiers.values():
        clf.fit(X_train_s, y_train)

    idx = 0   # premier exemple de test
    x = X_test_s[idx:idx+1]
    true_label = y_test[idx]

    print(f"\n{'─'*58}")
    print(f"  DÉMONSTRATION — {dataset_name}  |  Vrai label : {class_names[true_label]}")
    print(f"{'─'*58}")

    masses = []
    votes  = []
    for name, clf in classifiers.items():
        proba = clf.predict_proba(x)[0]
        pred  = int(clf.predict(x)[0])
        votes.append(pred)
        m = proba_to_mass(proba, alpha=alpha)
        masses.append(m)

        print(f"\n  [{name}]  Prédit : {class_names[pred]}")
        print(f"    Probabilités : { {class_names[c]: f'{p:.3f}' for c,p in enumerate(proba)} }")
        print(f"    Masses DS    :")
        for focal, mass in sorted(m.items(), key=lambda x: -x[1]):
            label = (
                "Ω (ignorance)" if len(focal) == n_classes
                else "{" + ", ".join(class_names[c] for c in sorted(focal)) + "}"
            )
            print(f"      m({label}) = {mass:.4f}")

    combined = dempster_combine(masses)
    ds_decision = bba_to_decision(combined, n_classes)
    mv_decision = majority_vote(votes)

    print(f"\n  MASSES COMBINÉES (Dempster) :")
    for focal, mass in sorted(combined.items(), key=lambda x: -x[1]):
        label = (
            "Ω (ignorance)" if len(focal) == n_classes
            else "{" + ", ".join(class_names[c] for c in sorted(focal)) + "}"
        )
        print(f"    m({label}) = {mass:.4f}")

    print(f"\n  ➤ Décision DS          : {class_names[ds_decision]}")
    print(f"  ➤ Vote Majoritaire      : {class_names[mv_decision]}")
    print(f"  ➤ Vérité terrain        : {class_names[true_label]}")
    print(f"{'─'*58}\n")


# 8. ANALYSE DE SENSIBILITÉ (alpha)

def alpha_sensitivity(dataset_name: str = "Iris"):
    """Mesure la précision DS en fonction du facteur d'affaiblissement α."""
    print(f"\n  Sensibilité à α — {dataset_name}")
    print(f"  {'α':<8}  {'DS Fusion':>12}  {'Vote Maj.':>12}")
    print(f"  {'-'*36}")
    for alpha in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]:
        ms, _ = evaluate(dataset_name, alpha=alpha, verbose=False)
        print(f"  {alpha:<8.2f}  {ms['DS Fusion']:>12.4f}  {ms['Vote Majoritaire']:>12.4f}")
    print()


# 9. POINT D'ENTRÉE

if __name__ == "__main__":
    # ── Démonstration pas-à-pas ──
    demo_single_example("Iris", alpha=0.9)

    # ── Évaluation sur les trois jeux de données ──
    for ds in ["Iris", "Wine", "Digits"]:
        evaluate(ds, alpha=0.9, n_splits=5)

    # ── Sensibilité au facteur d'affaiblissement ──
    alpha_sensitivity("Iris")
    alpha_sensitivity("Wine")