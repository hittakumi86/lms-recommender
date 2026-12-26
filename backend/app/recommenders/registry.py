"""Every algorithm, with what the lab shows about it.

The texts are for learners of recommender systems, in French: what the
method does, its steps, its formula, its limits. ``sources`` lists the files
the lab may display, in reading order; only files named here can be read,
never a path sent by a client.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import parameters as p
from .base import Algorithm
from .best_rated import BestRated
from .bm25 import BM25
from .co_enrolment import CoEnrolment
from .embeddings import Embeddings
from .embeddings_mmr import EmbeddingsMMR
from .hybrid_content_mmr import HybridContentMMR
from .hybrids import (
    AdaptiveHybrid,
    CascadeHybrid,
    MixedHybrid,
    RRFHybrid,
    SwitchingHybrid,
    WeightedHybrid,
)
from .item_knn import ItemKNN
from .jaccard import Jaccard
from .lsa import LSA
from .newest import Newest
from .popular import Popular
from .random_baseline import RandomBaseline
from .rules import LevelRules, Progression
from .tfidf import Tfidf
from .tfidf_mmr import TfidfMMR
from .trending import Trending
from .user_knn import UserKNN

FamilyId = Literal["baselines", "content", "collaborative", "rules", "hybrid"]


@dataclass(frozen=True, slots=True)
class Family:
    id: FamilyId
    name: str
    description: str


FAMILIES: tuple[Family, ...] = (
    Family(
        "baselines",
        "Méthodes de référence",
        "Des méthodes simples, peu ou pas personnalisées : le niveau que toute méthode "
        "plus élaborée doit dépasser, et le repli quand on ne sait rien de l’apprenant.",
    ),
    Family(
        "content",
        "Basées sur le contenu",
        "Comparer ce que l’on sait de l’apprenant (intérêts, cours suivis) au texte des cours.",
    ),
    Family(
        "collaborative",
        "Filtrage collaboratif",
        "Apprendre des choix des autres apprenants : voisinage entre apprenants ou entre cours.",
    ),
    Family(
        "rules",
        "Règles pédagogiques",
        "Filtrer et ordonner selon le niveau, les prérequis et la progression.",
    ),
    Family(
        "hybrid",
        "Hybrides",
        "Combiner le contenu, les choix des autres apprenants et la popularité.",
    ),
)

_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Spec:
    id: str
    name: str
    family: FamilyId
    summary: str
    steps: tuple[str, ...]
    formula: str
    limitations: tuple[str, ...]
    algorithm: Algorithm
    parameters: Mapping[str, p.Parameter] = field(default_factory=dict)
    sources: tuple[str, ...] = ()
    #: Needs the optional sentence-embedding model.
    semantic: bool = False
    #: Personalised: uses the learner's profile.
    personalised: bool = True
    #: Also in the original project (kept for comparison).
    original: bool = False
    version: str = "1.0"

    def read_sources(self) -> list[tuple[str, str]]:
        return [(f"app/recommenders/{name}", (_ROOT / name).read_text()) for name in self.sources]


_VECTOR_SOURCES = ("vectors.py", "base.py")
_CF_ENGINE = p.choice(
    "Moteur collaboratif",
    "Implicite : cours suivis par les mêmes apprenants. Les KNN prédisent une note.",
    "implicit",
    {"implicit": "Implicite (co-inscriptions)", "item_knn": "Item-KNN", "user_knn": "User-KNN"},
)

_POPULARITY_WEIGHT = p.number(
    "Poids de la popularité", "Part réservée à la popularité.", 0.1, 0.0, 1.0
)

_HYBRID_SOURCES = ("hybrids.py", "engines.py", "fusion.py")

_LEARNER_LEVEL = p.choice(
    "Niveau de l’apprenant",
    "Celui du compte par défaut ; dans le laboratoire, choisissez-en un pour essayer.",
    "profile",
    {
        "profile": "Celui du profil",
        "beginner": "Débutant",
        "intermediate": "Intermédiaire",
        "advanced": "Avancé",
    },
)

#: Shared by the neighbourhood methods; defaults are those of the course script.
_NEIGHBOURHOOD = {
    "k": p.integer("Voisins k", "Nombre de voisins retenus au plus.", 3, 1, 50),
    "min_support": p.integer(
        "Support minimum", "Nombre de cours (ou d’apprenants) en commun exigé.", 2, 1, 20
    ),
    "shrinkage": p.number(
        "λ (atténuation)", "Plus λ est grand, plus un petit support est pénalisé.", 2.0, 0.0, 50.0
    ),
}

_MMR = {"lambda": p.MMR_LAMBDA, "candidate_pool": p.MMR_POOL}

SPECS: tuple[Spec, ...] = (
    # --- Baselines ---------------------------------------------------------------
    Spec(
        "popular",
        "Popularité",
        "baselines",
        "Les cours suivis par le plus grand nombre d’apprenants.",
        (
            "Compter les apprenants inscrits à chaque cours.",
            "Écarter les cours déjà suivis par l’apprenant.",
            "Trier par nombre décroissant, puis par identifiant en cas d’égalité.",
        ),
        "score(i) = nombre d’apprenants distincts inscrits à i",
        (
            "Identique pour tous : aucune personnalisation.",
            "Renforce les cours déjà populaires ; un nouveau cours n’apparaît jamais.",
        ),
        Popular(),
        sources=("popular.py", "base.py"),
        personalised=False,
        original=True,
    ),
    Spec(
        "random",
        "Aléatoire",
        "baselines",
        "Un tirage au hasard : le plancher de toute évaluation.",
        (
            "Mélanger les cours candidats avec un générateur initialisé par l’apprenant "
            "et la graine.",
            "Garder les K premiers.",
        ),
        "P(i dans la liste) = K / nombre de candidats",
        ("Aucune pertinence : sert uniquement de point de comparaison.",),
        RandomBaseline(),
        {"seed": p.integer("Graine", "Changer la graine change le tirage.", 0, 0, 1_000_000)},
        sources=("random_baseline.py",),
        personalised=False,
    ),
    Spec(
        "newest",
        "Nouveautés",
        "baselines",
        "Les cours publiés le plus récemment.",
        ("Trier les cours candidats par date de publication décroissante.",),
        "score(i) = 1 / (1 + jours depuis la publication)",
        ("Non personnalisé ; un cours ancien et excellent n’apparaît jamais.",),
        Newest(),
        sources=("newest.py",),
        personalised=False,
    ),
    Spec(
        "trending",
        "Tendances",
        "baselines",
        "Les cours qui attirent des apprenants en ce moment.",
        (
            "Retenir les inscriptions de la fenêtre récente.",
            "Pondérer chacune par 0,5^(âge / demi-vie) : une inscription d’hier compte "
            "plus qu’une du mois dernier.",
            "Trier par somme décroissante.",
        ),
        "score(i) = Σ_{inscriptions récentes} 0,5^(âge / demi-vie)",
        (
            "Non personnalisé.",
            "Sensible aux effets de mode et aux inscriptions groupées d’une même classe.",
        ),
        Trending(),
        {
            "window_days": p.integer(
                "Fenêtre (jours)", "Seules les inscriptions de cette période comptent.", 30, 1, 365
            ),
            "half_life_days": p.number(
                "Demi-vie (jours)",
                "Âge auquel une inscription ne compte plus que pour moitié.",
                7.0,
                0.5,
                180.0,
            ),
        },
        sources=("trending.py",),
        personalised=False,
    ),
    Spec(
        "best_rated",
        "Mieux notés",
        "baselines",
        "Les cours dont les leçons sont jugées utiles, avec une moyenne bayésienne.",
        (
            "Compter les réponses « utile » et « pas utile » aux leçons de chaque cours.",
            "Calculer la proportion globale r d’avis utiles.",
            "Rapprocher le taux de chaque cours de r, d’autant plus qu’il a peu d’avis.",
        ),
        "score(i) = (u_i + m·r) / (u_i + n_i + m)",
        (
            "Non personnalisé.",
            "Les apprenants qui répondent ne sont pas forcément représentatifs.",
        ),
        BestRated(),
        {
            "prior_weight": p.number(
                "Poids a priori m",
                "Nombre d’avis imaginaires au taux global ajoutés à chaque cours.",
                5.0,
                0.0,
                100.0,
            )
        },
        sources=("best_rated.py",),
        personalised=False,
    ),
    Spec(
        "jaccard",
        "Mots en commun (Jaccard)",
        "baselines",
        "La part de mots partagés entre le profil et le cours, sans pondération.",
        (
            "Former l’ensemble des mots du profil (intérêts, titres et mots-clés des cours "
            "suivis) et celui de chaque cours.",
            "Diviser le nombre de mots communs par le nombre de mots distincts.",
        ),
        "J(A, B) = |A ∩ B| / |A ∪ B|",
        (
            "Tous les mots pèsent autant ; une description longue dilue le score.",
            "Ni synonymes ni variantes : « réseau » et « réseaux » diffèrent.",
        ),
        Jaccard(),
        {"profile_source": p.PROFILE_SOURCE},
        sources=("jaccard.py", "text.py"),
        original=True,
    ),
    # --- Content-based ---------------------------------------------------------------
    Spec(
        "tfidf",
        "TF-IDF + cosinus",
        "content",
        "La référence lexicale : les mots distinctifs pèsent plus que les mots courants.",
        (
            "Construire un texte par cours : titre (deux fois), thème, mots-clés, résumé, "
            "description, titres des modules et des leçons.",
            "Apprendre TF-IDF sur le catalogue : mots et paires de mots, 1 + log(tf), "
            "normalisation L2.",
            "Former le vecteur du profil : somme des intérêts et des cours suivis pondérés.",
            "Trier par similarité cosinus, puis par identifiant.",
        ),
        "score(u, i) = cos(TF-IDF(i), Σ v(intérêt) + Σ w_h · TF-IDF(h))",
        (
            "Aucun synonyme : « IA » et « intelligence artificielle » n’ont rien en commun.",
            "Profil vide ou sans mot du catalogue : repli sur la popularité.",
        ),
        Tfidf(),
        {"profile_source": p.PROFILE_SOURCE},
        sources=("tfidf.py", "lexical.py", *_VECTOR_SOURCES, "text.py"),
        original=True,
    ),
    Spec(
        "tfidf_mmr",
        "TF-IDF + MMR",
        "content",
        "La pertinence TF-IDF, diversifiée pour éviter les doublons.",
        (
            "Calculer la pertinence TF-IDF.",
            "Retenir les meilleurs candidats.",
            "Choisir un à un le cours qui équilibre pertinence et différence avec les cours "
            "déjà choisis.",
        ),
        "MMR(i) = λ · pertinence(i) − (1 − λ) · max_{j choisi} cos(i, j)",
        (
            "Un réordonnancement : la pertinence reste celle de TF-IDF.",
            "Plus de diversité peut signifier un peu moins de pertinence.",
        ),
        TfidfMMR(),
        {"profile_source": p.PROFILE_SOURCE, **_MMR},
        sources=("tfidf_mmr.py", "mmr.py", "tfidf.py", *_VECTOR_SOURCES),
        original=True,
    ),
    Spec(
        "bm25",
        "BM25",
        "content",
        "La fonction de classement des moteurs de recherche : saturation des répétitions "
        "et normalisation par la longueur.",
        (
            "Compter les mots de chaque cours.",
            "Chaque intérêt est une requête ; chaque cours suivi en fournit une (titre, thème, "
            "mots-clés).",
            "Additionner les scores BM25 des requêtes, pondérés comme pour TF-IDF.",
            "Diviser par le meilleur score : le premier cours vaut 1.",
        ),
        "BM25(q, d) = Σ idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/moy))",
        (
            "Comme TF-IDF, ignore les synonymes.",
            "Les scores ne sont comparables qu’au sein d’une même liste.",
        ),
        BM25(),
        {
            "profile_source": p.PROFILE_SOURCE,
            "k1": p.number(
                "k1 (saturation)",
                "Plus k1 est grand, plus les répétitions d’un mot continuent de compter.",
                1.2,
                0.0,
                3.0,
            ),
            "b": p.number(
                "b (longueur)",
                "1 pénalise pleinement les cours longs ; 0 ignore la longueur.",
                0.75,
                0.0,
                1.0,
            ),
        },
        sources=("bm25.py", *_VECTOR_SOURCES, "text.py"),
    ),
    Spec(
        "lsa",
        "LSA (thèmes latents)",
        "content",
        "Des thèmes appris du catalogue par décomposition de la matrice TF-IDF : des mots "
        "voisins se rejoignent sans modèle téléchargé.",
        (
            "Calculer la matrice TF-IDF cours × mots.",
            "La factoriser par SVD tronquée en k dimensions latentes.",
            "Projeter le profil dans le même espace.",
            "Trier par cosinus.",
        ),
        "X ≈ U_k Σ_k V_kᵀ ; score(u, i) = cos(U_k Σ_k [i], projection(profil))",
        (
            "Les thèmes ne valent que ce que vaut le catalogue : grossiers s’il est petit.",
            "Les dimensions n’ont pas de nom lisible.",
        ),
        LSA(),
        {
            "profile_source": p.PROFILE_SOURCE,
            "components": p.integer(
                "Dimensions k",
                "Nombre de thèmes latents (au plus le nombre de cours moins un).",
                50,
                2,
                300,
            ),
        },
        sources=("lsa.py", "lexical.py", *_VECTOR_SOURCES),
    ),
    Spec(
        "embeddings",
        "Embeddings de phrases + cosinus",
        "content",
        "Rapprocher les cours par le sens, même sans mot commun.",
        (
            "Préparer le modèle multilingue Sentence Transformers sur le serveur.",
            "Encoder le texte de chaque cours (mis en cache).",
            "Encoder chaque intérêt ; ajouter les cours suivis pondérés.",
            "Trier par cosinus entre vecteurs normalisés.",
        ),
        "score(u, i) = cos(e(i), Σ e(intérêt) + Σ w_h · e(h))",
        (
            "Modèle à installer et à préparer ; plus lent que TF-IDF.",
            "Le modèle ne lit que les premières centaines de mots de chaque cours.",
        ),
        Embeddings(),
        {"profile_source": p.PROFILE_SOURCE},
        sources=("embeddings.py", "semantic.py", *_VECTOR_SOURCES),
        semantic=True,
        original=True,
    ),
    Spec(
        "embeddings_mmr",
        "Embeddings + MMR",
        "content",
        "Proximité de sens et diversité.",
        (
            "Calculer la pertinence sémantique.",
            "Appliquer MMR avec la similarité sémantique entre cours.",
        ),
        "MMR(i) = λ · cos(e(i), profil) − (1 − λ) · max_{j choisi} cos(e(i), e(j))",
        (
            "Mêmes limites que les embeddings.",
            "Une diversité de sens n’est pas une progression pédagogique.",
        ),
        EmbeddingsMMR(),
        {"profile_source": p.PROFILE_SOURCE, **_MMR},
        sources=("embeddings_mmr.py", "mmr.py", "embeddings.py", *_VECTOR_SOURCES),
        semantic=True,
        original=True,
    ),
    Spec(
        "hybrid_content_mmr",
        "TF-IDF + embeddings + MMR",
        "content",
        "Mots exacts et sens combinés, puis diversifiés.",
        (
            "Calculer les pertinences lexicale et sémantique.",
            "Les mélanger avec le poids α, ainsi que les similarités entre cours.",
            "Appliquer MMR.",
        ),
        "pertinence = α · TF-IDF + (1 − α) · embeddings ; puis MMR",
        (
            "Reste basé sur le contenu : aucun signal des autres apprenants.",
            "Les cosinus des deux espaces n’ont pas la même échelle ; α se règle par évaluation.",
        ),
        HybridContentMMR(),
        {
            "profile_source": p.PROFILE_SOURCE,
            **_MMR,
            "alpha": p.number(
                "α (part lexicale)", "1 : TF-IDF seul ; 0 : embeddings seuls.", 0.5, 0.0, 1.0
            ),
        },
        sources=("hybrid_content_mmr.py", "tfidf.py", "embeddings.py", "mmr.py", "vectors.py"),
        semantic=True,
        original=True,
    ),
    # --- Collaborative filtering (course, chapter 4) ----------------------------------
    Spec(
        "user_knn",
        "User-KNN (apprenants voisins)",
        "collaborative",
        "Prédire une note à partir des apprenants qui notent comme vous.",
        (
            "Déduire une note de 1 à 5 par apprenant et par cours (suivi, terminé, favori, "
            "avis « Utile ? »).",
            "Comparer l’apprenant aux autres sur leurs cours communs (Pearson ou cosinus).",
            "Atténuer les similarités peu soutenues et garder les poids positifs.",
            "Prédire avec les k voisins les plus proches qui ont noté le cours.",
        ),
        "r̂(u,i) = μ_u + Σ s̃(u,v)·(r_vi − μ_v) / Σ s̃(u,v) ; s̃ = n/(n+λ)·s",
        (
            "Démarrage à froid : rien sans historique.",
            "Pearson est indéfini quand toutes les notes communes sont égales.",
        ),
        UserKNN(),
        {
            "similarity": p.choice(
                "Similarité",
                "Pearson centre les notes sur les cours communs.",
                "pearson",
                {"pearson": "Pearson", "cosine": "Cosinus"},
            ),
            **_NEIGHBOURHOOD,
        },
        sources=("user_knn.py", "neighbourhood.py", "ratings.py"),
    ),
    Spec(
        "item_knn",
        "Item-KNN (cours voisins)",
        "collaborative",
        "Des cours notés de la même façon par les apprenants que ceux que vous avez appréciés.",
        (
            "Centrer les notes de chaque apprenant sur sa moyenne.",
            "Calculer le cosinus entre deux cours sur les apprenants qui ont noté les deux.",
            "Atténuer selon le support et garder les k cours de l’historique les plus proches.",
            "Prédire la note à partir de vos écarts à votre moyenne.",
        ),
        "r̂(u,i) = μ_u + Σ s̃(i,j)·(r_uj − μ_u) / Σ s̃(i,j)",
        (
            "Un nouveau cours sans notes n’est jamais recommandé.",
            "Avec un seul voisin, son poids s’annule : la prédiction est fragile.",
        ),
        ItemKNN(),
        {
            "similarity": p.choice(
                "Similarité",
                "Le cosinus ajusté retire la moyenne de chaque apprenant.",
                "adjusted_cosine",
                {"adjusted_cosine": "Cosinus ajusté", "cosine": "Cosinus"},
            ),
            **_NEIGHBOURHOOD,
        },
        sources=("item_knn.py", "neighbourhood.py", "ratings.py"),
    ),
    Spec(
        "co_enrolment",
        "Cours suivis ensemble (implicite)",
        "collaborative",
        "Les cours que suivent les mêmes apprenants, sans aucune note.",
        (
            "Former pour chaque cours l’ensemble de ses apprenants.",
            "Comparer ces ensembles (Jaccard ou cosinus binaire).",
            "Additionner les similarités avec les cours de votre historique.",
        ),
        "J(i,j) = |U_i ∩ U_j| / |U_i ∪ U_j|",
        (
            "Favorise les cours populaires, surtout avec le cosinus binaire.",
            "Une co-inscription n’est ni une satisfaction ni une causalité.",
        ),
        CoEnrolment(),
        {
            "similarity": p.choice(
                "Similarité",
                "Jaccard rapporte le nombre commun à l’union des apprenants.",
                "jaccard",
                {"jaccard": "Jaccard", "cosine": "Cosinus binaire"},
            ),
            **_NEIGHBOURHOOD,
        },
        sources=("co_enrolment.py", "neighbourhood.py"),
    ),
    # --- Hybrids (course, chapter 7) --------------------------------------------------
    Spec(
        "hybrid_weighted",
        "Pondéré (contenu + collaboratif)",
        "hybrid",
        "Une moyenne pondérée des scores du contenu, du collaboratif et de la popularité.",
        (
            "Calculer un score par source pour chaque cours candidat.",
            "Normaliser chaque source entre 0 et 1 (min-max).",
            "Faire la moyenne pondérée des seules sources qui ont un score.",
        ),
        "S = Σ a_m·w_m·s̃_m / Σ a_m·w_m",
        (
            "Les poids se règlent sur des données de validation.",
            "Un score normalisé n’est pas une probabilité.",
        ),
        WeightedHybrid(),
        {
            "alpha": p.number(
                "α (part collaborative)", "0 : contenu seul ; 1 : collaboratif seul.", 0.5, 0.0, 1.0
            ),
            "popularity_weight": _POPULARITY_WEIGHT,
            "cf_engine": _CF_ENGINE,
        },
        sources=_HYBRID_SOURCES,
    ),
    Spec(
        "hybrid_adaptive",
        "Adaptatif (selon l’historique)",
        "hybrid",
        "Plus l’historique est long, plus le collaboratif compte.",
        (
            "Compter les cours de l’historique, n.",
            "Calculer g(n) = n / (n + τ).",
            "Répartir le poids entre contenu (1 − g) et collaboratif (g).",
        ),
        "g(n) = n/(n+τ) ; w_CF = 0,9·g ; w_contenu = 0,9·(1−g) ; w_pop = 0,1",
        ("τ est un choix à valider.", "Le nombre de cours ne dit pas leur diversité."),
        AdaptiveHybrid(),
        {
            "tau": p.number(
                "τ", "Historique pour lequel les deux sources pèsent autant.", 5.0, 0.1, 50.0
            ),
            "popularity_weight": _POPULARITY_WEIGHT,
            "cf_engine": _CF_ENGINE,
        },
        sources=_HYBRID_SOURCES,
    ),
    Spec(
        "hybrid_switching",
        "Commutation (switching)",
        "hybrid",
        "Le contenu pour un historique court, le collaboratif ensuite.",
        (
            "Compter les cours de l’historique.",
            "Sous le seuil, classer par le contenu ; sinon par le collaboratif.",
            "Remplacer un score manquant par la popularité.",
        ),
        "moteur = contenu si n < seuil, sinon collaboratif",
        ("La liste peut changer brusquement au passage du seuil.",),
        SwitchingHybrid(),
        {
            "threshold": p.integer(
                "Seuil", "Cours nécessaires pour passer au collaboratif.", 5, 1, 50
            ),
            "cf_engine": _CF_ENGINE,
        },
        sources=_HYBRID_SOURCES,
    ),
    Spec(
        "hybrid_cascade",
        "Cascade (contenu puis collaboratif)",
        "hybrid",
        "Le contenu retient des candidats, le collaboratif les reclasse.",
        (
            "Retenir les N meilleurs cours selon le contenu.",
            "Les reclasser par le score collaboratif.",
            "Garder après eux, dans l’ordre du contenu, ceux sans score collaboratif.",
        ),
        "ordre = tri_CF(top_N(contenu))",
        ("Un cours écarté à la première étape ne peut pas revenir.",),
        CascadeHybrid(),
        {
            "candidate_pool": p.integer("Candidats N", "Cours retenus par le contenu.", 10, 1, 200),
            "cf_engine": _CF_ENGINE,
        },
        sources=_HYBRID_SOURCES,
    ),
    Spec(
        "hybrid_rrf",
        "Fusion des rangs (RRF)",
        "hybrid",
        "Fusionner deux classements par les rangs, sans comparer les scores.",
        (
            "Établir la liste du contenu et la liste collaborative.",
            "Ajouter 1 / (k + rang) pour chaque liste qui contient le cours.",
            "Trier par cette somme.",
        ),
        "RRF(i) = Σ_m 1 / (k + r_m(i))",
        ("L’écart entre deux scores est perdu : seul le rang compte.",),
        RRFHybrid(),
        {
            "rrf_k": p.number("k", "Amortit l’avantage des premiers rangs.", 60.0, 0.0, 200.0),
            "depth": p.integer("Profondeur", "Cours pris dans chaque liste.", 5, 1, 100),
            "cf_engine": _CF_ENGINE,
        },
        sources=_HYBRID_SOURCES,
    ),
    Spec(
        "hybrid_mixed",
        "Présentation mixte",
        "hybrid",
        "Les deux listes présentées ensemble, en alternance, avec leur origine.",
        (
            "Établir la liste du contenu et la liste collaborative.",
            "Prendre alternativement un cours dans chacune, sans doublon.",
        ),
        "liste = alternance(contenu, collaboratif)",
        ("Aucun score commun : l’ordre traduit l’alternance, pas la pertinence.",),
        MixedHybrid(),
        {"cf_engine": _CF_ENGINE},
        sources=_HYBRID_SOURCES,
    ),
    # --- Pedagogical rules -----------------------------------------------------------
    Spec(
        "level_rules",
        "Niveau et prérequis",
        "rules",
        "Écarter les cours trop avancés, puis privilégier le bon niveau et vos thèmes.",
        (
            "Ouvrir un cours si le niveau précédent est terminé dans son thème, ou déclaré.",
            "Noter l’adéquation au niveau visé (1, 0,5 ou 0).",
            "Ajouter 1 si le thème est déjà suivi et 1 s’il rejoint un intérêt.",
            "À égalité, le cours le plus suivi d’abord.",
        ),
        "ouvert si L ≤ max(1, déclaré, terminé + 1) ; score = niveau + thème + intérêt",
        (
            "Sans liste de prérequis, le thème et le niveau en tiennent lieu.",
            "Des règles fixes : elles n’apprennent rien des données.",
        ),
        LevelRules(),
        {"learner_level": _LEARNER_LEVEL},
        sources=("rules.py",),
    ),
    Spec(
        "progression",
        "Progression par thème",
        "rules",
        "La suite logique des thèmes que vous avez commencés.",
        (
            "Repérer les thèmes de l’historique.",
            "Après un cours terminé, proposer le niveau suivant.",
            "Sinon, proposer un autre cours du même niveau pour consolider.",
        ),
        "suite(t) = niveau terminé(t) + 1",
        ("Rien sans historique.", "Ne fait pas découvrir de nouveaux thèmes."),
        Progression(),
        {"learner_level": _LEARNER_LEVEL},
        sources=("rules.py",),
    ),
)

REGISTRY: dict[str, Spec] = {spec.id: spec for spec in SPECS}

#: Used when nothing is configured, and for "similar courses".
DEFAULT_ALGORITHM = "tfidf"
FALLBACK_ALGORITHM = "popular"
