# LMS with recommender systems

Produced by Haitam Zerrif.

A French-language Learning Management System built with **FastAPI**,
**React** and **MinIO**, with a family of interchangeable recommender
systems (content-based, collaborative, rule-based and hybrid).

> The user interface is entirely in French. Code, API, database and
> technical documentation are in English.

## Tester le projet (guide pas à pas)

Tout le contenu est dans le dépôt : une seule commande recrée sur votre
machine les cours, les vidéos, les PDF et les apprenants fictifs, puis vous
demande de créer **votre propre compte administrateur**.

### 1. Prérequis (une seule fois)

Windows 11 avec WSL 2 (Ubuntu) et Docker Desktop. Ouvrez Docker Desktop, puis
*Settings → Resources → WSL integration* et activez Ubuntu. Dans le terminal
**Ubuntu** :

```sh
sudo apt update && sudo apt install -y git make curl
curl -LsSf https://astral.sh/uv/install.sh | sh
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
exec $SHELL
nvm install --lts
```

Explications détaillées : [docs/setup-wsl.md](docs/setup-wsl.md).

### 2. Installer le projet

```sh
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/hittakumi86/lms-recommender.git
cd lms-recommender
make demo
```

La première fois, comptez quelques minutes (téléchargement des images Docker
et des dépendances). À la fin, saisissez votre e-mail (ou Entrée pour garder
`admin@example.com`) et un mot de passe d'au moins 10 caractères avec une
lettre et un chiffre.

### 3. Lancer et se connecter

```sh
make start          # API + application ; Ctrl+C pour arrêter
```

Ouvrez <http://localhost:5173> et connectez-vous avec le compte que vous venez
de créer.

### 4. Ce que vous trouverez

| Contenu | Détail | Où le voir |
|---|---|---|
| 22 cours publiés (et 1 brouillon) | 14 cours en texte, 8 cours avec vidéos et PDF | *Catalogue* et *Studio* |
| 16 vidéos | 2 par cours, stockées dans MinIO | les 8 cours avec vidéos |
| 8 PDF | une fiche de révision par cours | dernière leçon de ces cours |
| 40 apprenants fictifs | inscriptions, cours terminés, favoris | *Administration → Gérer les utilisateurs* |
| 24 algorithmes de recommandation | basés sur le contenu, collaboratifs, règles, hybrides | *Administration → Algorithmes de recommandation* |

Les apprenants fictifs servent à faire fonctionner le filtrage collaboratif :
leurs choix sont inventés et personne ne connaît leur mot de passe.

Facultatif, pour les 3 algorithmes à base d'*embeddings* (environ 670 Mo à
télécharger) : `make install-semantic`, relancez `make start`, puis cliquez sur
*Préparer le modèle* dans le laboratoire.

### 5. Ensuite

| Besoin | Commande ou solution |
|---|---|
| Relancer un autre jour | ouvrir Docker Desktop, puis `make start` |
| Arrêter les services | `make down` (les données sont conservées) |
| Tout effacer et recommencer | `make reset-data`, puis `make demo` |
| Mot de passe oublié | « Mot de passe oublié » : l'e-mail arrive dans <http://localhost:8025> |
| `port is already allocated` sur 5432 | dans `.env`, mettre `POSTGRES_PORT=5433`, puis `make demo` |

## Repository layout

```
.
├── backend/        FastAPI application (uv project)                 [step 1]
│   └── app/recommenders/   recommendation algorithms     [steps 9-10]
├── frontend/       React + TypeScript + Vite application            [step 5]
├── scripts/        developer utilities (environment check, storage check)
├── demo/           demonstration courses, videos and PDF sheets
├── docs/           developer guides
├── report/         LaTeX technical report (one standalone file per part)
├── compose.yaml    local infrastructure: PostgreSQL, MinIO, Mailpit
└── Makefile        short aliases for common commands
```

## Quick start (development)

Prerequisites: Windows 11 with WSL 2 (Ubuntu), Docker Desktop with WSL
integration, `uv`, Node.js 22+. See **[docs/setup-wsl.md](docs/setup-wsl.md)**.

```sh
cp .env.example .env     # edit the secrets
make doctor              # verify the environment
make up                  # start PostgreSQL, MinIO, Mailpit
make storage-check       # guided end-to-end MinIO test (backend's key)
make install             # Python dependencies (uv sync)
make migrate             # create/upgrade the database schema
make admin               # create the first administrator (ADMIN_EMAIL)
make seed                # optional: French demonstration catalogue
make demo-content        # optional: + videos, PDFs and fictitious learners
make api                 # API on http://localhost:8000/api/docs
make web-install         # frontend dependencies (npm ci), once
make web                 # in a second terminal: http://localhost:5173
```

New to React? Read **[docs/react-primer.md](docs/react-primer.md)**.

Who sees what: learners use the catalogue and *Mes cours*; instructors also
get **Studio** (`/studio`) to write courses, upload videos and PDFs, build
quizzes and read their course statistics; administrators also get
**Administration** (`/admin`) for the platform dashboard, accounts and
course ownership. To try the studio, promote an account in
*Administration → Gérer les utilisateurs*.

Recommendations: learners see *Recommandé pour vous* on their home page and
*Cours similaires* on each course page. Administrators study the 24
algorithms in **Administration → Algorithmes de recommandation**: read how
each works and its source code, run it on a made-up learner, and choose the
one learners get. `make seed` loads 14 published demo courses.

The three sentence-embedding algorithms need an optional install (PyTorch
CPU + Sentence Transformers, about 200 MB, then a 470 MB model downloaded
on first preparation):

```sh
make install-semantic    # then restart the API (make api)
```

and then *Préparer le modèle* in the lab. Without it they fall back to
popularity and say why.

Upgrading an existing checkout from step 3 or earlier? Run
`uv run scripts/upgrade_env_step4.py` once: it moves MinIO's root
credentials to `MINIO_ROOT_*` and creates the backend's own key.

| Service        | URL                     |
|----------------|-------------------------|
| MinIO console  | http://localhost:9001   |
| Mailpit inbox  | http://localhost:8025   |
| Application    | http://localhost:5173   |
| API docs       | http://localhost:8000/api/docs |
| PostgreSQL     | `localhost:5432`        |

## Roadmap

| Step | Content | Status |
|---|---|---|
| 0 | Environment, infrastructure, MinIO basics | done |
| 1 | Backend foundations | done |
| 2 | Accounts and security | done |
| 3 | Learning domain (courses, modules, lessons, enrolment) | done |
| 4 | MinIO integration (presigned upload/download) | done |
| 5 | React foundations | done |
| 6 | Learner interface (catalogue, courses, lesson reader, progress) | done |
| 7 | Tracking and analytics (instrumented player, resume, favourites, feedback) | done |
| 8 | Studio and administration (authoring, quizzes, accounts, dashboards) | done |
| 9 | Recommender systems I (baselines, content-based) | done |
| 10 | Recommender systems II (collaborative, rules, hybrids) | done |
