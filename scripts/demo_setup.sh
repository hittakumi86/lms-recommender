#!/usr/bin/env bash
# Prepare the whole project on a new machine:  make demo
# Services, database, courses with videos and PDFs, fictitious learners,
# then your own administrator account. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n=== %s ===\n' "$1"; }
stop() { echo "$1" >&2; exit 1; }

step "1/5 Vérification des outils"
for tool in docker uv node npm; do
  command -v "$tool" >/dev/null || stop "Outil manquant : $tool (voir « Tester le projet » dans le README)."
done
node -e 'const [a, b] = process.versions.node.split(".").map(Number); process.exit(a > 22 || (a === 22 && b >= 22) ? 0 : 1)' \
  || stop "Node.js est trop ancien (22.22 minimum) : nvm install --lts"
docker info >/dev/null 2>&1 || stop "Docker ne répond pas : ouvrez Docker Desktop et activez l'intégration WSL."
[ -f .env ] || { cp .env.example .env; echo "Fichier .env créé."; }

step "2/5 Services : PostgreSQL, MinIO, Mailpit"
make up
for _ in $(seq 60); do
  # -h: over TCP, so not the temporary server of the very first start.
  docker compose exec -T postgres pg_isready -h 127.0.0.1 -q 2>/dev/null && break
  sleep 2
done

step "3/5 Dépendances et base de données"
make install
make migrate
make web-install

step "4/5 Cours, vidéos, PDF et apprenants fictifs"
make demo-content

step "5/5 Votre compte administrateur"
default=$(grep -m1 '^ADMIN_EMAIL=' .env | cut -d= -f2- | tr -d '\r')
default=${default:-admin@example.com}
echo "Mot de passe : au moins 10 caractères, avec une lettre et un chiffre."
echo "(Rien ne s'affiche pendant la saisie.)"
for attempt in 1 2 3 4 5; do
  read -r -p "Votre e-mail [$default] : " email || email=""
  email=${email:-$default}
  (cd backend && uv run python -m app.cli create-admin --email "$email") && break
  [ "$attempt" -lt 5 ] || stop "Relancez plus tard : make demo"
done

printf '\nTout est prêt. Démarrez l’application avec :\n\n    make start\n\n'
printf 'puis ouvrez http://localhost:5173 et connectez-vous avec %s\n' "$email"
