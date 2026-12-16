# FinalRL — Bot Rocket League 1v1 (RocketSim C++ Bullet3 OpenMP + PPO 512×3)

Bot d’apprentissage par renforcement entraîné de zéro sur la physique **100 % authentique RocketSim C++ (Bullet3)** pour éliminer tout *sim-to-real gap* dans le vrai jeu Rocket League.

## Architecture
- **Simulateur vectorisé C++ OpenMP** (`finalrl_sim.cpp`) lié directement à `libRocketSim.a` (Bullet3 + `collision_meshes` officiels, 512 arènes 1v1 en parallèle à 120 Hz, `TICK_SKIP = 8`).
- **Réseaux Actor & Critic séparés** (`modele.py`) : MLP `[512, 512, 512]` + `LayerNorm` + `SiLU` (`1 216 091` paramètres, entraînement GPU BF16 Tensor Cores, inférence CPU `< 0,4 ms`).
- **Observation canonique 109D** (`env_jeu.py`, vérifiée bit-exact C++ ↔ Python/RLBot) : balle + spin, voiture, cages locales, adversaire complet, action précédente (8D), distances tactiques et les 34 boost pads.
- **Récompenses Zero-Sum + Dense anti-reward-hacking** :
  - But marqué / encaissé : `±12,0` (+`2,0` bonus vitesse de tir) · Démo : `±1,5`
  - `VelocityBallToGoal` strictement *zero-sum* (attaque + défense)
  - `StrongTouch` pondérée puissance × direction offensive × hauteur aérienne
  - Kickoff rapide + `VelocityPlayerToBall` (curriculum `100 % → 30 %`) + Boost concave `√b` (coupé au kickoff)
- **State Setters** : `45 %` kickoffs officiels, `35 %` situations aléatoires sol/air, `20 %` scénarios Attaque/Défense devant la cage.

## Résultats de la session initiale (`230 min` · `02h09 → 06h00`)
- **Progression** : `1 980 497 920` vrais agent steps Bullet3 (`Iter 30 220`, `~145 000–150 000` Agent SPS constants)
- **Transfert réel RocketSim** : `Kick` entraînement = `2,43 s` vs `KickRS` = `2,44 s` (écart `0,01 s`), tirs `69–70 km/h`, `Air% = 8,7 %`, `100 %` buts/touches (`5-0` vs Gen0)

## Installation & Lancement
```bash
# 1. Cloner et compiler RocketSim C++
git clone --depth 1 --recursive https://github.com/ZealanL/RocketSim.git third_party/RocketSim
cmake -S third_party/RocketSim -B third_party/RocketSim/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-O3 -march=native -fPIC" -DCMAKE_C_FLAGS="-O3 -march=native -fPIC"
cmake --build third_party/RocketSim/build -j

# 2. Installer les dépendances Python
pip install -r requirements.txt

# 3. Lancer l'entraînement (compile automatiquement libfinalrl_sim.so)
python entrainer.py --minutes 240 --arenas 512 --threads 12

# Reprendre depuis le dernier checkpoint exports/model.pt
python entrainer.py --minutes 240 --arenas 512 --threads 12 --reprendre
```
