# Stark Interaction Engine — Architecture

## Overview

Stark Interaction Engine est un framework modulaire d'expérimentation HCI (Human-Computer Interaction)
construit sur MediaPipe pour le tracking de main.  Il permet de tester et comparer plusieurs
stratégies d'interaction 3D avec les mêmes données de main, sur un renderer OpenCV (debug cube),
et éventuellement sur Blender, Unity ou Fusion 360 via des adapters.

---

## Philosophie HCI Lab

> **Le Position Mapping est le gold standard de ce projet.**
> Toute nouvelle stratégie n'est considérée comme une amélioration que si elle est
> démontrablement plus agréable, plus intuitive ou plus précise que le Position Mapping.
> La sophistication technique seule n'est pas un critère.

Cette décision est issue de sessions de test utilisateur :
le Position Mapping s'est avéré être l'interaction la plus naturelle, la plus fluide et
la plus satisfaisante — précisément parce qu'il n'impose aucune charge cognitive.

### Principe de comparaison

Avant toute nouvelle implémentation, se poser cette question :

> *"Cette interaction est-elle réellement plus agréable, plus intuitive ou plus précise
> que de simplement déplacer la main pour piloter directement la rotation ?"*

Si la réponse n'est pas clairement "oui", l'implémentation est reportée.

### Ce que ce projet N'EST PAS
- Un accumulateur de fonctionnalités
- Un benchmark de complexité algorithmique
- Une démo de ce que MediaPipe peut faire

### Ce que ce projet EST
- Un laboratoire de comparaison objective de modèles d'interaction 3D
- Un outil pour répondre à la question : *"Quelle interaction est la meilleure pour l'utilisateur ?"*
- Un framework où les stratégies sont interchangeables sans modifier le reste du système

---

## Pipeline par frame

```
Webcam
  │
  ▼
HandTracker.process_and_draw(frame, timestamp_ms)
  │ → LandmarkData (21 landmarks MediaPipe normalisés)
  │
  ▼  ← FRONTIÈRE D'ABSTRACTION MEDIAPIPE
HandPose.from_landmark_data(data, timestamp_ms)
  │ → HandPose (position, pinch_distance, pinch_active, roll_angle)
  │   Aucune dépendance MediaPipe au-delà de ce point.
  │
  ▼
InteractionEngine.update(hand_pose)
  │ → route vers la stratégie active
  │
  ▼
InteractionStrategy.update(hand_pose)
  │ → ManipulationCommand (rotation_delta ou rotation_absolute, zoom_delta, debug)
  │
  ▼
CubeState.apply(command)
  │ → accumule yaw/pitch/roll
  │
  ▼
CubeViewer.draw(frame, center, pitch, yaw, roll)
  │
  ▼
HUD overlay + cv2.imshow
```

---

## Couches

### Vision (`vision/`)
- **`hand_tracker.py`** — Wraps MediaPipe Tasks HandLandmarker.
  - Produit `LandmarkData` (21 Landmark3D normalisés).
  - Gère le cycle de vie du modèle (download, init, close).
  - **Ne connaît pas les stratégies.**

### Models (`models/`)
- **`hand_pose.py`** — `HandPose` : snapshot de main sans dépendance MediaPipe.
  - `from_landmark_data()` : factory qui consomme `LandmarkData`.
  - Seul point du code où `LandmarkData` est transformé.
- **`manipulation_command.py`** — `ManipulationCommand` : sortie unifiée de toute stratégie.
  - `rotation_delta` (additif) ou `rotation_absolute` (absolu).
  - `debug: dict` pour le HUD.

### Interaction (`interaction/`)
- **`interaction_strategy.py`** — ABC `InteractionStrategy`.
  - Interface : `name`, `reset()`, `update(hand_pose) → ManipulationCommand`.
- **`interaction_engine.py`** — `InteractionEngine`.
  - Contient la stratégie active.
  - `set_strategy()` : switch propre avec reset.
  - `update()` : délègue à la stratégie.
- **Stratégies** (voir `docs/interaction_modes.md`).

### Render (`render/`)
- **`cube_viewer.py`** — `CubeViewer` : cube wireframe OpenCV.
  - Entrée : `(pitch_deg, yaw_deg, roll_deg)`.
  - Ne connaît pas `ManipulationCommand` — le `CubeState` fait la traduction.

### Control (`control/`)
- **`camera_controller.py`** — Fusion 360 via pyautogui. **Non modifié.**
- **`cube_controller.py`** — Contrôleur cube V1. **Conservé, non utilisé par le nouveau main.**

### Gestures (`gestures/`)
- **`gesture_detector.py`** — FSM Fusion 360 + cube mode. **Non modifié.**
- **`smoothing.py`** — Filtres EMA réutilisables par les stratégies.

### Utils (`utils/`)
- **`config.py`** — Toutes les constantes paramétrables.

---

## Séparation des responsabilités

| Couche | Connaît | Ne connaît PAS |
|--------|---------|----------------|
| `HandTracker` | MediaPipe, OpenCV | Stratégies, commandes |
| `HandPose` (factory) | `LandmarkData` | Stratégies |
| `InteractionStrategy` | `HandPose`, `ManipulationCommand` | MediaPipe, OpenCV, Fusion |
| `InteractionEngine` | `InteractionStrategy` | MediaPipe, rendu |
| `CubeViewer` | OpenCV, angles | `HandPose`, `ManipulationCommand` |
| `main_debug_cube.py` | Tout assembler | (point d'entrée) |

---

## Ajouter une stratégie

1. Créer `src/interaction/ma_strategie.py`
2. Hériter de `InteractionStrategy`
3. Implémenter `name`, `reset()`, `update(hand_pose) → ManipulationCommand`
4. Ajouter dans `main_debug_cube.py` et assigner une touche

```python
class MaStrategie(InteractionStrategy):
    name = "Ma Stratégie"

    def reset(self) -> None:
        pass

    def update(self, hand_pose: HandPose) -> ManipulationCommand:
        if not hand_pose.is_detected:
            return ManipulationCommand.idle(mode_name=self.name)
        return ManipulationCommand.with_delta(
            yaw_delta=0.0,
            pitch_delta=hand_pose.y * 10.0,
            mode_name=self.name,
            debug={"custom": "valeur"},
        )
```

---

## Ajouter un adapter (Blender, Unity, etc.)

1. Créer `src/adapters/blender_adapter.py`
2. Consommer `ManipulationCommand` dans la boucle principale
3. Traduire vers l'API cible

```python
# Dans main_blender.py
cmd: ManipulationCommand = engine.update(hand_pose)
if cmd.rotation_absolute:
    blender_api.set_rotation(*cmd.rotation_absolute)
elif cmd.active:
    blender_api.rotate_by(*cmd.rotation_delta)
```

---

## Non-régression Fusion 360

Le mode Fusion 360 (`main.py`) utilise :
- `vision/hand_tracker.py` → inchangé
- `gestures/gesture_detector.py` → inchangé
- `control/camera_controller.py` → inchangé

Aucun de ces fichiers n'a été modifié par la refactorisation.
