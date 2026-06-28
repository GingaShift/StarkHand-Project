# Stark Interaction Engine — Modes d'Interaction

## Philosophie HCI Lab

> Le Position Mapping est le **gold standard** de ce projet.
> Toute nouvelle stratégie n'est considérée comme une amélioration que si elle est
> réellement plus agréable, plus intuitive ou plus précise que le Position Mapping.
> La sophistication technique n'est pas un critère.

Cette décision est issue d'une session de test utilisateur : le Position Mapping
s'est avéré être l'interaction la plus naturelle, la plus fluide et la plus satisfaisante.
Des stratégies plus complexes (Roll, accumulation d'état) ajoutaient de la complexité
sans améliorer l'expérience.

**Conséquence opérationnelle :** avant d'implémenter une nouvelle stratégie, la question
à se poser est systématiquement :

> *"Cette interaction est-elle plus agréable, plus intuitive ou plus précise que de simplement
> déplacer la main pour piloter directement la rotation du cube ?"*

Si la réponse n'est pas clairement "oui", l'implémentation est reportée.

---

## Mode 1 — Position Mapping ⭐ GOLD STANDARD (touche `1`)

**Fichier** : [`interaction/position_mapping_strategy.py`](../interaction/position_mapping_strategy.py)
**Statut** : ✅ Implémenté — Stratégie de référence

### Algorithme
La position (x, y) de la main en espace normalisé [0, 1] est mappée directement
à une rotation absolue du cube. Aucun geste requis.

```
yaw   = (x - 0.5) × 360°   →  range [-180°, +180°]
pitch = (y - 0.5) × 180°   →  range [-90°, +90°]
```

Émet `rotation_absolute` — le cube est repositionné à chaque frame.
La main est **toujours** en contrôle : pas de mode "on/off".

### Pourquoi ça fonctionne

| Qualité | Explication |
|---------|-------------|
| **Charge cognitive nulle** | Aucun geste à apprendre ou maintenir |
| **Feedback immédiat** | Chaque mouvement de la main produit une réponse visible |
| **Stabilité** | Le mapping est déterministe et absolu — zéro drift |
| **Confort** | On peut poser la main entre deux mouvements sans perdre l'état |
| **Découvrabilité** | N'importe quel utilisateur comprend en 2 secondes |

### Limites connues

- L'objet suit toujours la main — pas de concept de "lâcher"
- Roll toujours 0 — pas de signal de roll par position seule
- La plage de rotation est limitée à l'amplitude physique de la main

### Paramètres

| Paramètre | Valeur par défaut | Effet |
|-----------|-------------------|-------|
| `_YAW_RANGE` | 360° | Plage totale yaw pour toute la largeur du cadre |
| `_PITCH_RANGE` | 180° | Plage totale pitch pour toute la hauteur du cadre |

---

## Mode 2 — Relative Grab (touche `2`)

**Fichier** : [`interaction/relative_grab_strategy.py`](../interaction/relative_grab_strategy.py)
**Statut** : ✅ Implémenté — Reproduit V1.1

### Question HCI
> *Le fait de nécessiter un pinch pour "saisir" l'objet avant de le tourner
> est-il plus satisfaisant que de toujours contrôler directement ?*

Ce mode offre un concept de "saisie" explicite qui peut sembler plus physique,
mais introduit une étape cognitive supplémentaire (devoir pincer pour interagir).

### Algorithme
1. **Tracking** (main visible, pas de pinch) : aucune transformation.
2. **Grab start** (pinch détecté) : position (x₀, y₀) sauvegardée comme ancre.
3. **Grab move** : `delta = (x - x₀, y - y₀)` × `CUBE_SENSITIVITY`, lissé EMA.
4. **Grab end** : rotation conservée comme nouvelle base.

### Sticky Grab (hystérésis)
- Activation : `pinch_distance < PINCH_START_THRESHOLD` (0.04)
- Relâchement uniquement après `PINCH_RELEASE_FRAMES_TOLERANCE` frames (10)

### Paramètres clés
| Paramètre | Valeur | Effet |
|-----------|--------|-------|
| `CUBE_SENSITIVITY` | 180.0 | Degrés par unité normalisée |
| `CUBE_ROTATION_SMOOTHING_ALPHA` | 0.15 | Lissage EMA |
| `PINCH_RELEASE_FRAMES_TOLERANCE` | 10 | Frames de tolérance avant relâchement |

---

## Mode 3 — Virtual Trackball (touche `3`)

**Fichier** : [`interaction/virtual_trackball_strategy.py`](../interaction/virtual_trackball_strategy.py)
**Statut** : ✅ Implémenté — Première version comparative

### Question HCI
> *La projection sur sphère virtuelle procure-t-elle une sensation de rotation
> plus naturelle et plus précise que le Position Mapping direct ?*

Le trackball simule la rotation d'une boule physique. L'hypothèse est qu'il
permet des rotations "autour de l'axe Z" invisibles en Position Mapping pur.
À tester empiriquement.

### Algorithme
1. Position 2D projetée sur hémisphère virtuelle centrée à (0.5, 0.5).
2. Arc entre deux points consécutifs → axe de rotation + angle.
3. `yaw_delta = axis[0] × angle × TRACKBALL_SENSITIVITY`
4. `pitch_delta = axis[1] × angle × TRACKBALL_SENSITIVITY`
5. Émet `rotation_delta` (additif).

### Projection sur sphère
```
px = (x - 0.5) / radius
py = (y - 0.5) / radius
pz = sqrt(1 - px²-py²)  si |p2d| ≤ 1 (intérieur)
pz = 0                   si |p2d| > 1 (équateur)
```

### Paramètres clés
| Paramètre | Valeur | Effet |
|-----------|--------|-------|
| `TRACKBALL_SPHERE_RADIUS` | 0.4 | Rayon [0.25–0.6] |
| `TRACKBALL_SENSITIVITY` | 150.0 | Amplification [80–300] |

---

## Mode 4 — Arcball (touche `4`)

**Fichier** : [`interaction/arcball_strategy.py`](../interaction/arcball_strategy.py)
**Statut** : 🔲 Squelette — **non implémenté**

### Question HCI (à valider avant implémentation)
> *La rotation en espace quaternion (sans gimbal lock) offre-t-elle une expérience
> perceptiblement meilleure que le Position Mapping ou le Virtual Trackball ?*

### Algorithme planifié (quaternions)
1. Projection identique au trackball
2. `q = Quaternion(axis × cross(p_prev, p_current), angle = arccos(p_prev · p_current))`
3. Accumulation : `q_total = q × q_total`
4. Conversion Euler → `rotation_absolute`

### Différences vs VirtualTrackball
| | VirtualTrackball | Arcball |
|---|---|---|
| Espace | Euler (delta) | Quaternion (absolu) |
| Gimbal lock | Possible | Impossible |
| Composition | Approximative | Exacte |

---

## Tableau comparatif

| Critère | Position Map ⭐ | Relative Grab | Trackball | Arcball |
|---------|:--------------:|:-------------:|:---------:|:-------:|
| Charge cognitive | Nulle | Faible | Faible | Faible |
| Feedback immédiat | ✅ | ❌ | ❌ | ❌ |
| Geste requis | Aucun | Pinch | Pinch | Pinch |
| Drift possible | Non | Non | Oui | Non |
| Gimbal lock | N/A | Oui | Oui | Non |
| Implémenté | ✅ | ✅ | ✅ | 🔲 |
| Recommandé | ⭐ REF | À comparer | À comparer | À évaluer |

---

## Protocole pour une nouvelle stratégie

Avant toute implémentation, documenter :

1. **Hypothèse** : en quoi cette interaction pourrait être meilleure que le Position Mapping ?
2. **Avantages attendus** : précision, naturalité, ergonomie, cas d'usage spécifique
3. **Inconvénients attendus** : charge cognitive, gestures requis, complexité de tuning
4. **Critère de succès** : comment mesurer objectivement si c'est mieux ?
5. **Plan de test** : comparaison A/B avec Mode 1 comme baseline

Si l'hypothèse ne tient pas à l'étape 1, l'implémentation est abandonnée.
