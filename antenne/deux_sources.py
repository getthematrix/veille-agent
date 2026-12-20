"""Deux sources en ondes planes reçues sur une antenne linéaire de 6 capteurs.

Source 1 : theta1 = 10°   |   Source 2 : theta2 = 15°
Milieu : eau (c = 1500 m/s), f = 15 kHz  ->  lambda = 0,1 m, pas d = lambda/2 = 5 cm.
Localisation par formation de voies classique et par MUSIC (haute résolution).

Dépendances : numpy, matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt


# =====================================================================
# 1. PARAMÈTRES PHYSIQUES
# =====================================================================

# Célérité du son dans l'eau (m/s)
c = 1500.0

# Fréquence des sources (Hz)
f0 = 15e3

# Longueur d'onde (m) : lambda = c / f0 = 0,1 m
lam = c / f0


# =====================================================================
# 2. PARAMÈTRES DE L'ANTENNE
# =====================================================================

# Nombre de capteurs de l'antenne linéaire
M = 6

# Pas entre deux capteurs (m) : d = lambda / 2 = 0,05 m
d = lam / 2


# =====================================================================
# 3. PARAMÈTRES TEMPORELS
# =====================================================================

# Durée du signal (s)
T = 1.0

# Fréquence d'échantillonnage (Hz) : 4 x f0 = 60 kHz
fs = 4 * f0

# Pas d'échantillonnage (s) : 1 / fs = 16,67 µs
dt = 1 / fs

# Nombre d'échantillons : T x fs = 60 000
N_ech = int(round(T * fs))


# =====================================================================
# 4. PARAMÈTRES DES SOURCES ET DU BRUIT
# =====================================================================

# Direction de la source 1 (degrés, mesurée depuis la normale à l'antenne)
theta1 = 10.0

# Direction de la source 2 (degrés)
theta2 = 15.0

# Vecteur des directions des sources (degrés)
theta = np.array([theta1, theta2])

# Nombre de sources
K = len(theta)

# Amplitude de la source 1
A1 = 1.0

# Amplitude de la source 2
A2 = 1.0

# Vecteur des amplitudes des sources
A_s = np.array([A1, A2])

# Rapport signal sur bruit sur chaque capteur (dB)
RSB_dB = 10

# Écart-type du bruit, déduit du RSB (amplitude des sources = 1)
sigma_b = 10 ** (-RSB_dB / 20)

# Générateur de nombres aléatoires (pour le bruit)
rng = np.random.default_rng()


# =====================================================================
# 5. ANTENNE LINÉAIRE : TABLEAU DES CAPTEURS
# =====================================================================

# Indice des capteurs : 0, 1, ..., M-1
m = np.arange(M)

# Numéro des capteurs : 1, 2, ..., M
numero = m + 1

# Position des capteurs sur l'axe x (m)
x_capteurs = m * d

# Position des capteurs sur l'axe y (m) : antenne posée sur l'axe x
y_capteurs = np.zeros(M)

# Tableau de l'antenne : une ligne par capteur [n° capteur, x (m), y (m)]
antenne = np.column_stack([numero, x_capteurs, y_capteurs])

print(f"lambda = {lam:.3f} m   |   d = lambda/2 = {d:.3f} m")
print(" Capteur    x (m)    y (m)")
for ligne in antenne:
    print(f"   {int(ligne[0])}      {ligne[1]:6.3f}    {ligne[2]:5.2f}")


# =====================================================================
# 6. VECTEUR TEMPS (LINÉAIRE)
# =====================================================================

# Vecteur temps de 0 à T (T exclu), N_ech points espacés de dt
t = np.linspace(0, T, N_ech, endpoint=False)

print(f"fs = {fs / 1e3:g} kHz  |  t : {N_ech} points de 0 à {t[-1]:.5f} s, "
      f"pas = {dt * 1e6:.2f} µs")


# =====================================================================
# 7. OBSERVATION X : SIGNAUX COMPLEXES exp(2*pi*j*f0*t)
# =====================================================================

# Directions des sources converties en radians
theta_rad = np.radians(theta)

# Retard de l'onde plane i sur le capteur m (s) : tau[m, i] = x_m . sin(theta_i) / c
# Matrice de taille (M x K)
tau = np.outer(x_capteurs, np.sin(theta_rad)) / c

# Observation sans bruit (M x N_ech), initialisée à zéro
X_signal = np.zeros((M, N_ech), dtype=complex)

# Somme des deux sources : X[m, n] = somme_i  A_i . exp(2*pi*j*f0*(t_n - tau[m, i]))
for i in range(K):
    # Retard de la source i sur chaque capteur, en colonne (M x 1)
    tau_i = tau[:, i].reshape(M, 1)
    # Signal de la source i reçu sur les M capteurs (M x N_ech)
    s_i = A_s[i] * np.exp(2j * np.pi * f0 * (t - tau_i))
    # Ajout à l'observation
    X_signal = X_signal + s_i

# Partie réelle du bruit (M x N_ech)
bruit_reel = rng.standard_normal((M, N_ech))

# Partie imaginaire du bruit (M x N_ech)
bruit_imag = rng.standard_normal((M, N_ech))

# Bruit complexe sur chaque capteur, d'écart-type sigma_b (M x N_ech)
B = sigma_b * (bruit_reel + 1j * bruit_imag) / np.sqrt(2)

# Observation finale = signaux + bruit (M x N_ech)
X = X_signal + B


# =====================================================================
# 8. MATRICE DE COVARIANCE
# =====================================================================

# Covariance spatiale estimée : R = X . X^H / N_ech   (M x M)
R = X @ X.conj().T / N_ech


# =====================================================================
# 9. BALAYAGE ANGULAIRE
# =====================================================================

# Pas du balayage angulaire (degrés)
pas_angle = 0.05

# Angles testés, de -90° à +90° (degrés)
th = np.arange(-90, 90 + pas_angle, pas_angle)

# Angles testés en radians
th_rad = np.radians(th)

# Nombre d'onde (rad/m) : k = 2*pi / lambda
k = 2 * np.pi / lam

# Vecteurs directionnels pour chaque angle testé (M x nb_angles)
a = np.exp(-1j * k * np.outer(x_capteurs, np.sin(th_rad)))


# =====================================================================
# 10. FORMATION DE VOIES CLASSIQUE (BARTLETT)
# =====================================================================

# R appliquée à chaque vecteur directionnel (M x nb_angles)
R_a = R @ a

# Puissance en sortie de voie pour chaque angle : a^H . R . a / M^2
P_fv = np.real(np.sum(a.conj() * R_a, axis=0)) / M**2


# =====================================================================
# 11. MUSIC (HAUTE RÉSOLUTION)
# =====================================================================

# Valeurs propres (croissantes) et vecteurs propres de R
valeurs_propres, vecteurs_propres = np.linalg.eigh(R)

# Sous-espace bruit : les M - K vecteurs propres des plus petites valeurs propres
En = vecteurs_propres[:, : M - K]

# Projection des vecteurs directionnels sur le sous-espace bruit
projection = En.conj().T @ a

# Pseudo-spectre MUSIC : 1 / ||En^H . a||^2
P_mu = 1 / np.sum(np.abs(projection) ** 2, axis=0)

print("Valeurs propres de R (décroissantes) :", np.round(valeurs_propres[::-1], 3))


# =====================================================================
# 12. ESTIMATION DES DIRECTIONS
# =====================================================================

# Indices des maxima locaux du pseudo-spectre MUSIC
pics = np.where((P_mu[1:-1] > P_mu[:-2]) & (P_mu[1:-1] > P_mu[2:]))[0] + 1

# Indices des pics, triés du plus fort au plus faible
pics_tries = pics[np.argsort(P_mu[pics])[::-1]]

# Directions des K pics les plus forts, par ordre croissant (degrés)
theta_est = np.sort(th[pics_tries[:K]])

print(f"Directions estimées (MUSIC) : {theta_est[0]:.2f}°  et  {theta_est[1]:.2f}°")

# Longueur de l'antenne (m)
L_antenne = M * d

# Direction moyenne des sources (radians)
theta_moy = np.radians(theta.mean())

# Résolution de la formation de voies : largeur du lobe à -3 dB (degrés)
resolution = np.degrees(0.886 * lam / (L_antenne * np.cos(theta_moy)))

print(f"Résolution formation de voies ~ {resolution:.1f}° (lobe à -3 dB)")


# =====================================================================
# 13. AFFICHAGE
# =====================================================================

# Figure avec deux graphes côte à côte
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1, 2.2]})

# Graphe de gauche : géométrie de l'antenne
ax_antenne = axes[0]

# Graphe de droite : spectres spatiaux
ax_spectre = axes[1]

# Couleurs des flèches des sources
couleurs = ["tab:blue", "tab:orange"]

# Centre de l'antenne sur l'axe x (m)
centre = x_capteurs.mean()

# Longueur des flèches représentant les sources (m)
L_fleche = 0.3

# --- Géométrie de l'antenne ---
ax_antenne.plot(x_capteurs, y_capteurs, "ks", ms=8, label="Capteurs")
for ligne in antenne:
    ax_antenne.annotate(str(int(ligne[0])), (ligne[1], ligne[2]),
                        textcoords="offset points", xytext=(0, -15), ha="center")

for i in range(K):
    # Extrémité de la flèche de la source i (theta mesuré depuis l'axe y)
    x_fleche = centre + L_fleche * np.sin(theta_rad[i])
    y_fleche = L_fleche * np.cos(theta_rad[i])
    ax_antenne.annotate("", xy=(centre, 0), xytext=(x_fleche, y_fleche),
                        arrowprops=dict(arrowstyle="->", color=couleurs[i], lw=1.5))
    ax_antenne.text(x_fleche, y_fleche + 0.01, f"{theta[i]:g}°",
                    color=couleurs[i], ha="center")

ax_antenne.axvline(centre, color="gray", ls=":", lw=0.8)
ax_antenne.set_aspect("equal")
ax_antenne.set_xlim(-0.05, x_capteurs[-1] + 0.1)
ax_antenne.set_ylim(-0.06, 0.36)
ax_antenne.set_xlabel("x (m)")
ax_antenne.set_ylabel("y (m)")
ax_antenne.set_title(f"Antenne : {M} capteurs, d = λ/2 = {d * 100:.0f} cm")
ax_antenne.grid(True)

# --- Spectres spatiaux ---

# Formation de voies normalisée (dB)
P_fv_dB = 10 * np.log10(P_fv / P_fv.max())

# Pseudo-spectre MUSIC normalisé (dB)
P_mu_dB = 10 * np.log10(P_mu / P_mu.max())

ax_spectre.plot(th, P_fv_dB, "b", lw=1.2, label="Formation de voies")
ax_spectre.plot(th, P_mu_dB, "r", lw=1.2, label="MUSIC")
for i in range(K):
    etiquette = "Vraies directions" if i == 0 else None
    ax_spectre.axvline(theta[i], color="k", ls="--", lw=0.8, label=etiquette)
ax_spectre.set_xlim(-60, 80)
ax_spectre.set_ylim(-50, 3)
ax_spectre.set_xlabel("θ (degrés)")
ax_spectre.set_ylabel("Puissance normalisée (dB)")
ax_spectre.set_title(f"Deux sources à {theta1:g}° et {theta2:g}°  —  f = {f0 / 1e3:g} kHz")
ax_spectre.grid(True)
ax_spectre.legend()

plt.tight_layout()
plt.show()
