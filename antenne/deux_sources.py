"""Deux sources en ondes planes reçues sur une antenne linéaire de 6 capteurs.

Source 1 : theta1 = 10°   |   Source 2 : theta2 = 15°
Milieu : eau (c = 1500 m/s), f = 15 kHz  ->  lambda = 0,1 m, pas d = lambda/2 = 5 cm.
Localisation par formation de voies classique et par MUSIC (haute résolution).

Dépendances : numpy, matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------- Paramètres ----------
c = 1500.0             # célérité du son dans l'eau (m/s)
f0 = 15e3              # fréquence des sources (Hz)
lam = c / f0           # longueur d'onde (m) -> 0,1 m
M = 6                  # nombre de capteurs
d = lam / 2            # pas de l'antenne (m) -> 0,05 m
T = 1.0                # durée du signal (s)
fs = 4 * f0            # fréquence d'échantillonnage (Hz) : 4 x 15 kHz = 60 kHz
N_ech = int(round(T * fs))   # nombre d'échantillons -> 60 000
RSB_dB = 10            # rapport signal sur bruit par capteur (dB)

theta = np.array([10.0, 15.0])   # directions des sources (degrés)
A_s = np.array([1.0, 1.0])       # amplitudes des sources

rng = np.random.default_rng()

# ---------- Antenne linéaire : tableau des 6 capteurs ----------
m = np.arange(M)                       # indice des capteurs
pos = m * d                            # positions sur l'axe x (m)
antenne = np.column_stack([m + 1, pos, np.zeros(M)])   # [n° capteur, x (m), y (m)]

print(f"lambda = {lam:.3f} m   |   d = lambda/2 = {d:.3f} m")
print(" Capteur    x (m)    y (m)")
for n, x, y in antenne:
    print(f"   {int(n)}      {x:6.3f}    {y:5.2f}")

# ---------- Vecteur temps (linéaire) ----------
t = np.linspace(0, T, N_ech, endpoint=False)   # 0 à 1 s, pas = 1/fs
print(f"fs = {fs / 1e3:g} kHz  |  t : {N_ech} points de 0 à {t[-1]:.5f} s, "
      f"pas = {(t[1] - t[0]) * 1e6:.2f} µs")

# ---------- Observation X : signaux complexes exp(2*pi*j*f*t) ----------
k = 2 * np.pi / lam                                          # nombre d'onde
Av = np.exp(-1j * k * np.outer(pos, np.sin(np.radians(theta))))   # vecteurs directionnels (M x 2)

# Retard de l'onde plane i sur le capteur m : tau[m, i] = x_m . sin(theta_i) / c
tau = np.outer(pos, np.sin(np.radians(theta))) / c           # (M x 2), en s

# X[m, n] = somme_i  A_i . exp(2*pi*j*f0*(t_n - tau[m, i]))  +  bruit
X = np.zeros((M, N_ech), dtype=complex)
for i in range(len(theta)):
    X += A_s[i] * np.exp(2j * np.pi * f0 * (t[None, :] - tau[:, i, None]))

sigma_b = 10 ** (-RSB_dB / 20)
B = sigma_b * (rng.standard_normal((M, N_ech))
               + 1j * rng.standard_normal((M, N_ech))) / np.sqrt(2)        # bruit capteurs
X = X + B                                                    # observation (M x N_ech)

# ---------- Matrice de covariance ----------
R = X @ X.conj().T / N_ech

# ---------- Balayage angulaire ----------
th = np.arange(-90, 90.0001, 0.05)
a = np.exp(-1j * k * np.outer(pos, np.sin(np.radians(th))))      # M x nb_angles

# Formation de voies classique (Bartlett)
P_fv = np.real(np.sum(a.conj() * (R @ a), axis=0)) / M**2

# MUSIC
val, vec = np.linalg.eigh(R)            # valeurs propres croissantes
En = vec[:, : M - 2]                    # sous-espace bruit (2 sources)
P_mu = 1 / np.sum(np.abs(En.conj().T @ a) ** 2, axis=0)

# ---------- Estimation des directions (2 plus grands pics MUSIC) ----------
pics = np.where((P_mu[1:-1] > P_mu[:-2]) & (P_mu[1:-1] > P_mu[2:]))[0] + 1
theta_est = np.sort(th[pics[np.argsort(P_mu[pics])[::-1][:2]]])
print(f"Directions estimées (MUSIC) : {theta_est[0]:.2f}°  et  {theta_est[1]:.2f}°")
res = np.degrees(0.886 * lam / (M * d * np.cos(np.radians(theta.mean()))))
print(f"Résolution formation de voies ~ {res:.1f}° (lobe à -3 dB)")

# ---------- Affichage ----------
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 4.5),
                               gridspec_kw={"width_ratios": [1, 2.2]})

# Géométrie de l'antenne et directions des sources
ax0.plot(pos, np.zeros(M), "ks", ms=8, label="Capteurs")
for i, (n, x, _) in enumerate(antenne):
    ax0.annotate(str(int(n)), (x, 0), textcoords="offset points", xytext=(0, -15), ha="center")
centre = pos.mean()
L = 0.3
for t, col in zip(theta, ("tab:blue", "tab:orange")):
    # theta mesuré depuis la normale à l'antenne (axe y)
    ax0.annotate("", xy=(centre, 0),
                 xytext=(centre + L * np.sin(np.radians(t)), L * np.cos(np.radians(t))),
                 arrowprops=dict(arrowstyle="->", color=col, lw=1.5))
    ax0.text(centre + L * np.sin(np.radians(t)), L * np.cos(np.radians(t)) + 0.01,
             f"{t:g}°", color=col, ha="center")
ax0.axvline(centre, color="gray", ls=":", lw=0.8)
ax0.set_aspect("equal")
ax0.set_xlim(-0.05, pos[-1] + 0.1)
ax0.set_ylim(-0.06, 0.36)
ax0.set_xlabel("x (m)")
ax0.set_ylabel("y (m)")
ax0.set_title(f"Antenne : {M} capteurs, d = λ/2 = {d * 100:.0f} cm")
ax0.grid(True)

# Spectres spatiaux
ax1.plot(th, 10 * np.log10(P_fv / P_fv.max()), "b", lw=1.2, label="Formation de voies")
ax1.plot(th, 10 * np.log10(P_mu / P_mu.max()), "r", lw=1.2, label="MUSIC")
for i, t in enumerate(theta):
    ax1.axvline(t, color="k", ls="--", lw=0.8, label="Vraies directions" if i == 0 else None)
ax1.set_xlim(-60, 80)
ax1.set_ylim(-50, 3)
ax1.set_xlabel("θ (degrés)")
ax1.set_ylabel("Puissance normalisée (dB)")
ax1.set_title(f"Deux sources à {theta[0]:g}° et {theta[1]:g}°  —  f = {f0 / 1e3:g} kHz")
ax1.grid(True)
ax1.legend()

plt.tight_layout()
plt.show()
