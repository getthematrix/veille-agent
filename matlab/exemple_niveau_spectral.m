%% Exemple : niveau spectral émis par un transducteur alimenté en bruit
clear; close all; clc;

% ---------- Paramètres ----------
N   = 8192;          % nombre d'échantillons du bruit
fs  = 200e3;         % fréquence d'échantillonnage (Hz)
G   = 40;            % gain de l'amplificateur (dB)

% ---------- Vecteur bruit d'entrée (V) ----------
% Remplacer par votre propre vecteur : x = load('mon_bruit.mat').x;
x = 0.1 * randn(N, 1);       % bruit blanc gaussien, 0.1 V efficace

% ---------- TVR du transducteur (dB re 1 µPa.m/V) ----------
% Remplacer par la courbe constructeur : TVR = [f_Hz(:), TVR_dB(:)];
f_tvr  = (5e3:1e3:80e3)';
f0 = 30e3; Q = 3;                                    % résonance fictive
TVR_dB = 140 - 10*log10(1 + Q^2*(f_tvr/f0 - f0./f_tvr).^2);
TVR = [f_tvr, TVR_dB];

% ---------- Calcul ----------
% Un seul périodogramme sur les 8192 points (résolution fs/8192 = 24 Hz) :
R = niveau_spectral_transducteur(x, fs, G, TVR);

% Variante plus lisse (Welch, segments de 1024 points, 50 % de recouvrement) :
% R = niveau_spectral_transducteur(x, fs, G, TVR, 'nfft', 1024);

% Variante TVR constant à 135 dB, intégration entre 10 et 50 kHz :
% R = niveau_spectral_transducteur(x, fs, G, 135, 'fmin', 10e3, 'fmax', 50e3);

% ---------- Résultats ----------
[NSLmax, i] = max(R.NSL);
fprintf('NSL max : %.1f dB re 1 µPa²/Hz @ 1 m à %.1f kHz\n', NSLmax, R.f(i)/1e3);
fprintf('\n  fc (Hz)    SL bande (dB re 1 µPa @ 1 m)\n');
T = R.tiers_oct(~isnan(R.tiers_oct(:, 2)), :);
fprintf('%9.0f    %6.1f\n', T.');

