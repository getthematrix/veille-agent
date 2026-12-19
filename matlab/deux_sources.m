%% Deux sources en ondes planes reçues sur une antenne linéaire
%  Source 1 : theta1 = 10°   |   Source 2 : theta2 = 15°
%  Formation de voies classique + MUSIC pour localiser les deux sources.
clear; close all; clc;

% ---------- Paramètres ----------
c      = 1500;            % célérité du son dans l'eau (m/s)
f0     = 15e3;            % fréquence des sources (Hz)
lambda = c/f0;            % longueur d'onde (m) -> 0,1 m
M      = 6;               % nombre de capteurs
d      = lambda/2;        % pas de l'antenne (m) -> 0,05 m
Nech   = 8192;            % nombre d'échantillons (snapshots)
RSB_dB = 10;              % rapport signal sur bruit par capteur (dB)

theta = [10 15];          % directions des sources (degrés)
A_s   = [1 1];            % amplitudes des sources

% ---------- Antenne linéaire : tableau des 6 capteurs ----------
m   = (0:M-1)';                                 % indice des capteurs
pos = m*d;                                      % positions sur l'axe x (m)
antenne = [m+1, pos, zeros(M,1)];               % [n° capteur, x (m), y (m)]

fprintf('lambda = %.3f m   |   d = lambda/2 = %.3f m\n', lambda, d);
fprintf(' Capteur    x (m)    y (m)\n');
fprintf('   %d      %6.3f    %5.2f\n', antenne.');

% ---------- Signaux reçus ----------
k  = 2*pi/lambda;                               % nombre d'onde
Av = exp(-1j*k*pos*sind(theta));                % vecteurs directionnels (M x 2)

S  = diag(A_s) * (randn(2,Nech) + 1j*randn(2,Nech))/sqrt(2);  % sources décorrélées
sigma_b = 10^(-RSB_dB/20);
B  = sigma_b * (randn(M,Nech) + 1j*randn(M,Nech))/sqrt(2);    % bruit capteurs
X  = Av*S + B;                                  % signaux reçus (M x Nech)

% ---------- Matrice de covariance ----------
R = (X*X')/Nech;

% ---------- Balayage angulaire ----------
th = -90:0.05:90;
a  = exp(-1j*k*pos*sind(th));                   % M x nb_angles

% Formation de voies classique (Bartlett)
P_fv = real(sum(conj(a).*(R*a), 1)) / M^2;

% MUSIC (haute résolution)
[V, D]  = eig(R);
[~, ix] = sort(real(diag(D)), 'descend');
En      = V(:, ix(3:end));                      % sous-espace bruit (2 sources)
P_mu    = 1 ./ real(sum(abs(En'*a).^2, 1));

% ---------- Affichage ----------
figure;
plot(th, 10*log10(P_fv/max(P_fv)), 'b', 'LineWidth', 1.2); hold on;
plot(th, 10*log10(P_mu/max(P_mu)), 'r', 'LineWidth', 1.2);
xline_ = @(t) plot([t t], [-60 5], 'k--');
xline_(theta(1)); xline_(theta(2));
hold off; grid on; xlim([-60 80]); ylim([-50 3]);
xlabel('\theta (degrés)'); ylabel('Puissance normalisée (dB)');
legend('Formation de voies', 'MUSIC', 'Vraies directions', 'Location', 'best');
title(sprintf('Deux sources à %g° et %g° — %d capteurs, d = \\lambda/2', ...
              theta(1), theta(2), M));

% ---------- Estimation des directions (2 plus grands pics MUSIC) ----------
pics = find(P_mu(2:end-1) > P_mu(1:end-2) & P_mu(2:end-1) > P_mu(3:end)) + 1;
[~, o] = sort(P_mu(pics), 'descend');
theta_est = sort(th(pics(o(1:2))));
fprintf('Directions estimées (MUSIC) : %.2f°  et  %.2f°\n', theta_est);
fprintf('Résolution formation de voies ~ %.1f° (lobe à -3 dB)\n', ...
        rad2deg(0.886*lambda/(M*d*cosd(mean(theta)))));
