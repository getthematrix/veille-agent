function R = niveau_spectral_transducteur(x, fs, G_dB, TVR, varargin)
%NIVEAU_SPECTRAL_TRANSDUCTEUR  Estime le niveau spectral émis par un transducteur.
%
%   R = niveau_spectral_transducteur(x, fs, G_dB, TVR)
%   R = niveau_spectral_transducteur(..., 'nfft', 1024, 'recouvrement', 0.5)
%
%   Chaîne modélisée :
%       x (V)  --[ gain G (dB) ]-->  v = x.10^(G/20) (V)  --[ TVR(f) ]-->  pression @ 1 m
%
%   En dB, pour chaque fréquence :
%       NSL(f) = 10.log10( DSP_x(f) )  +  G  +  TVR(f)
%                 dB re 1 V²/Hz          dB    dB re 1 µPa.m/V
%              = niveau spectral émis en dB re 1 µPa²/Hz @ 1 m
%
%   ENTRÉES
%     x     : vecteur bruit (ex. 8192 échantillons), en volts
%     fs    : fréquence d'échantillonnage (Hz)
%     G_dB  : gain en tension appliqué au bruit (dB)
%     TVR   : réponse à l'émission du transducteur, en dB re 1 µPa.m/V
%               - scalaire          -> TVR constant sur toute la bande
%               - matrice [f, TVR]  -> courbe (Hz, dB) interpolée linéairement ;
%                                      hors de la bande mesurée : NaN
%
%   OPTIONS (paires nom/valeur)
%     'nfft'          : taille FFT (défaut : length(x) -> un seul périodogramme,
%                       meilleure résolution ; ex. 1024 -> Welch, spectre plus lisse)
%     'recouvrement'  : recouvrement des segments Welch, 0..0.9 (défaut 0.5)
%     'fmin', 'fmax'  : bande d'intégration du niveau total (défaut : bande du TVR)
%     'trace'         : true/false, affiche les figures (défaut true)
%
%   SORTIE  (structure R)
%     R.f          : fréquences (Hz)
%     R.DSP_x      : DSP du bruit d'entrée (V²/Hz)
%     R.DSP_v      : DSP de la tension aux bornes du transducteur (V²/Hz)
%     R.TVR        : TVR interpolé sur R.f (dB re 1 µPa.m/V)
%     R.NSL        : niveau spectral émis (dB re 1 µPa²/Hz @ 1 m)
%     R.SL_total   : niveau source total dans [fmin, fmax] (dB re 1 µPa @ 1 m)
%     R.V_rms      : tension efficace aux bornes du transducteur (V)
%     R.tiers_oct  : table des niveaux en bandes de tiers d'octave
%                    (fc, SL_bande en dB re 1 µPa @ 1 m)
%
%   Aucune toolbox requise (compatible MATLAB et GNU Octave).

    % ---------------- Options ----------------
    x = x(:);
    N = numel(x);
    opt = struct('nfft', N, 'recouvrement', 0.5, 'fmin', [], 'fmax', [], 'trace', true);
    for k = 1:2:numel(varargin)
        nom = lower(varargin{k});
        if ~isfield(opt, nom)
            error('Option inconnue : %s', varargin{k});
        end
        opt.(nom) = varargin{k+1};
    end
    nfft = min(opt.nfft, N);

    % ---------------- 1. Application du gain ----------------
    g_lin = 10^(G_dB/20);               % gain en tension
    v = g_lin * x;                       % tension aux bornes du transducteur

    % ---------------- 2. DSP (Welch, fenêtre de Hann) ----------------
    [f, DSP_x] = dsp_welch(x, fs, nfft, opt.recouvrement);
    DSP_v = DSP_x * g_lin^2;             % <=> +G dB
    df = fs / nfft;

    % ---------------- 3. TVR sur la grille fréquentielle ----------------
    if isscalar(TVR)
        TVR_f = TVR * ones(size(f));
        f_tvr = [0, fs/2];
    else
        f_tvr = TVR(:, 1);
        TVR_f = interp1(f_tvr, TVR(:, 2), f, 'linear', NaN);
    end

    % ---------------- 4. Niveau spectral émis ----------------
    %   10.log10(DSP_x) + G + TVR   (dB re 1 µPa²/Hz @ 1 m)
    NSL = 10*log10(DSP_x) + G_dB + TVR_f;

    % ---------------- 5. Niveau source total dans la bande ----------------
    fmin = opt.fmin; if isempty(fmin), fmin = min(f_tvr); end
    fmax = opt.fmax; if isempty(fmax), fmax = max(f_tvr); end
    bande = f >= fmin & f <= fmax & ~isnan(NSL);
    SL_total = 10*log10(sum(10.^(NSL(bande)/10)) * df);

    % ---------------- 6. Bandes de tiers d'octave ----------------
    fc = 1000 * 2.^((-30:30)/3);         % fréquences centrales (base 2)
    fc = fc(fc*2^(1/6) > f(2) & fc*2^(-1/6) < f(end));
    SL_b = nan(size(fc));
    for k = 1:numel(fc)
        idx = f >= fc(k)*2^(-1/6) & f < fc(k)*2^(1/6) & ~isnan(NSL);
        if any(idx)
            SL_b(k) = 10*log10(sum(10.^(NSL(idx)/10)) * df);
        end
    end

    % ---------------- Sorties ----------------
    R.f = f;
    R.DSP_x = DSP_x;
    R.DSP_v = DSP_v;
    R.TVR = TVR_f;
    R.NSL = NSL;
    R.SL_total = SL_total;
    R.bande = [fmin, fmax];
    R.V_rms = sqrt(sum(DSP_v) * df);
    R.tiers_oct = [fc(:), SL_b(:)];

    fprintf('Tension efficace aux bornes : %.3g V  (%.1f dB re 1 V)\n', ...
            R.V_rms, 20*log10(R.V_rms));
    fprintf('Contrôle Parseval           : var(v) = %.4g V²  /  somme DSP.df = %.4g V²\n', ...
            mean((v - mean(v)).^2), sum(DSP_v)*df);
    fprintf('Niveau source total [%g - %g Hz] : %.1f dB re 1 µPa @ 1 m\n', ...
            fmin, fmax, SL_total);

    % ---------------- Figures ----------------
    if opt.trace
        figure('Name', 'Niveau spectral émis');
        subplot(3, 1, 1);
        semilogx(f(2:end), 10*log10(DSP_v(2:end)), 'b'); grid on;
        ylabel('dB re 1 V^2/Hz');
        title(sprintf('DSP de la tension aux bornes (bruit + G = %g dB)', G_dB));

        subplot(3, 1, 2);
        semilogx(f(2:end), TVR_f(2:end), 'k', 'LineWidth', 1.2); grid on;
        ylabel('dB re 1 \muPa.m/V'); title('TVR du transducteur');

        subplot(3, 1, 3);
        semilogx(f(2:end), NSL(2:end), 'r'); grid on; hold on;
        ok = ~isnan(SL_b);
        stairs_tiers(fc(ok), SL_b(ok) - 10*log10(fc(ok)*(2^(1/6) - 2^(-1/6))));
        hold off;
        xlabel('Fréquence (Hz)'); ylabel('dB re 1 \muPa^2/Hz @ 1 m');
        title(sprintf('Niveau spectral émis  -  SL total = %.1f dB re 1 \\muPa @ 1 m', SL_total));
        legend('NSL (résolution FFT)', 'NSL moyen par tiers d''octave', 'Location', 'best');
    end
end

% =====================================================================
function [f, P] = dsp_welch(x, fs, nfft, rec)
%DSP_WELCH  DSP unilatérale (V²/Hz), fenêtre de Hann, sans toolbox.
    N = numel(x);
    w = 0.5 - 0.5*cos(2*pi*(0:nfft-1)'/nfft);   % Hann périodique
    U = sum(w.^2);
    pas = max(1, round(nfft*(1 - rec)));
    debuts = 1:pas:(N - nfft + 1);
    P = zeros(nfft, 1);
    for d = debuts
        seg = x(d:d+nfft-1);
        seg = seg - mean(seg);                  % retrait de la composante continue
        X = fft(seg .* w);
        P = P + abs(X).^2;
    end
    P = P / (numel(debuts) * fs * U);           % normalisation -> V²/Hz
    nf = floor(nfft/2) + 1;
    P = P(1:nf);
    if mod(nfft, 2) == 0
        P(2:end-1) = 2*P(2:end-1);              % unilatéral (hors DC et Nyquist)
    else
        P(2:end) = 2*P(2:end);
    end
    f = (0:nf-1)' * fs / nfft;
end

% =====================================================================
function stairs_tiers(fc, niv)
%STAIRS_TIERS  Trace des paliers horizontaux sur chaque bande de tiers d'octave.
    for k = 1:numel(fc)
        plot(fc(k)*[2^(-1/6), 2^(1/6)], niv(k)*[1 1], 'k-', 'LineWidth', 2);
    end
end
