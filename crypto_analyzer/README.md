# 📈 Analyse technique crypto (style TradingView) pour Carnets

Deux fichiers :
- `crypto_ta.py` : le moteur (données, indicateurs, graphiques, notation, screener, backtest)
- `Analyse_Crypto.ipynb` : le notebook prêt à l'emploi

## Installation dans Carnets (iPad / iPhone)
1. Téléchargez les deux fichiers (GitHub → bouton « Raw » → Partager → Enregistrer dans Fichiers).
2. Placez-les **dans le même dossier** du dossier Carnets.
3. Ouvrez `Analyse_Crypto.ipynb` et exécutez les cellules.

Seuls `numpy`, `pandas` et `matplotlib` sont nécessaires (inclus dans Carnets).
`ipywidgets` est optionnel (tableau de bord interactif).

## Fonctions
| Fonction | Rôle |
|---|---|
| `get_ohlcv("BTC", "4h", limit=500)` | Bougies via Binance → Kraken → CoinGecko (sans clé API) ; `source="demo"` hors ligne |
| `chart(df, overlays=[...], panels=[...], levels=True, fib=True)` | Chandeliers thème sombre, volume, EMA/SMA, Bollinger, VWAP, Ichimoku, RSI, MACD, Stoch, ADX, CCI, Williams %R, OBV, ATR |
| `print_rating(df)` | Note « Achat fort → Vente forte » (moyennes mobiles + oscillateurs), supports/résistances proches |
| `multi_timeframe("ETH")` | Notation sur 15m / 1h / 4h / 1d / 1w |
| `screener([...], "1d")` | Tableau de la watchlist trié par score |
| `backtest_ma_cross(df, 20, 50)` | Backtest d'un croisement de moyennes mobiles vs buy & hold |
| `dashboard("SOL", "1h")` | Interface à menus (ipywidgets) |
| `add_indicators(df)` | Tous les indicateurs en colonnes pandas |

⚠️ Outil pédagogique, pas un conseil en investissement.
