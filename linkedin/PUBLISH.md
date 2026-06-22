# PUBLISH.md — Availability Leakage (listo para publicar)

Borradores para copiar/pegar. Hook único: **la feature que gana tu CV te hace shipear el peor modelo.**

Estructura:
1. [Estado de publicación](#estado-de-publicación)
2. [Post 1 — hero (ES, voz negocio)](#post-1--hero-es)
3. [Post 2 — follow-up técnico (ES, voz ML)](#post-2--técnico-es)
4. [Post EN (corto)](#post-en)
5. [Carrusel 6 slides — guion](#carrusel-6-slides)
6. [Hero chart — cómo regenerarlo](#hero-chart)
7. [Pre-flight checklist](#pre-flight-checklist)

---

## Estado de publicación

| Pieza | Estado | Nota |
|---|---|---|
| `notebooks/Favorita_Sales_CRISPML.ipynb` (EN) | ✅ ejecutado | 30 celdas, 0 errores |
| `notebooks/Favorita_Sales_CRISPML_ES.ipynb` (ES) | ✅ ejecutado | gemelo bilingüe |
| `README.md` | ✅ headline + tablas + caveat | lenguaje de contraste, sin over-claim |
| `assets/hero_leak_inversion.png` | ✅ generado | 1200×627, listo LinkedIn / og:image |
| `LAB_PAGE.md` | ✅ borrador | para oscarponce.com/labs |
| GitHub repo description | ⚠️ pendiente | actualizar en Settings → About |
| oscarponce.com/labs/availability-leakage/ | ⚠️ pendiente | publicar `LAB_PAGE.md` + og:image |
| LinkedIn | ⚠️ pendiente | post hero + follow-up técnico |

**Números (corrida del notebook, grano tienda-día, LightGBM):** B honesto **0.1528** · A_cv (brag) **0.1275** · A_prod (real) **0.1872** · gap **+0.0597 (+47%)** · `transactions` rank **#1** · inversión de selección **sí**.

---

## Post 1 — Hero (ES)

> **Una feature puede parecer tu mejor predictor… y ser la razón por la que shipeas el modelo equivocado.**
>
> Trabajando con el dataset de ventas de Favorita (Kaggle), había una columna que correlacionaba 0.84 con las ventas y encabezaba la importancia de cualquier modelo: `transactions`, la cantidad de tickets por tienda y día.
>
> El problema: esa columna **no existe cuando pronosticas el futuro**. Se mide *después* de que el día pasó. En el set de test, sencillamente no está.
>
> Pero en validación cruzada sí está. Así que el modelo que la usa reporta el mejor score de la tabla. Lo eliges. Lo despliegas.
>
> Y ahí se cae: en producción, sin esa columna, ese modelo pasa de ser **el mejor** a ser **peor que un modelo honesto** que nunca la usó. El leak no infló un número — **te invirtió la decisión.** Confiar en el CV costó ~+0.06 de RMSLE (47% peor), evitable, gratis.
>
> El detalle que más me gustó: hasta un ARIMA simple y honesto le gana al modelo "ganador" en producción.
>
> 👉 La lección no es "esa columna es mala". Es auditar, por cada feature, una sola pregunta antes de shipear: **¿esto va a existir cuando pronostique?** Y hacerlo al grano en que vas a forecastear, no por intuición.
>
> Escribí el caso completo (CRISP-ML(Q), bilingüe, notebook reproducible) acá 👇
> 🔗 oscarponce.com/labs/availability-leakage
>
> #MachineLearning #DataLeakage #Forecasting #MLOps #DataScience

*(Imagen: `assets/hero_leak_inversion.png`)*

---

## Post 2 — Técnico (ES)

> **Data leakage de disponibilidad temporal: el caso que casi nadie audita.**
>
> No es leakage del target. Es una feature legítima, no derivada del futuro… que simplemente **no está disponible en inferencia**. La trampa clásica de forecasting.
>
> Montaje (dataset Favorita, métrica RMSLE, holdout temporal honesto = últimos 16 días del train, espejando el test real):
>
> • **A** = modelo con `transactions` del mismo día (leak).
> • **B** = idéntico, pero con `transactions` rezagado ≥ horizonte (honesto). Una sola feature de diferencia.
>
> Evalúo A de dos formas sobre el mismo holdout: **A_cv** (con la columna, como en un CV ingenuo) y **A_prod** (ocultándola e imputando el último valor conocido, como sería en producción).
>
> Resultado a grano tienda-día (LightGBM):
> • A_cv = 0.1275 → parece el mejor (mejor que B = 0.1528)
> • A_prod = 0.1872 → en producción, peor que B
> • **Inversión de selección**: el CV te hace elegir A; producción te castiga.
>
> Dos hallazgos que defienden contra el over-claim:
> 1. **Depende del grano.** A tienda×familia (grano nativo de la competencia), `transactions` es un proxy débil por familia → su rank cae de #1 a #4 y el gap se encoge ~8×. La inversión queda dentro del ruido. Audita al grano en que pronosticas.
> 2. **Depende del segmento.** El leak infla el CV ~5× más en tiendas de alto tráfico — se ve mejor justo donde más va a doler.
>
> Los modelos univariados (Naive/ETS/Theta/ARIMA) son inmunes: no ingieren la feature, así que marcan el techo confiable.
>
> Notebook + código + caveats: oscarponce.com/labs/availability-leakage
>
> #MLOps #TimeSeries #DataLeakage #LightGBM #CRISPML

---

## Post EN

> **A feature can look like your best predictor and still be the reason you ship the wrong model.**
>
> On the Kaggle Favorita sales data, `transactions` correlates 0.84 with sales and tops feature importance — but it doesn't exist at forecast time. In cross-validation it's there, so the model that uses it wins. You ship it. In production it's gone, and that "winner" becomes *worse* than an honest model that never used it (+0.060 RMSLE, +47%). The leak didn't inflate a score — it **inverted model selection**.
>
> The fix is one question per feature: *will this exist when I forecast?* — audited at the grain you actually forecast at.
>
> Full CRISP-ML(Q) write-up (bilingual, reproducible): oscarponce.com/labs/availability-leakage
>
> #MachineLearning #DataLeakage #Forecasting #MLOps

---

## Carrusel 6 slides

1. **Hook.** "Esta feature era mi mejor predictor (corr 0.84). Y me hizo shipear el peor modelo."
2. **El setup.** `transactions` está en el train, encabeza la importancia… pero no está en el test. Se mide después de que el día pasó.
3. **El experimento.** A (feature contemporánea) vs B (misma feature, rezagada). A se evalúa con la feature (CV) y sin ella (producción).
4. **El cruce.** Gráfico slopegraph: A 0.1275 (CV, "el mejor") → 0.1872 (producción, "el peor"). B honesto: 0.1528, plano, gana. *(usar el hero)*
5. **El matiz.** No siempre muerde igual: a grano tienda×familia el efecto se diluye (rank #1 → #4). Audita en tu grano. Inmunes: Naive/ETS/ARIMA.
6. **La lección + CTA.** Por cada feature, antes de shipear: ¿va a existir cuando pronostique? → oscarponce.com/labs/availability-leakage

---

## Hero chart

Generado por código (numbers del notebook ejecutado):

```bash
conda activate ml-exp
python scripts/make_hero_chart.py   # -> assets/hero_leak_inversion.png (1200x627)
```

Slopegraph CV → Producción, eje y invertido (arriba = mejor RMSLE). La línea con leak (oro)
arranca arriba y se hunde bajo la honesta (cyan): el cruce es la inversión de selección.

---

## Pre-flight checklist

- [ ] Notebooks re-ejecutados sin errores (`jupyter nbconvert --execute`).
- [ ] Números del post == números del notebook (no hardcodear de memoria).
- [ ] Hero regenerado si cambiaron los números.
- [ ] `README.md` y `LAB_PAGE.md` con el mismo headline y los mismos caveats.
- [ ] og:image apuntando a `hero_leak_inversion.png` en la página del lab.
- [ ] Caveat visible: el resultado es el *contraste*, no el RMSLE absoluto; a grano fino el leak es leve.
- [ ] Repo description en GitHub actualizada.
