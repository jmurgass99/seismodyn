# seismodyn — dinamica strutturale e sismica in Python: dall'oscillatore a un grado di libertà alla progettazione prestazionale

[Español](README.md) · [English](README.en.md) · [Português](README.pt.md) · **Italiano**

Integrazione diretta (Newmark, Wilson-θ, differenze centrali, ZOH esatto, Duhamel, Runge-Kutta), analisi modale e con spettro di risposta di edifici shear-type e telai agli elementi finiti, spettri di risposta e di progetto per norma (EN 1998-1, ASCE 7-22, NSR-10), spettri anelastici, elaborazione di accelerogrammi, pushover con il metodo N2, analisi dinamica incrementale, progettazione diretta agli spostamenti, isolamento alla base, smorzatori a massa accordata, a liquido e viscosi, fragilità e perdite, relazioni di calcolo e un'API REST. Dipendenze: `numpy`, `scipy`, `pandas`, `matplotlib`, `pydantic`, `forallpeople`.

[![CI](https://github.com/jmurgass99/seismodyn/actions/workflows/ci.yml/badge.svg)](https://github.com/jmurgass99/seismodyn/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Quale problema risolve

Tra l'esercizio in aula e il modello commerciale c'è un vuoto: bisogna controllare un numero di un programma, scegliere il passo temporale, vedere se SRSS o CQC cambiano il taglio alla base, dimensionare un isolatore o un TMD prima di modellarlo, o stimare la perdita attesa di un portafoglio senza costruire un modello non lineare di ogni edificio. `seismodyn` colma quel vuoto con oggetti piccoli (`SDOFSystem`, `MDOFSystem`, `NonlinearSDOF`, `ResponseSpectrum`, `IncrementalDynamicAnalysis`, `TunedMassDamper`, `FragilityCurve`…) che restituiscono array e dizionari, non relazioni chiuse, e i cui numeri sono ancorati alle soluzioni in forma chiusa di Chopra, agli oracoli analitici dell'EC8 e alle schede risolte di un master (W00002, W00021, W00046 e i 19 esercizi del quaderno UPC *Problems in Structural Dynamics*).

**Usalo quando**

- ti serve la risposta di un oscillatore lineare o elastoplastico a un carico o a un accelerogramma con il controllo dell'integratore e del passo temporale, e vuoi confrontare più integratori sulla stessa registrazione;
- esegui analisi modale, con spettro di risposta (SRSS/CQC) o al passo di un edificio shear-type o di un telaio piano di elementi trave-colonna, con smorzamento di Rayleigh o di Caughey;
- vuoi gli spettri di risposta di una registrazione (elastici e anelastici a duttilità costante), spettri di piano per le apparecchiature, o gli spettri di progetto della EN 1998-1, ASCE 7-22 e NSR-10 per lo stesso sito;
- sei in fase preliminare di progettazione sismica prestazionale: metodo N2 dell'EC8 Allegato B, curva IDA con e senza isolamento, DDBD di Priestley con relazione handcalcs, fragilità HAZUS e perdita attesa annua;
- dimensioni dispositivi di controllo (TMD di Den Hartog o Sadek, TLD di Sun-Fujino, smorzatori viscosi lineari o a legge di potenza, LRB con Bouc-Wen, FPS) e vuoi le loro proprietà per un link di ETABS o SAP2000.

**Non usarlo per**

- l'analisi non lineare di telai completi: l'oscillatore bilineare ha un solo grado di libertà; l'IDA degli edifici è lineare (lo spostamento d'interpiano cresce in proporzione alla PGA e il «collasso» è il superamento di una soglia), il pushover interno copre solo edifici a taglio e il metodo N2 riceve la curva di capacità, non la calcola;
- ottenere l'accelerazione di progetto di un sito: il ramo US ricava S_S e S_1 da a_g e non sostituisce le mappe della ASCE 7; il ramo AU (AS 1170.4) riproduce la Tabella 6.4 solo secondo fonti secondarie (vedi Limitazioni);
- l'elaborazione professionale delle registrazioni: `SignalProcessor` filtra e corregge la linea di base dell'accelerazione; la correzione della velocità necessaria per spostamenti fisici la costruisce l'esempio a mano;
- perdite con prezzi reali: le fragilità predefinite sono quelle HAZUS e le funzioni di conseguenza sono in dollari di riferimento, non in costi di progetto.

## Installazione

```bash
pip install git+https://github.com/jmurgass99/seismodyn.git
```

Extra: `api` (FastAPI + TestClient), `memos` (relazioni con handcalcs), `ui` (dashboard Streamlit e Plotly), `ml` (predittore con scikit-learn), `test`. Per lo sviluppo: `git clone`, `pip install -e ".[test,api,memos]"`, `pytest -q` (51 file di test; `tests/test_examples.py` esegue i 35 esempi come sottoprocessi). Su Windows, se la console non è UTF-8, esegui gli esempi con `python -X utf8 examples/<nome>.py`.

## Funzionalità

| Funzionalità | Moduli | Norma o riferimento | Casi d'uso |
|---|---|---|---|
| Un grado di libertà: vibrazione libera e decremento logaritmico, carico armonico (amplificazione, trasmissibilità, fase), gradino e impulso, spettri d'urto, serie di Fourier per il carico periodico; integratori Newmark (β = 1/4 e 1/6), Wilson-θ, differenze centrali, ZOH esatto, Duhamel e RK45; studio del passo temporale | `systems.sdof`, `solvers`, `seismology.pulses`, `seismology.fourier` | Chopra capp. 2–5; Newmark (1959); Wilson (1973); schede W00002 e W00021 | [6 casi](#1-sistemi-a-un-grado-di-libertà) |
| Più gradi di libertà: edifici shear-type (`BuildingGenerator`), analisi modale con partecipazione e massa efficace, Rayleigh e Caughey, analisi con spettro di risposta SRSS/CQC contro l'analisi al passo, riduzione di Ritz e condensazione di Guyan, telaio piano di elementi trave-colonna (`FrameAssembler`) con molle di fondazione, travi continue e carico mobile | `systems.mdof`, `analysis.modal`, `analysis.mrsa`, `methods`, `fem`, `continuum` | Chopra capp. 10–14 e 17; EN 1998-1 §4.3.3.2–4.3.3.3; UPC Es. 3, 9, 15, 17, 18 | [6 casi](#2-sistemi-a-più-gradi-di-libertà-telai-e-travi-continue) |
| Accelerogrammi e spettri: spettro di risposta tripartito con ZOH, Newmark e Duhamel; spettri di progetto EN 1998-1 (con η), ASCE 7-22 §11.4, NSR-10 A.2.6 con mappa delle città; spettri anelastici R-μ-T; intensità di Arias, durata, energia per bande, filtraggio Butterworth e linea di base; accelerogramma stocastico di Boore con inviluppo di Saragoni-Hart; spettri di piano in cascata | `seismology.spectra`, `seismology.codes`, `seismology.codes_multi`, `seismology.inelastic`, `seismology.stochastic`, `utils.signal`, `analysis.floor_spectra` | EN 1998-1 §3.2.2.2; ASCE 7-22 §11.4 e §13.3; NSR-10 A.2.6; Chopra capp. 6–7; Arias (1970); Trifunac e Brady (1975); Boore (2003); Boore (2001) | [6 casi](#3-accelerogrammi-e-spettri) |
| Analisi non lineare e progettazione prestazionale: oscillatore bilineare con return mapping, duttilità ed energia isteretica; metodo N2 (EC8 Allegato B) con correzione per i periodi brevi; IDA di edifici shear-type e di un sistema isolato a 2 GDL; DDBD di Priestley con relazione handcalcs; stima del periodo, verifica degli spostamenti d'interpiano NSR-10 e stati delle cerniere | `systems.nonlinear_sdof`, `analysis.pushover`, `analysis.pbsd`, `analysis.ida`, `analysis.ida_isolated`, `services.ddbd`, `memos`, `analysis.period_estimation`, `analysis.drift_audit`, `analysis.hinge_states` | Fajfar (2000); EN 1998-1 Allegato B; Vamvatsikos e Cornell (2002); Priestley, Calvi e Kowalsky (2007); NSR-10 A.6; ASCE 41 (stati IO/LS/CP) | [6 casi](#4-analisi-non-lineare-e-progettazione-prestazionale) |
| Controllo strutturale: TMD (Den Hartog, Sadek) con risposta in frequenza e nel tempo su un edificio, smorzatori viscosi tra i piani (lineari e a legge di potenza) per uno smorzamento modale obiettivo, LRB con isteresi di Bouc-Wen e proprietà del link, FPS, TLD di Sun-Fujino con il tetto delle acque profonde | `control`, `systems.tmd`, `systems.tld`, `systems.isolators` | Den Hartog (1956); Sadek et al. (1997); Sun e Fujino (1992); Wen (1976); Zayas et al. (1990); ASCE 7-22 cap. 17 | [5 casi](#5-controllo-strutturale) |
| Rischio, ottimizzazione ed elaborati: fragilità lognormale (HAZUS), curva di pericolosità, perdita attesa annua e modello FEMA P-58; ottimizzazione dei costi con vincolo sullo spostamento d'interpiano; relazione di calcolo Markdown/HTML con impronta e allegato di provenienza; rilevamento del danno per variazione delle frequenze; API REST con FastAPI | `pbee`, `risk`, `utils.cost_optimization`, `analysis.optimization`, `services.report`, `provenance_annex`, `analysis.shm`, `api`, `services` | HAZUS-MH; FEMA P-58; Cornell et al. (2002) | [5 casi](#6-rischio-ottimizzazione-ed-elaborati) |
| Eserciziario risolto: i 19 esercizi del quaderno UPC *Problems in Structural Dynamics* risolti con il pacchetto e verificati con la guida (40 verifiche) | tutti | UPC, Master in Ingegneria Strutturale | [1 caso](#7-eserciziario-risolto-upc) |

I 35 script di `examples/` sono stati eseguiti in un ambiente pulito prima della pubblicazione; il loro output è in `examples/output/` ed è quello riprodotto qui. Tutti usano la registrazione di El Centro 1940 NS inclusa in `tests/data/` (2688 campioni a 0,02 s, PGA 0,349 g).

## Casi d'uso

Gli output sono riportati esattamente come li stampano gli script, in spagnolo.

### 1. Sistemi a un grado di libertà

#### Vibrazione libera di un impalcato da ponte: soluzione in forma chiusa, Newmark e decremento logaritmico (Chopra cap. 2, UPC Es. 4)

<details><summary>Output reale di <code>python examples/sdof_free_vibration_log_decrement_bridge_deck_closed_form.py</code></summary>

```text
Tablero: m = 1000 t, k = 9.870 MN/m → T_n = 2.000 s, f_n = 0.500 Hz, ω_n = 3.1416 rad/s, T_d = 2.0004 s
Newmark (dt = T/200) frente a la cerrada: error máximo 0.151 % de u₀

  pico   t [s]  u [mm]  δ = ln(u_i/u_i+1) ξ estimado
     1   2.000   4.409            0.12569    0.02000
     2   4.000   3.889            0.12569    0.02000
     3   6.000   3.429            0.12569    0.02000
     4   8.000   3.024            0.12570    0.02000
     5  10.000   2.667            0.12570    0.02000
     6  12.000   2.352            0.12570    0.02000
δ teórico = 2πξ/√(1−ξ²) = 0.12569; tras 10 ciclos la amplitud es e^(−10δ) = 0.285 veces u₀

UPC Ej. 4: 5 mm → 1 mm en 20 ciclos de 3 s: T = 0.15 s, ξ = 0.0128 (guía: 0,0128)
```

</details>

#### Carico armonico: fattore di amplificazione dinamica, trasmissibilità e regime stazionario con Newmark (Chopra cap. 3)

<details><summary>Output reale di <code>python examples/sdof_harmonic_loading_magnification_transmissibility_sweep.py</code></summary>

```text
      ξ   H_u(0.50)   H_u(0.90)   H_u(1.00)   H_u(1.10)   H_u(1.41)   H_u(2.00)   H_u(3.00)   1/(2ξ)
   0.02       1.333       5.171      25.000       4.661       0.998       0.333       0.125    25.00
   0.05       1.330       4.757      10.000       4.218       0.990       0.333       0.125    10.00
   0.10       1.322       3.821       5.000       3.288       0.962       0.330       0.125     5.00
   0.20       1.288       2.457       2.500       2.051       0.870       0.322       0.124     2.50

      ξ    TR(0.50)    TR(0.90)    TR(1.00)    TR(1.10)    TR(1.41)    TR(2.00)    TR(3.00)
   0.02       1.333       5.175      25.020       4.665       1.000       0.334       0.126
   0.05       1.332       4.776      10.050       4.244       1.000       0.339       0.130
   0.10       1.328       3.882       5.099       3.367       1.000       0.356       0.145
   0.20       1.314       2.611       2.693       2.241       1.000       0.412       0.193
TR = 1 exactamente en γ = √2 para todo ξ: por encima el soporte recibe menos fuerza que la aplicada (aislamiento).

Oscilador m = 1 000 kg, k = 400 kN/m, ξ = 5 %, Ω = 0,9·ω_n: amplitud estacionaria Newmark = 11.946 mm; (F₀/k)·H_u = 2.50 mm × 4.757 = 11.891 mm (diferencia 0.46 %)
Ángulo de fase φ = atan(2ξγ/(1 − γ²)) = 25.3°; en resonancia sería 90°.
```

</details>

#### Carichi di breve durata: gradino, impulso breve contro l'approssimazione impulsiva e spettri d'urto di tre impulsi (Chopra cap. 4)

<details><summary>Output reale di <code>python examples/sdof_step_pulse_loads_and_shock_spectrum_chopra_ch4.py</code></summary>

```text
Escalón súbito F₀ = 1: u_máx/u_st = 2.0000 (cerrada: 2,0) en t = 0.500 s (T/2 = 0.5)
Pulso rectangular corto t_d = T/100: impulso I = F₀·t_d = 0.0100 N·s → u_máx = 1.5992 mm; cerrada 2·(F₀/k)·sin(π·t_d/T) = 1.5913 mm; aproximación impulsiva I/(m·ω_n) = 1.5915 mm

   t_d/T  rectangular  semiseno  triangular
    0.10        0.604     0.395       0.312
    0.20        1.164     0.770       0.608
    0.30        1.610     1.102       0.875
    0.40        1.898     1.373       1.100
    0.50        2.000     1.570       1.273
    0.60        2.000     1.690       1.392
    0.75        2.000     1.763       1.489
    0.80        2.000     1.768       1.505
    1.00        2.000     1.732       1.508
    1.25        2.000     1.625       1.424
    1.50        2.000     1.500       1.288
    2.00        2.000     1.268       1.000

Máximos: rectangular 2.000 (clásico 2,0 desde t_d/T = 0,5), semiseno 1.768 en t_d/T = 0.80 (clásico 1,77 hacia 0,8), triangular 1.508 (clásico ≈ 1,5).
Para t_d/T < 0,25 los tres pulsos tienden a la respuesta impulsiva: solo importa el área del pulso, no su forma.
```

</details>

#### El Centro sull'oscillatore delle schede W00002/W00021 con sette integratori: Newmark, Wilson-θ, differenze centrali, ZOH, Duhamel e RK45

Con solo 22 campioni per periodo Newmark risulta più alto del 3 % e Wilson-θ del 7 %; ZOH, Duhamel e RK45 coincidono con la scheda (3,79 cm).

<details><summary>Output reale di <code>python examples/sdof_el_centro_integrators_newmark_wilson_central_zoh_duhamel_w00021.py</code></summary>

```text
El Centro: 2688 muestras, dt = 0.02 s, PGA = 0.349 g; oscilador T = 0.4443 s, ξ = 5 %, T/π = 0.141 s

  integrador                             u_máx [cm] t(u_máx) [s] frente a ZOH
  Newmark β = 1/4 (aceleración promedio)      3.926         5.06       +3.24 %
  Newmark β = 1/6 (aceleración lineal)        3.870         5.06       +1.75 %
  Wilson-θ (θ = 1,4)                          4.070         5.06       +7.02 %
  Diferencias centrales                       3.733         5.06       -1.83 %
  ZOH exacto entre muestras                   3.803         5.06       +0.00 %
  Duhamel (convolución)                       3.792         5.06       -0.28 %
  RK45 (scipy solve_ivp)                      3.772         5.06       -0.81 %

Ficha W00021 (Newmark en MATLAB con dt adaptativo): S_d = 3,79 cm. ZOH es exacto para la hipótesis de a_g constante en cada dt y Duhamel y RK45 quedan a menos del 1 %; con solo T/dt = 22 muestras por periodo, Newmark de aceleración promedio sale un 3 % alto y Wilson-θ un 7 % (alargamiento del periodo y amortiguamiento numérico): ver el estudio de dt.
Las diferencias centrales exigen dt < T/π y lo cumplen aquí; con dt = T/100 todos convergen al mismo número.
```

</details>

#### Studio del passo temporale (scheda W00002): convergenza del secondo ordine di Newmark e limite di stabilità dt < T/π delle differenze centrali

<details><summary>Output reale di <code>python examples/sdof_newmark_dt_convergence_and_central_differences_stability_w00002.py</code></summary>

```text
Oscilador T = 0.4443 s; pico de Newmark frente al paso de tiempo (referencia dt = 0,0025 s):
   dt [s]   T/dt u_máx [cm] error rel.  razón
   0.0200     22     3.9262   3.43e-02 
   0.0100     44     3.8259   7.85e-03    4.4
   0.0050     89     3.8008   1.26e-03    6.2
   0.0025    178     3.7961   0.00e+00 
El error cae ~4× al dividir dt por 2 (orden 2; el último cociente sube porque la referencia es dt = 0,0025 y no la solución exacta). La regla de la ficha (dt ≤ T/100) deja el error por debajo del 0,2 %; con dt = T/22 (el registro original) está en el 3 %.

Diferencias centrales con T = 0.05 s y dt = 0.02 s (T/π = 0.0159 s): INESTABLE (desborda); Newmark da 0.238 mm
Diferencias centrales con T = 0.05 s y dt = 0.005 s (T/π = 0.0159 s): estable, u_máx = 0.294 mm; Newmark da 0.274 mm
Newmark de aceleración promedio es incondicionalmente estable; las diferencias centrales solo lo son con dt < T/π del modo más rígido, lo que las descarta en MDOF con modos altos.
```

</details>

#### Carico periodico con serie di Fourier: solaio di una palestra con salti a 2,1 Hz e il rapporto di contatto che decide se la terza armonica entra in risonanza (UPC Es. 10)

<details><summary>Output reale di <code>python examples/sdof_periodic_loading_fourier_series_aerobics_floor_upc_ex10.py</code></summary>

```text
Forjado f_n = 6.3 Hz, ξ = 3%, 500 kg/m²; saltos a 2.1 Hz (periodo 0.4762 s), peso 750 N/m²; estática del peso 0.957 mm

=== razón de contacto α = 0.5 (pico del pulso 3.14 × peso; media a₀/2 = 750 N/m²) ===
  armónico  f [Hz] F_n [N/m²]  F_n/F₀     H_n F_n·H_n/k [mm]
         1    2.10     1178.1   1.571    1.12          1.691
         2    4.20      500.0   0.667    1.80          1.146
         3    6.30        0.0   0.000   16.67          0.000
         4    8.40      100.0   0.133    1.28          0.163
         5   10.50        0.0   0.000    0.56          0.000
         6   12.60       42.9   0.057    0.33          0.018
  Régimen permanente (6 armónicos): u_máx = 3.936 mm; Newmark con el pulso completo: 3.940 mm; aceleración máx ≈ 0.63 g

=== razón de contacto α = 0.4 (pico del pulso 3.93 × peso; media a₀/2 = 750 N/m²) ===
  armónico  f [Hz] F_n [N/m²]  F_n/F₀     H_n F_n·H_n/k [mm]
         1    2.10     1287.6   1.717    1.12          1.848
         2    4.20      777.9   1.037    1.80          1.783
         3    6.30      254.9   0.340   16.67          5.424
         4    8.40       50.2   0.067    1.28          0.082
         5   10.50      100.0   0.133    0.56          0.072
         6   12.60       21.0   0.028    0.33          0.009
  Régimen permanente (6 armónicos): u_máx = 9.056 mm; Newmark con el pulso completo: 9.044 mm; aceleración máx ≈ 1.45 g

Con α = 0,5 el tercer armónico es exactamente nulo y la respuesta la dan los dos primeros (fuera de resonancia). Con α = 0,4 el tercero vale un 34 % del peso, se multiplica por 16,7 y la vibración pasa de 3,9 a 9,1 mm (×2,3): la razón de contacto importa tanto como la frecuencia propia, y mover f_n fuera de los múltiplos de 2,1 Hz vale más que añadir rigidez.
```

</details>

### 2. Sistemi a più gradi di libertà, telai e travi continue

#### Edificio shear-type di 5 piani: periodi, forme modali, partecipazione, massa efficace e smorzamento di Rayleigh per modo

<details><summary>Output reale di <code>python examples/mdof_shear_building_modal_analysis_participation_rayleigh_damping.py</code></summary>

```text
Edificio cortante: 5 pisos × 20 t, k = 25 MN/m por piso

  modo   T [s]  f [Hz]        Γ M_eff [%] Σ M_eff [%] ξ_n Rayleigh
     1   0.624   1.602   296.57     87.95       87.95       0.0500
     2   0.214   4.675    93.37      8.72       96.67       0.0500
     3   0.136   7.370    49.21      2.42       99.09       0.0668
     4   0.106   9.467   -27.40      0.75       99.84       0.0817
     5   0.093  10.798   -12.52      0.16      100.00       0.0915

Formas modales (normalizadas a techo = 1), filas = piso 1…5:
  piso 1:    0.285   -0.831    1.310   -1.683    1.919
  piso 2:    0.546   -1.088    0.373    1.398   -3.229
  piso 3:    0.764   -0.594   -1.204    0.521    3.513
  piso 4:    0.919    0.310   -0.715   -1.831   -2.683
  piso 5:    1.000    1.000    1.000    1.000    1.000

Rayleigh ajustado a ξ = 0.05 en modos 1 y 2: a₀ = 0.7495 s⁻¹, a₁ = 0.00254 s → ξ_3…ξ_5 = 0.067, 0.082, 0.092.
Los modos altos quedan sobreamortiguados; si importan (espectros de piso, equipos), usar Caughey con más términos (ver el caso de condensación y Caughey).
```

</details>

#### Analisi con spettro di risposta di 3 piani con lo spettro elastico dell'EC8: SRSS contro CQC e contro la forza laterale equivalente (UPC Es. 18/19)

<details><summary>Output reale di <code>python examples/mdof_mrsa_three_storey_ec8_srss_cqc_vs_equivalent_static_upc_ex18.py</code></summary>

```text
Modos: T = [1.06  0.496 0.334] s; M_eff = [81.4 14.4  4.2] %; Σ = 100.0 %
S_e(T_n) = [0.407 0.719 0.719] g (meseta 2,5·S·a_g = 0.719 g)

  magnitud                                   SRSS          CQC
  desplazamiento piso 1 [mm]                51.23        51.55
  desplazamiento piso 2 [mm]               105.62       105.76
  desplazamiento piso 3 [mm]               162.91       162.56
  cortante piso 1 [kN]                     1536.9       1546.5
  cortante piso 2 [kN]                     1133.7       1132.5
  cortante piso 3 [kN]                      675.4        669.1
  cortante basal [kN]                      1536.9       1546.5
  momento de vuelco [kN·m]                12231.3      12203.7

Fuerza lateral equivalente EC8 §4.3.3.2.2: F_b = S_e(T₁ = 1.060 s)·m·λ = 0.407 g × 450 t × 0,85 = 1526.3 kN (99 % del SRSS). λ = 0,85 ya descuenta la masa que no participa en el primer modo.
SRSS y CQC difieren 0.62 % porque T₂/T₁ = 0.47: los modos están separados y la correlación es pequeña.
```

</details>

#### Analisi al passo MDOF con Newmark sotto El Centro contro l'analisi con spettro di risposta con lo spettro della stessa registrazione

<details><summary>Output reale di <code>python examples/mdof_time_history_el_centro_newmark_vs_mrsa_story_drifts_and_shears.py</code></summary>

```text
El Centro escalado a 0.25 g, 2688 pasos de 0.02 s; T₁ = 1.060 s

  piso u_máx [mm] deriva máx [%] V_máx [kN]
     1       40.3          1.344     1210.0
     2       85.6          1.560      936.0
     3      126.2          1.801      540.3
Deriva máxima 1.801 % en el piso 3; cortante basal máximo 1210.0 kN en t = 4.44 s

  magnitud                   historia temporal  MRSA SRSS  MRSA CQC
  u techo [mm]                           126.2      130.6     130.3
  cortante basal [kN]                   1210.0     1233.3    1240.7

El MRSA con el espectro del registro reproduce los máximos de la historia temporal con el margen propio de combinar picos modales que no son simultáneos; con un espectro de diseño suavizado la comparación ya no tiene sentido registro a registro.
```

</details>

#### Riduzione di Ritz, condensazione statica di Guyan e smorzamento di Caughey (UPC Es. 15 e 17, Chopra capp. 11 e 14)

<details><summary>Output reale di <code>python examples/mdof_ritz_reduction_static_condensation_caughey_damping_upc_ex15_17.py</code></summary>

```text
Ej. 15: exactos ω = 10.000, 24.495 rad/s (guía 10,0 y 24,5); Ritz lineal ω₁ = 10.445 rad/s (guía 10,4) → cota superior +4.4 %
Ej. 17: exactos ω = [ 5.928 12.675 18.82 ] rad/s; Ritz lineal ω₁ = 5.941 (guía 5,9); lineal + cuadrático ω = 5.930, 12.839 (guía 5,9 y 12,8)
Cada vector de Ritz añadido acota mejor un modo más; las frecuencias de Ritz nunca quedan por debajo de las exactas.

Guyan: K_red = 2000.0 (cerrada 3000 − 1000·1000/1000 = 2000); T = [1. 1.] (el GDL esclavo sigue al maestro ×1.0)

  modo ω [rad/s] ξ objetivo ξ Caughey ξ Rayleigh
     1     5.928      0.050    0.0500     0.0500
     2    12.675      0.050    0.0500     0.0500
     3    18.820      0.080    0.0800     0.0613
Caughey con tres términos clava los tres amortiguamientos; Rayleigh fija los dos primeros y el tercero sale el que sale.
```

</details>

#### Telaio piano di elementi trave-colonna: periodo rispetto all'idealizzazione shear-type ed effetto della flessibilità della fondazione

<details><summary>Output reale di <code>python examples/fem_portal_frame_2d_beam_elements_modal_vs_shear_idealization_and_ssi_springs.py</code></summary>

```text
Pórtico empotrado: 6 GDL con masa tras condensar giros; T = [0.5358 0.0474 0.0365] s (los tres primeros)
Masa sísmica horizontal 41.1 t; masa efectiva por modo [100.   0.   0.] % (suma de los seis 100.0 %)
Idealización de edificio cortante con dintel rígido: k = 24·EI_c/H³ = 10.15 MN/m, m ≈ 41.2 t → T = 0.4006 s (+33.8 % respecto al FEM: el dintel IPE 400 no es rígido)
Con el dintel 10⁴ veces más rígido el FEM da T₁ = 0.4003 s, -0.1 % de la fórmula cerrada (la diferencia restante es la masa distribuida de los pilares).

                          base   T₁ [s]     ΔT₁
                     empotrada   0.5358       —
   resorte K_θ = 1000 MN·m/rad   0.5433   +1.4 %
    resorte K_θ = 100 MN·m/rad   0.6022  +12.4 %
     resorte K_θ = 20 MN·m/rad   0.7620  +42.2 %

La rigidez rotacional de los pilares 4EI_c/H = 42 MN·m/rad fija la escala: un resorte de 20 MN·m/rad alarga el periodo un tercio.
```

</details>

#### Travi continue: frequenze in forma chiusa di Euler-Bernoulli, metodo di Rayleigh (UPC Es. 3) e carico mobile su un ponte (UPC Es. 9, Chopra cap. 17)

<details><summary>Output reale di <code>python examples/continuum_beam_frequencies_rayleigh_method_and_moving_load_daf_bridge.py</code></summary>

```text
Viga L = 30 m, EI = 1.50e+10 N·m², ρA = 10000 kg/m: frecuencias f_n [Hz] y β_n·L
   n  biapoyada  (β_nL)   voladizo  (β_nL) biempotrada  (β_nL)
   1      2.138   3.142      0.762  1.8751       4.846  4.7300
   2      8.550   6.283      4.772  4.6941      13.357  7.8532
   3     19.238   9.425     13.363  7.8548      26.186 10.9956
Barra axial empotrada-libre de 30 m (acero, 500 cm²): f₁ = 43.1 Hz = c/(4L) con c = √(E/ρ) = 5172 m/s

Rayleigh con parábola 4x(L−x)/L²   : ω₁ = 14.9071 rad/s = 10.954/L²·√(EI/ρA) (exacto π² = 9.870; +10.99 %)
Rayleigh con seno π x/L            : ω₁ = 13.4308 rad/s = 9.870/L²·√(EI/ρA) (exacto π² = 9.870; +0.00 %)

Eje de 300 kN cruzando el puente (f₁ = 2.138 Hz, flecha estática en centro P·L³/(48EI) = 11.25 mm):
  v [m/s] v [km/h] tránsito [s]  α = v/(2f₁L)    DAF
       20       72         1.50         0.156  1.139
       30      108         1.00         0.234  1.179
       40      144         0.75         0.312  1.408
       60      216         0.50         0.468  1.641
El DAF crece con α hasta ~1,7 en el máximo teórico (α ≈ 0,6); a velocidades de carretera queda por debajo de 1,3 en este vano.
```

</details>

### 3. Accelerogrammi e spettri

#### Spettro di risposta di El Centro con tre integratori e l'ancoraggio della scheda W00021: S_d(0,444 s, 5 %) = 3,79 cm

<details><summary>Output reale di <code>python examples/spectra_el_centro_response_spectrum_zoh_newmark_duhamel_w00021_379cm.py</code></summary>

```text
El Centro NS: PGA = 0.349 g (ficha 0,349 g), 2688 muestras × 0.02 s = 53.7 s

   T [s] S_d ZOH [cm] S_d Newmark S_d Duhamel S_v [cm/s]  S_a [g] ω²S_d/S_a
   0.050        0.034       0.024       0.029       4.26    0.546    1.0000
   0.100        0.141       0.126       0.147       8.86    0.567    1.0000
   0.200        0.651       0.654       0.660      20.46    0.655    1.0000
   0.300        1.574       1.578       1.594      32.97    0.704    1.0000
   0.444        3.804       3.927       3.793      53.79    0.775    1.0000
   0.500        5.179       5.146       5.161      65.08    0.834    1.0000
   0.750        8.127       8.108       8.143      68.09    0.581    1.0000
   1.000       12.819      12.763      12.811      80.54    0.516    1.0000
   1.500       10.610      10.610      10.613      44.44    0.190    1.0000
   2.000       17.663      17.667      17.671      55.49    0.178    1.0000
   3.000       25.563      25.553      25.572      53.54    0.114    1.0000
   4.000       18.114      18.108      18.128      28.45    0.046    1.0000

Ficha W00021: S_d(T = 0,444 s, ξ = 5 %) = 3,79 cm → ZOH 3.804 cm, Newmark 3.927 cm, Duhamel 3.793 cm
Tiempos: zoh 49 ms, newmark 55 ms, duhamel 7 ms (sin numba; con numba el ZOH baja a milisegundos).
Datos tripartitos listos: claves ['periods', 'Sd', 'Sv', 'Sa']; S_a máxima 0.83 g en T = 0.50 s (amplificación 2.39 sobre la PGA).
```

</details>

#### Spettri di progetto di EN 1998-1, ASCE 7-22, NSR-10 e SG per lo stesso sito, il fattore η di smorzamento e la mappa NSR-10 per città

Il ramo AU (AS 1170.4) si stampa a parte, con il suo C_h(T) per le cinque classi rispetto alla Tabella 6.4 (vedi Limitazioni).

<details><summary>Output reale di <code>python examples/spectra_design_codes_ec8_asce7_nsr10_as1170_same_site_and_damping_eta.py</code></summary>

```text
a_g = 0.25 g; EC8 tipo 1 suelo C: S = 1,15, T_B = 0,2, T_C = 0,6, T_D = 2,0 s → meseta 2,5·S·a_g = 0.7188 g

  T [s]  EC8 ξ=2%  EC8 ξ=5% EC8 ξ=10% EC8 ξ=20%                       η(ξ)
   0.05    0.4304    0.3953    0.3623    0.3293   η = 1.195, 1.000, 0.816, 0.632
   0.10    0.5733    0.5031    0.4372    0.3710
   0.20    0.8591    0.7188    0.5869    0.4546
   0.30    0.8591    0.7188    0.5869    0.4546
   0.50    0.8591    0.7188    0.5869    0.4546
   0.75    0.6873    0.5750    0.4695    0.3637
   1.00    0.5154    0.4312    0.3521    0.2727
   1.50    0.3436    0.2875    0.2347    0.1818
   2.00    0.2577    0.2156    0.1761    0.1364
   3.00    0.1145    0.0958    0.0782    0.0606
   4.00    0.0644    0.0539    0.0440    0.0341
S_e en g; ξ = 5 % es η = 1; con ξ = 20 % la meseta baja a 0,632 veces.

Espectros de diseño elásticos (R = q = 1) en g para suelo C, a_g = 0.25 g:
  T [s]      EU      US      CO      SG
   0.05   0.395   0.210   0.447   0.395
   0.10   0.503   0.300   0.607   0.503
   0.20   0.719   0.300   0.719   0.719
   0.30   0.719   0.300   0.719   0.719
   0.50   0.719   0.300   0.719   0.719
   0.75   0.575   0.200   0.620   0.575
   1.00   0.431   0.150   0.465   0.431
   1.50   0.287   0.100   0.310   0.287
   2.00   0.216   0.075   0.232   0.216
   3.00   0.096   0.050   0.155   0.096
   4.00   0.054   0.037   0.108   0.054
EU y SG coinciden (misma tabla); US infiere S_S y S_1 de a_g, así que no sustituye a los mapas de ASCE 7.
AU (AS 1170.4), C_h(T) del paquete frente a la Tabla 6.4 (fuente secundaria):
  clase   0.00   0.05   0.10   0.30   0.50   1.00   1.50   2.00   3.00   desviación
  Ae     0.800  1.575  2.350  2.347  1.408  0.704  0.469  0.264  0.117   0.0%
  Be     1.000  1.970  2.940  2.933  1.760  0.880  0.587  0.330  0.147   0.0%
  Ce     1.300  2.490  3.680  3.680  2.500  1.250  0.833  0.468  0.208   0.0%
  De     1.100  2.390  3.680  3.680  3.680  1.980  1.320  0.743  0.330   0.0%
  Ee     1.100  2.390  3.680  3.680  3.680  3.080  2.053  1.155  0.513   0.0%
  Clase desconocida → ValueError: soil_class 'X' no válida para AU: use una de ['Ae', 'Be', 'Ce', 'De', 'Ee'] o A..E
  Con a_g = 0.25 g la clase Ce da 0.92 g en la meseta.

NSR-10 Bogotá suelo D: Aa = 0.15, Av = 0.2, Fa = 1.50, Fv = 2.00 → meseta 2,5·Aa·Fa = 0.562 g, T_C = 0,48·Av·Fv/(Aa·Fa) = 0.853 s; S_a(1 s) = 0.480 g
NSR-10 Cali suelo D: Aa = 0.25, Av = 0.25, Fa = 1.30, Fv = 1.90 → meseta 2,5·Aa·Fa = 0.812 g, T_C = 0,48·Av·Fv/(Aa·Fa) = 0.702 s; S_a(1 s) = 0.570 g
Ciudades disponibles en el mapa: 28 (subconjunto de la Tabla A.2.3-2; `add_city` para añadir).
```

</details>

#### Spettri anelastici a duttilità costante (R-μ-T) su El Centro: quanto si può ridurre la resistenza per μ = 2 e 4 (Chopra cap. 7)

<details><summary>Output reale di <code>python examples/spectra_inelastic_constant_ductility_R_mu_T_el_centro_chopra_ch7.py</code></summary>

```text
El Centro, ξ = 5 %, oscilador elastoplástico (α = 0); tolerancia de ductilidad 5 %

μ objetivo = 2:  igual desplazamiento R = μ = 2.00; igual energía R = √(2μ−1) = 1.73
  T [s]      R μ alcanzada u_y [mm] u_máx [mm] S_a,y [g] S_a,el [g]
   0.20   1.50        1.99      4.4        8.7     0.439      0.658
   0.30   2.00        2.08      7.9       16.4     0.353      0.706
   0.50   2.38        2.06     21.7       44.7     0.349      0.828
   0.75   2.38        2.02     34.1       69.1     0.244      0.580
   1.00   2.94        1.91     43.4       83.0     0.175      0.514
   1.50   1.94        2.01     54.8      110.2     0.098      0.190
   2.00   2.00        1.98     88.3      175.1     0.089      0.178

μ objetivo = 4:  igual desplazamiento R = μ = 4.00; igual energía R = √(2μ−1) = 2.65
  T [s]      R μ alcanzada u_y [mm] u_máx [mm] S_a,y [g] S_a,el [g]
   0.20   2.97        3.87      2.2        8.5     0.222      0.658
   0.30   3.11        3.95      5.1       20.1     0.227      0.706
   0.50   6.00        4.00      8.6       34.3     0.138      0.828
   0.75   3.25        4.05     24.9      101.0     0.178      0.580
   1.00   5.00        3.95     25.5      100.8     0.103      0.514
   1.50   2.88        3.81     36.9      140.8     0.066      0.190
   2.00   5.00        4.19     35.3      148.2     0.036      0.178

La bisección acota R en [1, 8] y para en cuanto μ cae dentro del 5 %. Para μ = 2, R queda entre 1,5 (en 0,2 s, la zona donde la norma exige más resistencia a los sistemas rígidos) y 2,9; para μ = 4, R salta entre 2,9 y 6 de un periodo al siguiente. Las reglas R = μ y R = √(2μ−1) son medias sobre muchos registros: en uno solo R oscila con los picos del espectro.
```

</details>

#### Elaborazione di un accelerogramma: intensità di Arias, durata, contenuto in frequenza, filtraggio Butterworth e correzione della linea di base in accelerazione e in velocità

<details><summary>Output reale di <code>python examples/accelerogram_intensity_arias_duration_fourier_filtering_baseline_el_centro.py</code></summary>

```text
El Centro NS: 2688 muestras, 53.8 s, PGA = 0.349 g
  Intensidad de Arias I_A = 1.824 m/s; D₅₋₉₅ = 24.4 s; duración acotada (|a| > 0,05 g) = 29.3 s
  Frecuencia dominante (FFT): 1.47 Hz; el 90 % de la amplitud espectral está por debajo de 16.7 Hz
  Energía por banda (toda la duración): 0.1–1.0 Hz 10 %, 1.0–3.0 Hz 50 %, 3.0–10.0 Hz 35 %, 10.0–25.0 Hz 5 %
  Ventana de 2 s con más energía: t = 2–4 s

  tratamiento                               PGA [g] PGV [cm/s] PGD [cm] d(final) [cm]
  crudo                                       0.349       38.1    252.7         252.7
  línea base (media + tendencia) en a         0.348       37.2     37.0           1.0
  + paso banda 0,1–20 Hz                      0.341       30.6    196.9        -196.9
  + línea base en la velocidad (Boore 2001)    0.341       33.2     10.1          -0.0

El registro crudo acumula deriva en el desplazamiento (d final ≠ 0) y la PGA apenas cambia con ningún tratamiento. Quitar media y tendencia a la aceleración fuerza d(final) ≈ 0 por construcción, pero el paso banda solo NO arregla el desplazamiento: el residuo de baja frecuencia y el transitorio de borde del filtro se amplifican al integrar dos veces. Hace falta corregir también la línea base de la velocidad (Boore 2001); así PGV = 33 cm/s, el valor clásico de El Centro NS (Chopra, Fig. 6.1.4: 33,1 cm/s), y PGD = 10 cm (Chopra publica 21 cm con otro procesado: el desplazamiento depende del filtrado, la PGV y la PGA no). Para espectros de respuesta la deriva no importa; para desplazamientos de aisladores sí.
```

</details>

#### Accelerogramma artificiale stocastico (sorgente puntiforme di Boore, inviluppo di Saragoni-Hart) contro El Centro: spettro e intensità

<details><summary>Output reale di <code>python examples/accelerogram_stochastic_boore_saragoni_hart_vs_el_centro_spectrum.py</code></summary>

```text
  registro                 PGA [g] I_A [m/s] D₅₋₉₅ [s]  Sa(0.1)  Sa(0.2)  Sa(0.3)  Sa(0.5) Sa(0.75)  Sa(1.0)  Sa(1.5)  Sa(2.0)  Sa(3.0)
  El Centro (real)           0.349     1.824      24.4    0.567    0.655    0.704    0.834    0.581    0.516    0.190    0.178    0.114
  estocástico semilla 1      0.349     1.930      12.7    0.612    0.863    0.789    0.695    0.698    0.444    0.287    0.152    0.182
  estocástico semilla 2      0.349     1.584      10.7    0.793    1.097    0.620    0.590    0.419    0.465    0.318    0.184    0.115
  estocástico semilla 3      0.349     1.476      11.6    0.617    0.733    0.645    0.646    0.863    0.633    0.237    0.129    0.084

Media de las tres realizaciones / El Centro por periodo: 0.1s 1.19, 0.2s 1.37, 0.3s 0.97, 0.5s 0.77, 0.75s 1.14, 1.0s 1.00, 1.5s 1.48, 2.0s 0.87, 3.0s 1.11
A igual PGA el artificial es más rico en frecuencias altas y pobre en 1–2 s que El Centro: ajustar M_w, R y V_s30 o escalar al espectro objetivo antes de usarlo en diseño.
```

</details>

#### Spettri di piano per apparecchiature in copertura con il metodo in cascata contro l'inviluppo 1 + 2z/h della ASCE 7 §13.3

<details><summary>Output reale di <code>python examples/floor_response_spectra_equipment_on_roof_cascade_method_asce7_ch13.py</code></summary>

```text
Edificio 5 pisos: T₁ = 0.624 s, T₂ = 0.214 s; El Centro escalado a 0.3 g

   nivel   z/h PFA [g] PFA/PGA  1+2z/h Sa(0.05)  Sa(0.1)  Sa(0.2)  Sa(0.3)  Sa(0.5) Sa(0.75)  Sa(1.0)  Sa(1.5)
   suelo  0.00   0.300    1.00    1.00     0.47     0.49     0.56     0.61     0.72     0.50     0.44     0.16
       1  0.20   0.472    1.57    1.40     0.48     0.58     0.83     0.92     0.77     0.90     0.59     0.18
       3  0.60   0.665    2.22    2.20     0.67     0.70     1.10     0.91     2.08     1.77     0.82     0.22
       5  1.00   0.911    3.04    3.00     0.92     0.93     1.31     1.33     2.86     2.17     0.95     0.27

En cubierta el espectro de piso en T ≈ T₁ = 0.62 s multiplica varias veces el espectro del suelo: es el caso de un tanque o un equipo flexible sintonizado con el edificio.
La envolvente 1 + 2·z/h de ASCE 7 §13.3.1 cubre la PFA, no el pico resonante del espectro de piso; para equipos sintonizados hay que usar el espectro de piso o el método alternativo de §13.3.1.4.
```

</details>

### 4. Analisi non lineare e progettazione prestazionale

#### Oscillatore elastoplastico sotto El Centro: cicli di isteresi, energia dissipata e domanda di duttilità al ridursi della resistenza (Chopra cap. 7)

<details><summary>Output reale di <code>python examples/nonlinear_sdof_bilinear_hysteresis_ductility_demand_vs_strength_reduction_el_centro.py</code></summary>

```text
Oscilador m = 1000 kg, T = 0.5 s, k = 157.9 kN/m, El Centro a 0.5 g: elástico u_máx = 73.8 mm, f_el = 11.7 kN

     R     α f_y [kN] u_y [mm] u_máx [mm]      μ u_máx/u_el E_hist/E_in cota f_s
   1.5  0.00      7.8     49.2       77.8   1.58       1.05        0.25     True
   2.0  0.00      5.8     36.9       62.6   1.70       0.85        0.38     True
   3.0  0.00      3.9     24.6       65.6   2.67       0.89        0.51     True
   4.0  0.00      2.9     18.4       57.7   3.13       0.78        0.57     True
   6.0  0.00      1.9     12.3       49.2   4.00       0.67        0.65     True

   1.5  0.05      7.8     49.2       76.2   1.55       1.03        0.25     True
   2.0  0.05      5.8     36.9       63.7   1.73       0.86        0.38     True
   3.0  0.05      3.9     24.6       64.3   2.62       0.87        0.51     True
   4.0  0.05      2.9     18.4       58.4   3.17       0.79        0.57     True
   6.0  0.05      1.9     12.3       50.3   4.09       0.68        0.65     True

Con T = 0,5 s (región sensible a la velocidad) el desplazamiento máximo apenas depende de R (regla de igual desplazamiento) y la ductilidad crece casi como R; la energía histerética absorbe la mitad o más de la entrada cuando R ≥ 3. El endurecimiento del 5 % recorta μ sin cambiar el cuadro.
```

</details>

#### Metodo N2 (Fajfar, EC8 Allegato B): dal pushover di un telaio di 4 piani allo spostamento obiettivo, con e senza la correzione per i periodi brevi

<details><summary>Output reale di <code>python examples/pushover_n2_ec8_annex_b_four_storey_frame_target_displacement_and_short_period.py</code></summary>

```text
=== pórtico flexible: fluencia a 30 mm / 600 kN, α = 5 %, d_u = 180 mm ===
  Γ = 1.357, m* = 277.7 t, D_y* = 48.7 mm, F_y* = 553 kN, T* = 0.983 s (medio/largo, T_C = 0,6 s)
  S_e(T*) = 0.526 g → d_et* = 126.4 mm; q_u = S_e·m*/F_y* = 2.59; d_t* = 126.4 mm (1.00·d_et*); d_t = Γ·d_t* = 171.6 mm
  Capacidad 180 mm → OK; ductilidad demandada en el SDOF μ = d_t*/D_y* = 2.59

=== pórtico rígido: fluencia a 10 mm / 900 kN, elastoplástico, d_u = 60 mm ===
  Γ = 1.357, m* = 277.7 t, D_y* = 7.4 mm, F_y* = 663 kN, T* = 0.350 s (corto, T_C = 0,6 s)
  S_e(T*) = 0.862 g → d_et* = 26.3 mm; q_u = S_e·m*/F_y* = 3.54; d_t* = 39.7 mm (1.51·d_et*); d_t = Γ·d_t* = 53.9 mm
  Capacidad 60 mm → OK; ductilidad demandada en el SDOF μ = d_t*/D_y* = 5.36

Bilinealización por igual energía de la curva MDOF flexible: F_y = 750 kN, D_y = 66.1 mm, k_e = 11.3 MN/m, μ disponible = D_u/D_y = 2.7
En el pórtico rígido T* < T_C y q_u > 1: la regla de igual desplazamiento ya no vale y B.5 aumenta la demanda sobre la elástica; en el flexible d_t* = d_et*.
```

</details>

#### Analisi dinamica incrementale di un edificio shear-type di 4 piani sotto El Centro scalato: curva PGA–spostamento d'interpiano e rilevamento del collasso

<details><summary>Output reale di <code>python examples/ida_four_storey_shear_building_el_centro_scaled_drift_curve_and_collapse.py</code></summary>

```text
Edificio 4 × 15 t, k = 12 MN/m: T₁ = 0.640 s; El Centro (PGA original 0.349 g) escalado a [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 2.0] g

  PGA [g] deriva máx [%] piso crítico u techo [mm] V_b máx [kN]  estado
     0.10           0.30            1         27.8          108  servicio
     0.20           0.60            1         55.6          216  servicio
     0.30           0.90            1         83.4          324  servicio
     0.50           1.50            1        139.0          540  sin servicio (> 1 %)
     0.70           2.10            1        194.6          756  sin servicio (> 1 %)
     1.00           3.00            1        278.0         1080  daño (> 2,5 %)
     1.30           3.90            1        361.5         1403  daño (> 2,5 %)
     1.60           4.80            1        444.9         1727  colapso numérico (> 4 %)

Pendiente deriva/PGA = 2.999 % por g (modelo lineal: constante); PGA de colapso numérico ≈ 1.33 g por extrapolación.
services.run_ida (serial): 8 niveles evaluados, derivas [0.3, 0.6, 0.9, 1.5, 2.1, 3.0, 3.9, 4.8] %, colapsados [False, False, False, False, False, False, False, True]
Hasta la 5.6.1 los llamadores sin alturas explícitas (run_parallel, MultiRecordIDA, services.run_ida) dividían por 3000 «mm» y la deriva salía mil veces menor: ahora el defecto es 3,0 m.
```

</details>

#### Isolamento alla base contro base fissa sotto El Centro scalato: IDA di un sistema a 2 GDL con isolatore elastomerico lineare equivalente

<details><summary>Output reale di <code>python examples/ida_base_isolated_vs_fixed_base_elastomeric_isolator_2dof_el_centro.py</code></summary>

```text
Aislador: K_H del caucho = G·A/T_r = 1.005 MN/m = K_post; K_initial = 10.05 MN/m; K_eff(T = 2.5 s) = 1.288 MN/m; Q_d = 100 kN; D_y = Q_d/(K_i − K_post) = 11.1 mm; β_eff(D_d = 250 mm) = 0.189
Superestructura: m = 203.9 t, k = 32.21 MN/m, T_fijo = 0.5 s

  PGA [g] deriva fija [%] deriva aislada [%]  razón a fija [g] a aislada [g] u aislador [mm]   D_d
     0.10           0.492              0.054   0.11      0.285         0.099              42    ok
     0.20           0.984              0.108   0.11      0.570         0.197              84    ok
     0.30           1.475              0.161   0.11      0.855         0.296             126    ok
     0.50           2.459              0.269   0.11      1.425         0.493             211    ok
     0.70           3.442              0.377   0.11      1.995         0.691             295     >

Colapso: fija False, aislada False. El aislador recorta la deriva y la aceleración de la superestructura a una fracción, a cambio de desplazamientos del aislador que en 0,7 g superan el D_d de 250 mm: habría que recalibrar β_eff y la junta sísmica.
El modelo lineal-equivalente (K_eff, β_eff) es el de anteproyecto de AASHTO/ASCE 7 cap. 17; el Bouc-Wen del LRB está en el caso de control de aislamiento.
```

</details>

#### Progettazione diretta agli spostamenti (Priestley, Calvi e Kowalsky 2007) di un telaio in c.a. di 4 piani, costanti della scheda W00046 e relazione handcalcs

<details><summary>Output reale di <code>python examples/ddbd_priestley_four_storey_rc_frame_w00046_constants_and_handcalcs_memo.py</code></summary>

```text
Pórtico RC 4 pisos, deriva 1,5 %, μ = 3, espectro EC8 a_g = 0,30 g:
   Paso 1: Δtop = 188 mm, drift target = 1.50% en el piso 1
   Paso 2: Δd = 138.7 mm, Me = 384917.0 kg, He = 9.25 m
   Paso 3: ξeq = 17.0% (μ = 3.0)
   Paso 4: espectro EC8 con a_g = 0.30 g, S = 1.00, T_C = 0.60 s, T_D = 2.00 s
   Paso 4-5: Te = 1.839 s (Sd[Te] = 138.7 mm)
   Paso 6: Vb = 623.1 kN, Ke = 4.49 MN/m

  piso z [m]  m [t] Δ_i [mm] F_i [kN] V_i [kN]
     1   3.5  117.6     52.5     72.1    623.1
     2   6.5  116.7     97.5    132.8    551.0
     3   9.5  116.7    142.5    194.1    418.2
     4  12.5  102.4    187.5    224.1    224.1
  Σ F_i = 623.1 kN = V_b; M_e/M_total = 0.849; H_e/H = 0.740

Ficha W00046 (μ = 1,147): ξ_eq = 0,05 + 0,565·(μ − 1)/(μ·π) = 0.0730 (ficha 0,073); η = √(10/(5 + 100·ξ)) = 0.9015 (ficha 0,902)

Memoria handcalcs: Δ_d = 138.7 mm, M_e = 384.9 t, H_e = 9.25 m, ξ_eq = 17.0 %, K_e = 4.49 MN/m, V_b = 623.1 kN; LaTeX de 2085 caracteres (3 bloques)
  Primera línea del LaTeX: $$

Con deriva 2 % la demanda Δ_d = 185 mm supera la meseta de desplazamiento del espectro de a_g = 0,30 g (AVISO: el espectro no llega a Δd (máximo 151 mm < 185 mm); no hay T_e que cumpla y se toma el inicio de la meseta); hace falta más a_g o menos deriva, no un pórtico más flexible.
DDBD parte del desplazamiento admisible y deriva la resistencia; el método basado en fuerzas hace lo contrario y suele dar periodos elásticos que no se corresponden con la respuesta agrietada.
```

</details>

#### Tre strumenti di revisione: periodo fondamentale con tre metodi, verifica degli spostamenti d'interpiano NSR-10 e riepilogo degli stati delle cerniere plastiche

<details><summary>Output reale di <code>python examples/period_estimation_three_methods_drift_audit_nsr10_and_hinge_states_summary.py</code></summary>

```text
Periodo fundamental del pórtico de 4 pisos (I_cr = 0,5·I_g):
   GCM Rayleigh (Icr·0.5): T = 0.577 s
   Eigenvalue (Icr·0.5): T = 0.589 s
   EC8 Eq.4.6 empírico (Ct=0.075): T = 0.499 s
   Adoptado: T1 = 0.589 s (eigenvalue)
  Relación T_eigen/T_EC8 = 1.18: la fórmula empírica (sin agrietar, con tabiques) suele quedar corta frente al modelo agrietado.

Auditoría de derivas NSR-10 (R = 5, límite 1 % de la altura de piso):
  nivel h [m] δ_el,x [%] δ_in,x [%] δ_in,y [%] máx [%] cumple
     N1   3.5      0.157      0.786      0.429   0.786 True
     N2   6.5      0.243      1.217      0.667   1.217 False
     N3   9.5      0.207      1.033      0.583   1.033 False
     N4  12.5      0.133      0.667      0.383   0.667 True
  Niveles que no cumplen: ['N2', 'N3'] (el desplazamiento elástico se multiplica por R antes de compararlo con el límite).

Rótulas plásticas (4 elementos × 4 pasos de pushover):
state  A  B  IO  LS  CP  C  D  E
step                            
1      2  2   0   0   0  0  0  0
2      1  2   1   0   0  0  0  0
3      0  2   1   1   0  0  0  0
4      0  1   1   1   1  0  0  0

Peor estado alcanzado por rótula:
frame_name hinge_id worst_state  worst_value
        B1       H1          CP        0.024
        B2       H1          LS        0.024
        C1       H1          IO        0.016
        C2       H1           B        0.016

Las vigas B1/B2 llegan a CP/LS y los pilares se quedan en IO/B: mecanismo de viga débil-pilar fuerte, que es lo que se busca.
```

</details>

### 5. Controllo strutturale

#### Smorzatore a massa accordata: ottimo di Den Hartog, risposta in frequenza con e senza TMD e la variante sismica di Sadek

<details><summary>Output reale di <code>python examples/control_tmd_den_hartog_fixed_points_frequency_response_and_sadek_seismic.py</code></summary>

```text
Sistema principal: m = 100 t, f = 1.0 Hz, ξ_s = 0.02 → amplificación en resonancia sin TMD 1/(2ξ_s) = 25.0

      μ  f_opt  ξ_opt m_t [kg] k_t [kN/m] c_t [kN·s/m] DAF máx con TMD reducción     picos en γ
   0.01 0.9901 0.0603     1000       38.7         0.75            9.73     0.389   0.952, 1.037
   0.02 0.9804 0.0841     2000       75.9         2.07            7.68     0.307   0.931, 1.047
   0.03 0.9709 0.1015     3000      111.6         3.71            6.62     0.265   0.914, 1.054
   0.05 0.9524 0.1273     5000      179.0         7.62            5.44     0.218   0.887, 1.063

μ = 3 %: sistema de 2 GDL con frecuencias 0.904 y 1.074 Hz (se abren alrededor de 1 Hz); resumen: {'mass_ratio_mu': 0.03, 'TMD_mass_kg': 3000.0, 'TMD_stiffness_N_m': 111636.5848, 'TMD_damping_N_s_m': 3713.7641, 'tuning_ratio_f_opt': 0.9709, 'TMD_damping_ratio_zeta_opt': 0.1015, 'main_omega_n_rad_s': 6.2832, 'TMD_omega_t_rad_s': 6.1002}

      μ Den Hartog f_opt  ξ_opt Sadek f_opt  ξ_opt
   0.01           0.9901 0.0603      0.9954 0.1002
   0.02           0.9804 0.0841      0.9909 0.1214
   0.03           0.9709 0.1015      0.9863 0.1379
   0.05           0.9524 0.1273      0.9772 0.1646

Con μ = 3 % el pico baja de 25 a ~6 (reducción al 24 %); Sadek sintoniza más bajo y amortigua el doble porque la excitación sísmica es de banda ancha, no armónica.
```

</details>

#### TMD sulla copertura di un edificio di 5 piani sotto El Centro: risposta al passo con e senza dispositivo e smorzamento modale equivalente

<details><summary>Output reale di <code>python examples/control_tmd_on_roof_of_five_storey_building_time_history_el_centro.py</code></summary>

```text
Edificio 5 pisos, ξ = 0.02: T₁ = 0.624 s, masa efectiva modo 1 = 88.0 t (88 %)
TMD Den Hartog sobre el modo 1 (μ = 4 % de la masa efectiva): m_t = 3.52 t, f_t = 1.540 Hz, ξ_t = 0.115, c_t = 7.9 kN·s/m

  magnitud                          sin TMD    con TMD  razón
  u cubierta máx [mm]                 109.1       94.6   0.87
  deriva máx [%]                        1.0        0.8   0.81
  cortante basal máx [kN]             784.7      631.9   0.81
  u cubierta RMS t > 20 s [mm]         7.09       5.05   0.71
  carrera del TMD respecto a la cubierta: 235 mm

Amortiguamiento modal equivalente del conjunto en el modo 1: 0.062 frente a 0.020 del edificio solo.
El TMD recorta sobre todo la cola de la respuesta (RMS) y menos el pico; para sismo el control de desplazamientos pide más masa o aislamiento, no un TMD.
```

</details>

#### Smorzatori viscosi tra i piani: coefficiente c per uno smorzamento modale obiettivo, verifica modale e smorzatore a legge di potenza

<details><summary>Output reale di <code>python examples/control_viscous_dampers_interstorey_target_modal_damping_and_power_law.py</code></summary>

```text
Edificio 5 pisos, T₁ = 0.624 s, ξ₁ = 0.02; objetivo +15% en el modo 1 con un damper por entrepiso

  entrepiso φ_i − φ_j c [kN·s/m]
    suelo-1    0.0012      418.4
        1-2    0.0011      495.4
        2-3    0.0009      717.7
        3-4    0.0007     1402.4
        4-5    0.0003     5164.3
ξ₁ resultante = φ₁ᵀCφ₁/(2ω₁) = 0.170 (= 0.02 + 0.15); los dampers del entrepiso bajo, donde φ_i − φ_j es mayor, necesitan menos c.

  magnitud                     ξ = 2 % con dampers  razón
  u cubierta máx [mm]            109.1        66.4   0.61
  deriva máx [%]                   1.0         0.7   0.69
  cortante basal [kN]            784.7       544.5   0.69

Damper no lineal F = C·sign(v)·|v|^0,5 sobre el SDOF del modo 1 (m_eff, ω₁): ξ_eq según la amplitud u₀
  lineal equivalente para ξ = 0,15: C = 2ξmω = 266 kN·s/m
  u₀ =  10 mm: ξ_eq(α = 0,5) = 0.302
  u₀ =  25 mm: ξ_eq(α = 0,5) = 0.191
  u₀ =  50 mm: ξ_eq(α = 0,5) = 0.135
  u₀ = 100 mm: ξ_eq(α = 0,5) = 0.095
El damper de ley de potencia da más amortiguamiento a amplitudes pequeñas y limita la fuerza máxima a grandes velocidades; el lineal mantiene ξ constante.
```

</details>

#### Isolamento alla base: LRB con isteresi di Bouc-Wen, proprietà del link per ETABS e isolatore a pendolo ad attrito

<details><summary>Output reale di <code>python examples/control_base_isolation_lrb_bouc_wen_hysteresis_etabs_link_and_fps_pendulum.py</code></summary>

```text
LRB Ø800/150 mm, 200 mm de goma: K₂ (goma) = 0.970 MN/m, Q_y (plomo) = 177 kN, K₁ = 9.70 MN/m, D_y = Q_y/(K₁ − K₂) = 20.2 mm
Bouc-Wen a ±150 mm: F_máx = 322 kN, K_eff secante = 2.148 MN/m, energía por ciclo = 88.2 kJ, β_eff = 0.291
Bilineal cerrado: K_eff = K₂ + Q_y/D = 2.148 MN/m, β = 4·Q_y·(D − D_y)/(2π·K_eff·D²) = 0.302

Rubber Isolator para ETABS (W = 2 MN, T = 2,5 s, D_d = 250 mm):
  LinkType           Rubber Isolator
  U2_DOF             Nonlinear
  U2_KE              10053096.4915
  U2_K_eff           1288217.0398
  U2_Yield           100000.0
  U2_PostYieldRatio  0.1
  EffectivePeriod    2.5
  EffectiveDamping   0.1889

FPS W = 2 000 kN, R = 2 m, μ = 0,05, D = 200 mm: K_eff = W(1/R + μ/D) = 1500 kN/m, T_eff = 2.32 s, F_y = μW = 100 kN, β = (2/π)·μ/(μ + D/R) = 0.212 (experimental)
Periodo pendular puro T_iso = 2π√(R/g) = 2.84 s, independiente de la masa; k₂ = W/R = 1.0 MN/m; k₁ = μW/u_y = 50 MN/m
El LRB se afina con geometría (plomo y goma); el FPS con el radio: dos formas de llevar el periodo a 2,5–3 s y añadir 15–30 % de amortiguamiento.
```

</details>

#### Smorzatore a liquido accordato per una torre da 0,3 Hz: profondità dell'acqua secondo Sun-Fujino e il tetto delle acque profonde che rende irraggiungibile una vasca lunga

<details><summary>Output reale di <code>python examples/control_tld_tuned_liquid_damper_tower_sun_fujino_tank_sizing.py</code></summary>

```text
Torre m = 500 t, f₁ = 0.3 Hz; TLD con μ = 2% → masa de agua 10 t

  L [m] f_máx(L) [Hz]  h [m]   h/L f_TLD [Hz] anchura [m] ξ_eff
    1.0         0.498  0.121  0.12     0.3000        82.8  0.05
    1.5         0.407  0.291  0.19     0.3000        22.9  0.05
    2.0         0.352  0.584  0.29     0.3000         8.6  0.05
    2.5         0.315  1.196  0.48     0.3000         3.3  0.05
    3.0         0.288      —     — no alcanzable  (f_target = 0.300 Hz no es alcanzable con L = 3.00 m: el techo de aguas…)

TMD de la misma masa (10 t): f_t = 0.294 Hz, k_t = 34 kN/m, ξ_opt = 0.084
Cuanto más corto el tanque, menos profundo y más ancho: con L = 1 m bastan 12 cm de agua pero hacen falta 83 m de anchura total (varios tanques en paralelo).
La frecuencia del TLD no depende de la masa de agua (solo de L y h): sintonizar y disipar son decisiones separadas, la segunda la dan las pantallas.
```

</details>

### 6. Rischio, ottimizzazione ed elaborati

#### PBEE: curve di fragilità lognormali, curva di pericolosità, perdita attesa annua e modello di perdita FEMA P-58

<details><summary>Output reale di <code>python examples/pbee_fragility_hazard_expected_annual_loss_and_fema_p58_loss_model.py</code></summary>

```text
Fragilidad «Pórtico RC 4 pisos» (EDP = drift): P(DS ≥ ds | deriva)
  deriva [%]    slight  moderate extensive  complete  estado ≥ 50 %
        0.20     0.158     0.008     0.000     0.000      no_damage
        0.50     0.797     0.279     0.003     0.000         slight
        1.00     0.987     0.788     0.083     0.000       moderate
        2.00     1.000     0.986     0.500     0.025      extensive
        3.00     1.000     0.999     0.791     0.125      extensive
        5.00     1.000     1.000     0.967     0.449      extensive

Peligrosidad λ = k₀·IM^(−k): k₀ = 6.7819e-05, k = 2.527; IM(475 años) = 0.257 g, IM(2 475 años) = 0.494 g
  IM = 0.257 g → deriva 1.23 %: coste esperado 102 kUSD, 38 días, P(sin daño) = 0.004
  IM = 0.494 g → deriva 2.37 %: coste esperado 206 kUSD, 73 días, P(sin daño) = 0.000
Pérdida esperada anual EAL = 4.4 kUSD/año (0.73 % del coste de reposición de 600 kUSD al año)

FEMA P-58 / EaRL «SM1_50» (capacidad 226,291 USD): pérdida esperada frente a la deriva
  0.5 % → 0 k 1.0 % → 0 k 2.0 % → 5 k 3.5 % → 87 k 6.5 % → 190 k 10.0 % → 214 k

Servicio tipado: fragilidad lognormal (mediana 0,45 g, β = 0,4): 0.10 g → 0.000, 0.20 g → 0.021, 0.30 g → 0.155, 0.45 g → 0.500, 0.60 g → 0.764, 0.90 g → 0.958
Los parámetros HAZUS son ilustrativos: para un edificio concreto hay que sustituirlos por fragilidades de componentes (FEMA P-58) o derivadas de IDA.
```

</details>

#### Ottimizzazione guidata dai costi: lato della colonna che minimizza calcestruzzo e acciaio rispettando lo spostamento d'interpiano sotto El Centro, e rigidezza minima per iterazione

<details><summary>Output reale di <code>python examples/optimization_cost_driven_column_size_and_minimum_stiffness_for_drift_limit.py</code></summary>

```text
Barrido previo del lado de pilar b (deriva máxima bajo El Centro a 0,30 g y coste de 12 pilares):
  b [m] k piso [MN/m] T₁ [s] deriva [%] coste [kUSD]
   0.25         14.47  0.525       0.97          1.2
   0.30         30.00  0.365       0.36          1.7
   0.35         55.58  0.268       0.22          2.4
   0.40         94.81  0.205       0.11          3.1
   0.50        231.48  0.131       0.04          4.8

Óptimo L-BFGS-B: b = 249 mm → coste 1.2 kUSD, T₁ = 0.527 s, deriva 0.99 % (límite 1 %), V_b = 424 kN, k = 14.34 MN/m, convergió = False en 3 iteraciones
Coste de referencia con b = 0,30 m: 1.7 kUSD; rigidez con b = 0,30 m: 30.00 MN/m

SeismoDyn: Iniciando optimización estructural para deriva límite de 1.0%.
  Iteración 1: k = 1000.00 kN/m -> Max Drift = 3.178%
  Iteración 2: k = 3177.80 kN/m -> Max Drift = 1.613%
  Iteración 3: k = 5124.78 kN/m -> Max Drift = 1.612%
  Iteración 4: k = 8259.60 kN/m -> Max Drift = 1.134%
  Iteración 5: k = 9363.92 kN/m -> Max Drift = 1.137%
  Iteración 6: k = 10643.52 kN/m -> Max Drift = 1.155%
  Iteración 7: k = 12288.83 kN/m -> Max Drift = 1.132%
  Iteración 8: k = 13909.89 kN/m -> Max Drift = 1.028%
  Iteración 9: k = 14302.02 kN/m -> Max Drift = 0.990%
SUCCESS: Rigidez óptima encontrada: 14302.02 kN/m

Rigidez mínima por piso para deriva 1 %: 14.30 MN/m ↔ pilar b = (k·h³/(4E))^¼ = 249 mm (coherente con el óptimo de coste, que se queda en el límite de deriva).
La penalización cuadrática deja el óptimo justo en la restricción activa; con un límite de periodo o de cortante basal el resultado cambiaría. El `convergió = False` es la parada de L-BFGS-B por la línea de búsqueda en el escalón de la penalización, no un fallo: el óptimo coincide con la rigidez mínima iterada.
```

</details>

#### Relazione di calcolo automatica in Markdown e HTML con riepilogo modale, impronta di riproducibilità e allegato di provenienza del pacchetto

<details><summary>Output reale di <code>python examples/report_generator_markdown_with_modal_response_summary_and_provenance_annex.py</code></summary>

```text
Memoria generada: 31 líneas de Markdown, huella DJM-67F328E346E2FDF9; ficheros: ['html', 'markdown']
Extracto:
   # Edificio de oficinas 4 plantas — respuesta sísmica
   _Calc memo generated by SeismoDyn on 2026-12-23 16:47_  
   _Engineer: **J. Murgas**_  
   _Fingerprint: `DJM-67F328E346E2FDF9`_
   | T1 [s] | 0.4835 |
   | Max story drift [%] | 0.497 |
   | Max base shear [kN] | 521.67 |

Anexo de procedencia del paquete: 23 coeficientes con cita confirmada y 29 sin confirmar (dos números, nunca sumados);
  tests citados que no existen: 0; motores que no existen: 0
  anexo en Markdown de 76 líneas; primera línea: ## Anexo de trazabilidad — SeismoDyn
python-docx y markdown no están instalados aquí, así que `save` deja .md y .html (el HTML cae a <pre>); con ellos añade el .docx.
```

</details>

#### Monitoraggio strutturale per variazione delle frequenze: rilevare e graduare un danno al primo piano da un segnale misurato

<details><summary>Output reale di <code>python examples/shm_frequency_shift_damage_detection_five_storey_building.py</code></summary>

```text
Frecuencias sanas [Hz]: [ 1.602  4.675  7.37   9.467 10.798]
Frecuencias con −30 % de rigidez en el piso 1 [Hz]: [ 1.49   4.425  7.133  9.33  10.759]

Frecuencias identificadas en la cubierta (FFT de 40 s a 200 Hz, resolución 0.025 Hz): [1.5   4.425] Hz

  modo f sana [Hz] f medida [Hz] f exacta dañada    D_n  gravedad
     1       1.602         1.500           1.490  0.123      mild
     2       4.675         4.425           4.425  0.104      mild

Peor índice 0.123 → alerta = True, veredicto: Watch - mild stiffness loss detected
El primer modo acusa más el daño en el primer piso (ahí tiene la mayor deformación); la resolución de la FFT (1/T) limita a qué frecuencias se detecta un cambio pequeño.
```

</details>

#### API REST senza server e servizi tipizzati: proprietà di un SDOF, DDBD di un telaio e IDA di un edificio shear-type con TestClient

<details><summary>Output reale di <code>python examples/rest_api_dynamics_sdof_ddbd_ida_testclient_and_typed_services.py</code></summary>

```text
GET  / → 200
   {"name": "SeismoDyn", "tagline": "Dinámica estructural: Newmark, IDA, pushover, DDBD", "endpoints": ["/api/dynamics/ddbd", "/api/dynamics/sdof", "/api/dynamics/ida", "/api/dynamics/frame-earthquake"]}
POST /api/dynamics/sdof → 200
   {"omega_n_rad_s": 14.142135623730951, "frequency_n_Hz": 2.2507907903927653, "period_n_s": 0.44428829381583657, "omega_d_rad_s": 14.124446891825535, "period_d_s": 0.44484469765792767}
POST /api/dynamics/ddbd → 200
   {"warnings": ["AVISO: el espectro no llega a Δd (máximo 151 mm < 185 mm); no hay T_e que cumpla y se toma el inicio de la meseta"], "Vb_base_shear": 701952.2682403808, "Te_effective_period_s": 2.000750187546887, "Ke_effective_stiffness": 3796129.774344964, "delta_d_design_disp": 0.18491261099246936, "Me_effective_mass": 384916.95951931947, "He_effective_height": 9.245630549623469, "xi_eq_equiv_damping": 0.16989672379
POST /api/dynamics/ida → 200
   {"pga_g": [0.1, 0.2, 0.3, 0.5, 0.7, 1.0], "max_drift": [0.0011952433142808643, 0.0023904866285617285, 0.003585729942842558, 0.005976216571404218, 0.00836670319996624, 0.011952433142808435], "collapse_pga_g": null, "n_stories": 3}
   curva IDA: 0.1 g → 0.12 %, 0.2 g → 0.24 %, 0.3 g → 0.36 %, 0.5 g → 0.60 %, 0.7 g → 0.84 %, 1.0 g → 1.20 %; colapso en None g
POST /api/dynamics/sdof sin stiffness → 400
   {"detail": "falta parámetro 'stiffness'"}

compute_modal: periodos [1.06, 0.496, 0.334] s, M_eff [81.4, 14.4, 4.2] %, masa total 450 t
El IDA de la API usa un registro sintético (ruido × envolvente) para no transportar acelerogramas; para un registro real se usa `IncrementalDynamicAnalysis` directamente.
```

</details>

### 7. Eserciziario risolto UPC

#### I 19 esercizi del quaderno *Problems in Structural Dynamics* risolti con il pacchetto e verificati con la guida

<details><summary>Output reale di <code>python examples/upc_problems_in_structural_dynamics_19_exercises_solved.py</code></summary>

```text

========================================================================
UPC 'Problems in Structural Dynamics' - Solucionario SeismoDyn
========================================================================

Exercise 1 - Lateral stiffness formulas (cantilevered columns)
  [OK] Ex.1(a) omega = sqrt(9 EI / m h^3): expected=0.31622776601683794, computed=0.31622776601683794, err=0.00%
  [OK] Ex.1(b) k = 24 EI / h^3: expected=26666.666666666668, computed=26666.666666666668, err=0.00%
  [OK] Ex.1(c) k formula: expected=176666.6666666667, computed=176666.6666666667, err=0.00%

Exercise 2 - Portal frame T=0.9 s -> k, diameter, T new
  [OK] Ex.2(a) k = 487 kN/m (with g=10): expected=487000.0, computed=487387.87165873375, err=0.08%
  [OK] Ex.2(b) D ~ 1.6 cm: expected=0.016 m, computed=0.016145083746741545 m, err=0.91%
  [OK] Ex.2(c) T_new ~ 0.37 s: expected=0.37 s, computed=0.3674234614174767 s, err=0.70%

Exercise 3 - Rayleigh's method, several boundary conditions
  [OK] Ex.3(a) omega = 10.95/l^2 sqrt(EI/rho A): expected=108.20918868388674 rad/s, computed=108.25317547305482 rad/s, err=0.04%
  [OK] Ex.3(c) omega = 4.47/l^2 sqrt(EI/rho A): expected=44.17306606547705 rad/s, computed=44.19417382415922 rad/s, err=0.05%

Exercise 4 - Bridge log decrement
  [OK] Ex.4 zeta: expected=0.0128, computed=0.012806449677106311, err=0.05%
  [OK] Ex.4 T: expected=0.15 s, computed=0.15 s, err=0.00%

Exercise 5 - Portal Ex.2(a) under harmonic 2 m/s^2 acceleration
  [OK] Ex.5 Tg=0.1s u0: expected=0.0005 m, computed=0.0005127799042583524 m, err=2.56%
  [OK] Ex.5 Tg=0.9s u0: expected=0.41 m, computed=0.4064379710559133 m, err=0.87%
  [OK] Ex.5 Tg=0.9s a0: expected=20.0 m/s^2, computed=19.80929376742356 m/s^2, err=0.95%
  [OK] Ex.5 Tg=5.0s u0: expected=0.042 m, computed=0.043286550232481645 m, err=3.06%
  [OK] Ex.5 Tg=5.0s a0: expected=0.066 m/s^2, computed=0.06835538026919623 m/s^2, err=3.57%

Exercise 6 - 100 m building, helicopter impact
  [OK] Ex.6 u_top ~ 8 cm: expected=0.08 m, computed=0.07806549958657466 m, err=2.42%

Exercise 7 - Building hit by sharp wind gust
  [OK] Ex.7 u_max ~ 2.5 cm: expected=0.025 m, computed=0.0238136444429382 m, err=4.75%

Exercise 8 - Mass-on-cable, free fall + vibration
  [OK] Ex.8 u_max formula reproducible: expected=0.019907188823063013 m, computed=0.019907188823063013 m, err=0.00%

Exercise 9 - Moving point load 1 kN at 10 m/s on simple beam
  [OK] Ex.9 omega ~ 3.16 rad/s: expected=3.16 rad/s, computed=3.2274861218395143 rad/s, err=2.14%
  [OK] Ex.9 H ~ 1.11: expected=1.11, computed=1.1061946902654867, err=0.34%
  [OK] Ex.9 u_max ~ 0.5 cm: expected=0.005 m, computed=0.004828974253104281 m, err=3.42%

Exercise 10 - Aerobic floor
  [OK] Ex.10 u_max ~ 7 mm: expected=0.007 m, computed=0.006952163184327706 m, err=0.68%

Exercise 11 - Pneumatic hammer on plate
  [OK] Ex.11 impulse amplitude OK: expected=2.7631066509009607e-05 m, computed=2.7631066509009607e-05 m, err=0.00%
  [OK] Ex.11 F_eq positive: expected=True, computed=True, err=0.00%

Exercise 12 - Rail bridge, train of point loads
  [OK] Ex.12 omega > 0: expected=True, computed=True, err=0.00%

Exercise 13 - Ramp load to value P in t0
  [OK] Ex.13 DAF for t0=0.5T positive: expected=True, computed=True, err=0.00%
  [OK] Ex.13 DAF for t0=2.0T positive: expected=True, computed=True, err=0.00%

Exercise 14 - Distributed moving load (placeholder)
  [OK] Ex.14 bridge omega positive: expected=True, computed=True, err=0.00%

Exercise 15 - Two-storey building
  [OK] Ex.15(a) omega1: expected=10.0 rad/s, computed=9.999999999999998 rad/s, err=0.00%
  [OK] Ex.15(a) omega2: expected=24.5 rad/s, computed=24.49489742783178 rad/s, err=0.02%
  [OK] Ex.15(b) Ritz linear omega1: expected=10.4 rad/s, computed=10.44465935734187 rad/s, err=0.43%

Exercise 16 - Two-storey + helicopter impulse at top
  [OK] Ex.16(a) u_top both modes ~ 15 cm: expected=0.15 m, computed=0.15265986323710906 m, err=1.77%

Exercise 17 - Three-storey building
  [OK] Ex.17(a) Ritz linear omega1: expected=5.9 rad/s, computed=5.940885257860046 rad/s, err=0.69%
  [OK] Ex.17(b) Ritz 2-modes omega1: expected=5.9 rad/s, computed=5.930449735775955 rad/s, err=0.52%
  [OK] Ex.17(b) Ritz 2-modes omega2: expected=12.8 rad/s, computed=12.838604516513264 rad/s, err=0.30%

Exercise 18 - Three-storey building, design-spectrum
  [OK] Ex.18 cumulative meff > 95%: expected=True, computed=True, err=0.00%
  [OK] Ex.18 base shear positive: expected=True, computed=True, err=0.00%

Exercise 19 - Regular 3-storey w/EC8 inelastic
  [OK] Ex.19(a) T1 > 0: expected=True, computed=True, err=0.00%
  [OK] Ex.19(b) base shear positive: expected=True, computed=True, err=0.00%
  [OK] Ex.19(d) peak top disp positive: expected=True, computed=True, err=0.00%

========================================================================
Resumen: 40/40 checks OK
========================================================================
```

</details>

## Verifica

- Soluzioni in forma chiusa di dinamica (Chopra): vibrazione libera, armonica, gradino, impulsi, decremento logaritmico, bilancio energetico, invarianti modali (ortogonalità, massa efficace = massa totale) in `tests/test_golden_closed_form_dynamics.py`, `test_golden_step_response_and_energy.py`, `test_golden_structural_dynamics.py`, `test_mdof_modal_invariants.py`.
- Oracoli analitici della EN 1998-1 (plateau 2,5·S·a_g, rami 1/T e 1/T², η) e schede risolte del master (W00002, W00021, W00046) in `test_golden_ec8_analytic_oracles.py` e `test_golden_fichas_master.py`; i 19 esercizi UPC superano 40 verifiche su 40.
- Correzioni della 5.6.1, ognuna con il proprio test: le altezze predefinite di `story_drifts` sono in metri (prima 3000 «mm» rendevano lo spostamento d'interpiano mille volte più piccolo nell'IDA, in `run_parallel` e in `services.run_ida`); lo spettro in spostamento dell'EC8 nel DDBD è costante per T > T_D (prima decadeva come 1/T² e l'adattamento di T_e non poteva superare T_D); `design_tld` rifiuta una frequenza oltre il tetto delle acque profonde invece di saturare a h = 5L e dichiararla accordata (`test_drift_units_si_default.py`, `test_ddbd_spectrum_plateau_and_tld_reachability.py`, `test_tld.py`).
- `tests/test_examples.py` esegue i 35 esempi come sottoprocessi con un tempo limite su ubuntu e windows × Python 3.11–3.13; ogni esempio stampa la verifica in forma chiusa o di riferimento accanto al risultato numerico.

## Limitazioni

- `design_spectrum("AU", …)` (AS 1170.4) usa dalla 5.6.2 il C_h(T) della Tabella 6.4 per le cinque classi Ae-Ee (prima Ae, Be ed Ee si discostavano) e una classe sconosciuta solleva `ValueError` (prima diventava Be senza avviso). Le espressioni della tabella sono tratte dalla guida di RAM Structural System, fonte secondaria: la norma non è stata consultata. `groundmotions` 1.3.1 usa la stessa tabella. Il ramo US ricava S_S = 1,5·a_g e S_1 = 0,6·a_g: serve a confrontare forme, non a ottenere l'accelerazione di progetto di un sito. `ec8_elastic_spectrum` restituisce g e `design_spectrum` restituisce m/s² già divisi per q o R: due convenzioni diverse.
- Dalla 5.6.3, `design_spectrum("EU"/"SG", …)` con q > 1 dà lo spettro di progetto di §3.2.2.5 (2/3·a_g·S a T = 0 e minimo β·a_g, β = 0,2 di default), non quello elastico diviso per q; copre solo il Tipo 1. `design_spectrum("CO", …)` interpola Fa e Fv dalle Tabelle A.2.4-3 e A.2.4-4. Il ramo ascendente della NSR-10 (T < T₀) vale solo nell'analisi dinamica per modi diversi dal fondamentale (A.2.6.1.3).
- `StoryDriftAuditor.extract_from_sap2000` è stato verificato con SAP2000 26.0.0 in casi statici lineari, non con altre versioni né altri tipi di caso. Rifiuta combinazioni, casi con spettro di risposta, a più passi o senza spostamento, e nodi con assi locali ruotati. `R_factor` si applica solo se gli spostamenti derivano da forze già divise per R.
- `MDOFSystem.perform_nonlinear_pushover` vale solo per edifici a taglio con piani elastoplastici perfetti: il primo piano che snerva forma il meccanismo e la curva resta piatta, senza P-Delta né incrudimento. `ModalResponseSpectrumAnalysis` e `IncrementalDynamicAnalysis` richiedono un GDL laterale per piano e rifiutano i telai di `FrameAssembler`, le cui masse modali sono corrette dalla 5.6.3.
- `design_ddbd` scala il profilo in modo che il massimo spostamento d'interpiano sia quello obiettivo. Non applica il fattore dei modi superiori ω_θ né la forza aggiuntiva in copertura, e i profili di parete e duale sono parabole semplificate. Senza `ag_g` usa 0,30 g e lo segnala.
- L'IDA degli edifici (`IncrementalDynamicAnalysis`, `run_ida_isolated`) è lineare: la curva IM–EDP è una retta e il «collasso» è il superamento della soglia di spostamento d'interpiano (4 %), non un'instabilità. L'unico modello non lineare è l'oscillatore bilineare; il metodo N2 riceve la curva di capacità già calcolata.
- Con il passo della registrazione (dt = 0,02 s, 22 campioni per periodo a T = 0,44 s) Newmark ad accelerazione media dà picchi più alti del 3 % e Wilson-θ del 7 %; per gli spettri di risposta usa `zoh_response_spectrum` (esatto per a_g lineare a tratti) o dt ≤ T/100. Le differenze centrali divergono se dt > T/π del modo più rigido.
- `SignalProcessor.apply_butterworth_filter` e `baseline_correction` agiscono sull'accelerazione; il solo passa-banda non dà spostamenti fisici (la doppia integrazione amplifica il residuo a bassa frequenza). L'esempio applica la correzione della linea di base anche alla velocità; il pacchetto non ha questa funzione.
- `design_tld` usa la teoria lineare delle acque basse con smorzamento efficace fisso a 0,05 (schermi presupposti): la frequenza deriva da (L, h) e la dissipazione non si calcola. Il TMD di `control.tmd` è lineare e di Den Hartog; la variante sismica di Sadek è in `systems.tmd.design_tmd`.
- Le fragilità predefinite sono quelle HAZUS per telai in calcestruzzo e le funzioni di conseguenza sono in dollari di riferimento; la curva di pericolosità è un adattamento a legge di potenza su due punti. Servono a confrontare alternative, non a stimare il valore di un edificio.
- L'allegato di provenienza dichiara 23 coefficienti con citazione confermata e 29 non confermati; `services.report` genera Markdown e HTML, e .docx solo se è installato `python-docx`.
- L'API REST calcola l'IDA con una registrazione sintetica (rumore × inviluppo) per non trasportare accelerogrammi; per una registrazione reale si usa direttamente `IncrementalDynamicAnalysis`. La dashboard Streamlit (`app/`) e il predittore con scikit-learn (extra `ml`) non sono coperti dagli esempi.
- `CostOptimizer` usa una penalità quadratica e L-BFGS-B può restituire `converged = False` fermandosi sul gradino della penalità anche se l'ottimo coincide con la rigidezza minima iterata.

## Norme e riferimenti

- EN 1998-1:2004 §3.2.2.2 (spettro elastico e η), §4.3.3.2.2 (forza laterale), §4.3.3.3 (SRSS/CQC), Allegato B (N2); ASCE/SEI 7-22 §11.4, §12.8, §13.3 e cap. 17; NSR-10 Titolo A (A.2.6, A.4.2, A.6); AS 1170.4 (non validata).
- Chopra, A. K., *Dynamics of Structures*, capp. 2–7, 10–14 e 17; Clough e Penzien, *Dynamics of Structures*; Newmark (1959); Wilson, Farhoomand e Bathe (1973).
- Fajfar, P. (2000), A nonlinear analysis method for performance-based seismic design, *Earthquake Spectra* 16(3); Vamvatsikos e Cornell (2002), Incremental dynamic analysis, *EESD* 31(3); Priestley, Calvi e Kowalsky (2007), *Displacement-Based Seismic Design of Structures*.
- Den Hartog (1956), *Mechanical Vibrations*; Sadek, Mohraz, Taylor e Chung (1997), A method of estimating the parameters of tuned mass dampers for seismic applications, *EESD* 26; Sun, Fujino et al. (1992), modello di TLD rettangolare; Wen (1976), modello di Bouc-Wen; Zayas, Low e Mahin (1990), FPS.
- Arias (1970), intensità; Trifunac e Brady (1975), durata significativa; Boore (2003), simulazione stocastica a sorgente puntiforme; Saragoni e Hart (1974), inviluppo; Boore (2001), correzione della linea di base.
- HAZUS-MH MR4 (fragilità), FEMA P-58 (perdite), Cornell, Jalayer, Hamburger e Foutch (2002); ASCE 41 (stati IO/LS/CP).
- UPC, Master in Ingegneria Strutturale e delle Costruzioni: quaderno *Problems in Structural Dynamics* (19 esercizi) e schede W00002, W00021 e W00046.

## Licenza

MIT. Vedi [LICENSE](LICENSE).

---

Parte di **Loadpath**, la raccolta di librerie strutturali open source di [Jesús Murgas](https://github.com/jmurgass99).
