# Seconda suite di benchmark

Questa suite usa **CPU**: i thread sono quelli Julia/ParallelStencil, mentre i
processi sono rank MPI. Misura i tre file attuali in `src/` senza modificarli.
Il caso è sempre `circular_dam_break`, con `initialize_circular_dam_break!` e i
parametri di `scripts/parameters.jl`, incluso il fondale. Nessuna visualizzazione.
Entrambi i solver paralleli usano MPI anche con un solo rank; il communication
hiding è disattivato per mantenere una configurazione unica e semplice.
I thread Julia non sono una risorsa di calcolo equivalente sulle GPU: questi
cinque esperimenti non sono benchmark CUDA.

Il target è **Daint GH200, CPU NVIDIA Grace ARM**: il job seleziona i nodi con
`--constraint=gpu`, ma `USE_GPU=false` è imposto sia nel job sia nel driver Julia.
`gpu` descrive il nodo da allocare, non il backend del solver. Il driver rifiuta
architetture diverse da ARM aarch64; questo controllo da solo non identifica il
modello Grace: il tipo di nodo è determinato dall'esecuzione su Daint GH200.
Slurm sceglie il nodo fisico; non si forza un hostname specifico. Tutti i punti
del job predefinito girano sullo stesso nodo esclusivo. Il modello CPU e la
topologia sono salvati in `hardware.txt`; il log Slurm registra per ogni rank
hostname, thread e lista dei core consentiti, oltre alla versione Julia e MPI.

## File e utilizzo

- `suite.slurm`: lancia tutti i punti in sequenza, senza esecuzioni concorrenti.
- `benchmark.jl`: carica un solo solver per processo Julia e scrive le misure CSV.
- `plot.py`: produce i cinque grafici, ciascuno in PNG e PDF, e `summary.csv`.

Dalla root del repository su ALPS, dopo aver preparato l'ambiente Julia e MPI
compatibile con `srun` come per gli altri job del progetto:

```bash
sbatch --account=<account> benchmarks/second_benchmarks/suite.slurm
```

Aggiungere la partizione se richiesta dalla propria allocazione Daint.
Lo script usa `--uenv=julia/26.3:v1 --view=juliaup`, già disponibile nella
sessione Daint utilizzata per questo progetto. Si possono cambiare con
`JULIA_UENV` e `JULIA_VIEW`, mantenendoli uguali tra job da confrontare.
Non installa pacchetti e non esegue automaticamente la suite numerica dei test.

I dati vanno in `benchmarks/second_benchmarks/results/<job-id>/samples.csv`.
La cartella contiene solo risultati e metadati delle misure: configurazione
Slurm, commit, stato Git e informazioni hardware. Gli script e il progetto
Julia rimangono nelle rispettive posizioni nel repository.
Usare un checkout pulito per identificare senza ambiguità il codice misurato.
Ogni job ha la propria cartella; un CSV già presente non viene riutilizzato.

Per i grafici basta Python con Matplotlib, anche sul proprio computer:

```bash
python -m pip install matplotlib
python benchmarks/second_benchmarks/plot.py benchmarks/second_benchmarks/results/<job-id>/samples.csv
```

Output in `results/<job-id>/plots/`; `--out <cartella>` cambia destinazione.
Il plotter richiede una suite completa, rifiuta campioni mancanti/duplicati e
controlla che i due solver abbiano le stesse griglie e risorse. Non mescolare
CSV di job o macchine differenti. `results/` è ignorata da Git.

## I cinque esperimenti

| Grafico | Risorse | Griglia globale predefinita | Ordinata |
| --- | --- | --- | --- |
| `size` | Serial, base, v1; 1 rank e 1 thread | N×N, N = 128, 256, 512, 1024, 2048 | Runtime di 100 passi [s] |
| `strong_threads` | Base e v1; 1 rank, 1/2/4/8 thread | 1024×1024 fissa | Speedup |
| `strong_mpi` | Base e v1; 1/2/4 rank, **4 thread per rank** | 1024×1024 fissa | Speedup |
| `weak_threads` | Base e v1; 1 rank, 1/2/4/8 thread | 512² celle × thread | Efficienza [%] |
| `weak_mpi` | Base e v1; 1/2/4 rank, **4 thread per rank** | 512² celle × rank | Efficienza [%] |

Lo strong scaling MPI così definito ha senso: ogni processo dispone sempre di
4 thread, quindi le risorse totali sono 4, 8, 16 core. Il baseline è **1 rank
con 4 thread**, non 1 rank con 1 thread. Permette di confrontare la decomposizione
a slab del base con quella cartesiana 2D di v1. `FIXED_THREADS=1` permette invece
di isolare lo scaling MPI senza parallelismo interno al rank.

Per il weak scaling conta il numero totale di celle fisiche, esclusi gli halo.
Si fattorizza il numero di worker in due interi il più possibile vicini:
con 1/2/4/8 worker le griglie sono 512×512, 512×1024, 1024×1024, 1024×2048.
Le celle per thread, oppure per rank a thread fissi, restano esattamente costanti.
Il lavoro sugli halo e la forma dei blocchi locali possono cambiare: è una parte
del costo delle due diverse decomposizioni, non lavoro utile tenuto costante.
La griglia globale è uguale per i due solver a ogni punto.
Il dominio fisico rimane 20×20: aumentando la risoluzione cambia il passo CFL.
Per questo si usa sempre lo **stesso numero di passi**, non lo stesso tempo
fisico finale. La suite misura il costo computazionale dei passi.

## Misurazione e dispersione

Per ogni configurazione parte un nuovo processo Julia, che riusa i buffer per:

1. Due run complete di warm-up, scartate.
2. Sette run misurate. Ogni run riparte dallo stato iniziale, esegue 10 passi
   di warm-up esclusi dal timer, poi cronometra 100 passi.

I valori predefiniti sono `WARMUP_RUNS=2`, `WARMUP_STEPS=10`, `REPEATS=7`,
`STEPS=100`. Anche le due run scartate eseguono 10+100 passi. Il timer comprende
`compute_timestep` e `step!`, quindi CFL, riduzioni e scambi MPI. Esclude avvio
Julia, compilazione riscaldata dalle run precedenti, allocazione iniziale,
reset, I/O, diagnostica e barriera iniziale. Si sincronizza prima del timer;
il tempo MPI è il **massimo tra i tempi dei rank**, senza barriera finale
cronometrata. GC viene invocato prima del timer, ma rimane abilitato durante
la misura. BLAS e OpenMP sono limitati a un thread per evitare oversubscription.
Ogni run controlla profondità minima positiva/finita e deriva relativa del volume
inferiore a 1e-10; questi controlli non sostituiscono i test numerici del progetto.

Ogni riga CSV è una ripetizione, non un singolo passo. `runtime_s` è il tempo
dei 100 passi; per il tempo per passo basta dividerlo per `steps`.
I grafici mostrano **mediana e intervallo interquartile [Q25,Q75]**, con una fascia
colorata piena e trasparente (`fill_between`). I quartili usano interpolazione
lineare inclusiva. Non si rimuovono outlier. La fascia descrive dispersione,
non è un intervallo di confidenza. Le ripetizioni sono nello stesso job/processo;
non stimano la variabilità tra allocazioni diverse.

- Strong scaling: `S(p) = mediana(T_baseline) / mediana(T_p)`; ideale `S(p)=p`.
- Weak scaling: `E(p) = 100 * mediana(T_baseline) / mediana(T_p)`; ideale 100%.

Ogni solver ha il proprio baseline. Per le fasce dei rapporti si tiene fisso
il baseline mediano e si usano `[T_baseline/Q75, T_baseline/Q25]` (×100 nel weak).
La fascia non propaga l'incertezza del baseline. `summary.csv` conserva mediana,
Q25 e Q75 dei **tempi originali** per ogni configurazione.

## Risorse e personalizzazione

Il job predefinito riserva un nodo esclusivo completo, richiedendo 1 task con
288 CPU e tutta la memoria del nodo. Questa è la prenotazione dell'hardware:
ogni `srun` imposta poi autonomamente rank e thread della singola misura.
I singoli step usano solo le CPU necessarie e fissano l'affinità ai core.
Il limite temporale iniziale è
un'ora, da adeguare dopo le prime misure.
Non avendo eseguito la suite, non è una stima della durata.
Lo scaling MPI predefinito è **intra-nodo**: non misura la rete fra nodi.

Per misurare anche comunicazioni inter-nodo si può fare un job separato con
un rank per nodo, lasciando identiche le altre impostazioni:

```bash
sbatch --account=<account> --nodes=4 --ntasks=4 --ntasks-per-node=1 --cpus-per-task=8 benchmarks/second_benchmarks/suite.slurm
```

Gli step usano da 1 al numero di nodi allocati; con un task per nodo, aumentando
i rank si aumentano i nodi. Tenere distinti i risultati intra/inter-nodo.
Una possibile personalizzazione della suite:

```bash
export SIZES="128 256 512 1024"
export THREAD_COUNTS="1 2 4 8"
export RANK_COUNTS="1 2 4"
export FIXED_THREADS=1 STRONG_N=2048 WEAK_N=512
export STEPS=200 REPEATS=9
sbatch --account=<account> benchmarks/second_benchmarks/suite.slurm
```

Entrambe le liste di risorse devono contenere 1 e almeno due punti distinti per
i grafici. La verifica delle risorse controlla separatamente che un processo
con il massimo numero di thread stia in un nodo e che ogni punto MPI con
`FIXED_THREADS` stia nei core allocati. Non moltiplica i massimi dei due sweep.
Il solver base richiede `ny` divisibile per i rank: lo script controlla questo
vincolo prima di lanciare i benchmark. Con potenze di due nelle liste e `WEAK_N`
potenza di due sufficientemente grande si evitano problemi di divisibilità.
Non cambiare numero di passi tra punti dello stesso confronto. Se i tempi sono
troppo brevi o rumorosi, aumentare `STEPS` per l'intera suite; per verificare che
il warm-up basti, confrontare job separati con warm-up più lungo.

### Campagna estesa su un nodo Grace-Hopper

Ogni nodo Daint GH200 ha quattro CPU Grace da 72 core (288 core complessivi).
La configurazione seguente esplora fino a 72 thread su un processo e poi fino
a 64 processi con 4 thread ciascuno, fino a 256 core. La distribuzione `block:block`
con affinità ai core cerca di mantenere vicini i core di ciascun rank; verificare
il posizionamento effettivo nelle righe `placement` del log e in `hardware.txt`.
Non si assume che un rank corrisponda necessariamente a un socket senza questo
controllo. Nel weak scaling dei thread la griglia più grande ha 512²×72 celle.

```bash
export SIZES="128 256 512 1024 2048 4096"
export THREAD_COUNTS="1 2 4 8 16 32 64 72"
export RANK_COUNTS="1 2 4 8 16 32 64"
export FIXED_THREADS=4
export STRONG_N=4096 WEAK_N=512
export WARMUP_RUNS=2 WARMUP_STEPS=20
export STEPS=200 REPEATS=9

sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 --nodes=1 \
    --ntasks=1 --cpus-per-task=288 --exclusive --mem=0 --time=04:00:00 \
    benchmarks/second_benchmarks/suite.slurm
```

Le quattro ore sono un limite richiesto, non una durata misurata; adeguarlo ai
limiti dell'account e ai primi tempi osservati. La suite non è stata eseguita.
Usare gli stessi Project/Manifest e la stessa versione Julia per tutta la
campagna; non eseguire `Pkg.update()` tra job confrontati.
La prenotazione `1×288` non limita i benchmark a un processo: gli step possono
ridistribuire i core in `1×72`, `64×4` o altre configurazioni che rientrano
nel nodo. Gli step sono sequenziali, quindi i due massimi non si sommano.
Le CPU riservate restano 288 anche nelle fasi che ne usano meno. Cambiare gli
`export` cambia gli step, non la prenotazione del nodo. Non usare
`--ntasks=64 --cpus-per-task=72`: richiederebbe 4608 core.

Fonti hardware: [Daint](https://docs.cscs.ch/clusters/daint/) e
[Alps hardware](https://docs.cscs.ch/alps/hardware/).

## Valutazione dei vecchi benchmark

I file effettivi si trovano in `benchmarks/first_benchmarks/` (plurale).
La valutazione seguente è statica: nessun vecchio o nuovo codice è stato eseguito.

La misura precedente ha una base sensata: dieci passi di warm-up, nessuna
visualizzazione, sincronizzazione backend, barriera iniziale e massimo dei tempi
MPI; include sia CFL sia evoluzione. Le griglie nei CSV sono globali e i
confronti di strong scaling conservano griglia e numero di passi.
I risultati sono **plausibili come osservazioni preliminari**, non verificati
sull'hardware e non sufficienti per conclusioni robuste:

- CPU 512²: 4 thread danno circa 2.88× rispetto a 1; 2 rank circa 1.92×.
- GPU 1024²: 4 GPU danno circa 0.555×, quindi sono più lente di una;
  con hiding circa 0.488×. È compatibile con comunicazioni dominanti su griglie
  piccole, ma un solo campione non dimostra la causa.
- GPU 8192²: 4 GPU danno circa 3.045×, con hiding circa 3.330×
  (76.1% e 83.2% di efficienza). È compatibile con un miglior rapporto
  calcolo/comunicazione su problemi grandi.

Limiti: una sola misura per configurazione, nessun IQR, solo pochi punti,
nessun weak scaling e nessun confronto con il seriale originale. I campioni
GPU piccoli durano soltanto circa 31–63 ms dopo il warm-up; il rumore va
quantificato. I CSV storici non registrano commit, macchina, binding o versione
del solver: non è possibile ricostruire con certezza l'implementazione misurata.
`T_eff` è un throughput **effettivo** basato su un conteggio minimo dei campi,
non banda DRAM misurata; sui rank è aggregato, non per GPU.

Compatibilità attuale: `first_benchmarks/benchmark.jl` usa ancora le API attuali
di base/v1 e i suoi `include` risolvono correttamente; non è quindi tutto rotto.
Invece `slurm/benchmark.slurm` cerca `benchmarks/benchmark.jl` e
`benchmarks/compare_benchmarks.jl`, che non esistono più in quelle posizioni.
Anche i link/comandi benchmark nel README principale puntano ai vecchi percorsi.
Il vecchio comparatore legge i CSV storici senza colonna solver assumendo base,
ma vuole un solo campione baseline e non gestisce ripetizioni statistiche.
I job `cpu.slurm`, `gpu.slurm`, `mpi_gpu.slurm` puntano ancora a script esistenti:
sono driver di simulazione, non una suite statistica di benchmark.
Questi file storici e `src/` sono lasciati invariati.
