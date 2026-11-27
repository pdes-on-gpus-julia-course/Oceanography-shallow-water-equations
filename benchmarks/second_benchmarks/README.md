# Seconda suite di benchmark

Questa suite usa **CPU**: i thread sono quelli Julia/ParallelStencil, mentre i
processi sono rank MPI. Supporta serial, base, v1 e v2 in `src/` senza modificarli.
Il caso è sempre `circular_dam_break`, con `initialize_circular_dam_break!` e i
parametri di `scripts/parameters.jl`, incluso il fondale. Nessuna visualizzazione.
Tutti i solver paralleli usano MPI anche con un solo rank; il communication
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

- `extend_v2.slurm`: misura solo i punti v2 mancanti, copiando il protocollo dai CSV storici.
- `plan_extension.py`: prepara il piano incrementale; non esegue Julia o Slurm.
- `merge_samples.py`: crea un nuovo CSV combinato con provenienza, senza sostituire gli originali.
- `suite.slurm`: suite completa (serial, base, v1, v2), con punti sequenziali.
- `run_case.sh`: impostazioni di lancio comuni a suite completa e incrementale.
- `benchmark.jl`: carica un solo solver per processo Julia e scrive le misure CSV.
- `plot.py`: legge uno o più CSV compatibili e produce cinque grafici, PNG/PDF, e `summary.csv`.
- `benchmark_data.py`: lettura, controlli e provenienza condivisi dagli strumenti Python.

## Aggiungere v2 ai risultati già misurati

I dati originali in `results/5463815/`, inclusi i grafici, vengono conservati.
Per la nuova campagna lanciare **solo** questo job dalla root del repository:

```bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
    benchmarks/second_benchmarks/extend_v2.slurm
```

Il default legge `results/5463815/samples.csv` e pianifica **36 configurazioni v2**:
6 dimensioni, 8 punti per ciascuno dei due esperimenti thread e 7 punti per
ciascuno dei due esperimenti MPI. Produce 324 campioni misurati, senza rieseguire
serial/base/v1. Copia esattamente griglie, rank, thread e protocollo dal CSV:
**200 passi, 20 passi di warm-up, 2 run scartate, 9 ripetizioni**.
Strong scaling su 4096²; weak scaling con 512² celle per worker;
MPI con 4 thread per rank. Backend CPU, MPI anche a un rank, hiding disattivato.
Usa lo stesso driver e le stesse opzioni `srun` della suite completa.
Il job riserva un nodo GH200 esclusivo, 288 CPU, con limite di quattro ore;
questo limite non è una stima della durata di v2.

Il nuovo CSV va in `results/<nuovo-job-id>/samples.csv`; vengono salvati anche
`cases.tsv`, il relativo JSON con input/hash e protocollo, hardware, metadati
Slurm/Git e hash dei sorgenti/Project/Manifest. Le directory dei job non vengono
riutilizzate. Non installa dipendenze e non avvia test numerici.
Per pianificare e combinare servono Python 3.6 o successivo e la sola libreria
standard. Matplotlib (3.3 o successivo) serve solo a generare i grafici.
I quartili inclusivi sono calcolati con la stessa interpolazione di
`statistics.quantiles(..., method="inclusive")`, anche su Python 3.6/3.7 dove
quella funzione non esiste. Tutti i comandi assumono la root del repository.

Per installare le dipendenze grafiche dal file del progetto, usare
`python3 -m pip install -r requirements.txt` (con `-r`). Attivare un venv non
cambia la versione Python con cui è stato creato.

Prima di misurare confronta CPU/topologia, uenv/view e numero di nodi con i
metadati storici. Mantenere anche la stessa versione Julia/MPI e Project/Manifest:
il CSV storico non permette di verificarne automaticamente tutte le versioni.
Non eseguire `Pkg.update()` fra le campagne. Un job su un nuovo nodo dello
stesso tipo resta una misura di una diversa allocazione: la dispersione fra
allocazioni non è stimata dalle ripetizioni interne al singolo job.

Dopo il job, combinare gli originali e i nuovi campioni in una **nuova** destinazione
(sostituire `NEW_JOB_ID`):

```bash
python benchmarks/second_benchmarks/merge_samples.py \
    benchmarks/second_benchmarks/results/5463815/samples.csv \
    benchmarks/second_benchmarks/results/NEW_JOB_ID/samples.csv \
    --out benchmarks/second_benchmarks/results/comparison_v2/samples.csv

python benchmarks/second_benchmarks/plot.py \
    benchmarks/second_benchmarks/results/comparison_v2/samples.csv
```

Il CSV combinato contiene 1026 righe di campioni e ha un sidecar
`samples.csv.provenance.json` con hash e origine dei dati. I nuovi grafici sono
in `results/comparison_v2/plots/`, con v2 in verde; i grafici storici rimangono
invariati. In alternativa si possono passare direttamente più CSV a `plot.py`,
specificando `--out` con una directory nuova. Il plotter rifiuta di sovrascrivere
una directory esistente; per una nuova revisione scegliere un altro nome.

Per estensioni successive si possono passare al job più CSV disgiunti:

```bash
EXPERIMENTS="strong_threads weak_threads" sbatch --uenv-passthrough=ignore \
    --account=pde-on-gpu-2026 benchmarks/second_benchmarks/extend_v2.slurm \
    benchmarks/second_benchmarks/results/5463815/samples.csv
```

Questo esempio misura solo i due esperimenti thread. Un job successivo con il
CSV storico **e** quello appena prodotto salta tutte le configurazioni v2 già
complete e misura le altre. Si può anche usare un singolo CSV già combinato.
Non passare insieme un CSV combinato e gli originali già inclusi: i duplicati
sono rifiutati. Non unire ripetizioni di campagne diverse dello stesso punto.
I gruppi incompleti o con protocollo differente sono rifiutati, senza correggere
o riscrivere i dati. Non interpoliamo punti e non generiamo misure mancanti.

Se un job precedente ha completato solo la prima configurazione (nove campioni
128×128), conservarne il CSV e passarlo insieme a quello storico al nuovo job:

```bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
    benchmarks/second_benchmarks/extend_v2.slurm \
    benchmarks/second_benchmarks/results/5463815/samples.csv \
    benchmarks/second_benchmarks/results/PREVIOUS_V2_JOB_ID/samples.csv
```

Il nuovo piano conterrà le altre 35 configurazioni. Per il confronto finale
passare a `merge_samples.py` tutti e tre i CSV disgiunti. Il ciclo legge il
piano su un descrittore separato; `srun` ha input disabilitato e non può
consumare le righe successive. Il job controlla anche il conteggio finale e
stampa `Completed N/N configurations` solo dopo aver lanciato tutto il piano.

Per una pianificazione senza prenotare risorse:

```bash
python benchmarks/second_benchmarks/plan_extension.py \
    benchmarks/second_benchmarks/results/5463815/samples.csv --out cases_v2.tsv
```

## Suite completa per campagne future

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
Il plotter richiede tutti i cinque esperimenti, rifiuta campioni mancanti/duplicati
e controlla che i solver presenti in ciascun grafico abbiano le stesse griglie
e risorse. Accetta job distinti con protocollo compatibile, verifica hardware,
uenv e numero di nodi quando registrati e salva gli input in `sources.json`.
`SOLVERS="serial base v1 v2"` è il default della suite completa; permette di
selezionare i solver per campagne future. Per estendere i dati attuali usare
il job incrementale sopra, che ricava il protocollo storico anziché i default.

## I cinque esperimenti

| Grafico | Risorse | Griglia globale predefinita | Ordinata |
| --- | --- | --- | --- |
| `size` | Serial, base, v1, v2; 1 rank e 1 thread | N×N, N = 128, 256, 512, 1024, 2048 | Runtime di 100 passi [s] |
| `strong_threads` | Base, v1, v2; 1 rank, 1/2/4/8 thread | 1024×1024 fissa | Speedup |
| `strong_mpi` | Base, v1, v2; 1/2/4 rank, **4 thread per rank** | 1024×1024 fissa | Speedup |
| `weak_threads` | Base, v1, v2; 1 rank, 1/2/4/8 thread | 512² celle × thread | Efficienza [%] |
| `weak_mpi` | Base, v1, v2; 1/2/4 rank, **4 thread per rank** | 512² celle × rank | Efficienza [%] |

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
La griglia globale è uguale per tutti i solver a ogni punto.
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
Questo limite non è una stima della durata della suite aggiornata con v2.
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
limiti dell'account e ai primi tempi osservati. Questa configurazione corrisponde
alla campagna storica 5463815 per serial/base/v1; la suite completa aggiornata
include anche v2. Per aggiungere solo v2 usare invece `extend_v2.slurm`.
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
