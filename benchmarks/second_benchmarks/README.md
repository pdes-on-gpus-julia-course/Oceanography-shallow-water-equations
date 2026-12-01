# Benchmark CPU e GPU con flag

Quattro file operativi, nessun JSON e nessuna dipendenza da benchmark precedenti:

- benchmark.jl: misura una configurazione e un backend per processo Julia.
- suite.slurm: unico launcher; riceve le flag, genera il piano e lancia i casi.
- benchmark_data.py: genera il piano e legge i CSV; sola libreria standard Python.
- plot.py: genera i grafici, con un comando separato, anche sul PC.

Python 3.6+ sul cluster; Julia con le dipendenze del progetto. Solo per i grafici
serve Matplotlib 3.3+, installabile con:

~~~bash
python3 -m pip install -r requirements.txt
~~~

Il launcher seleziona la partizione normal di Daint e il vincolo Slurm gh&gpu:
nodi GH200 con CPU NVIDIA Grace ARM, core Neoverse-V2. Non fissa un hostname:
Slurm può assegnare qualunque nodo fisico della stessa classe. Prima di avviare
Julia controlla su ogni nodo allocato che l'architettura sia aarch64 e che
lscpu riporti Neoverse-V2; se il controllo fallisce, non avvia i benchmark.
Il risultato del controllo è stampato nel log e salvato in metadata.txt.

Il backend si seleziona con --backend cpu/gpu/both per i solver xPU.
Serial e CPU_v2 usano sempre CPU; GPU_v2 usa sempre CUDA. Su CPU il solver calcola i bordi, posta ricezioni e invii MPI,
calcola l’interno chiamando MPI.Testall tra blocchi di righe e completa gli aloni.
Su CUDA usa stream distinti per interno e bordi.
Riferimenti: [feature Slurm CSCS](https://docs.cscs.ch/running/slurm/) e
[partizioni Daint](https://docs.cscs.ch/clusters/daint/).

## Avvio da zero

Dalla root del repository, le opzioni Slurm vanno prima del file, quelle dei
benchmark dopo:

~~~bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
    benchmarks/second_benchmarks/suite.slurm \
    --solvers cpu_v2 \
    --experiments strong weak \
    --threads 1 2 4 8 \
    --ranks 1 2 4 \
    --threads-per-rank 4 \
    --nx 1024 --ny 1024 \
    --weak-nx 512 --weak-ny 512 \
    --hide-communication both \
    --steps 200 --warmup-steps 20 --warmup-runs 2 --repeats 9
~~~

Il job controlla l'intero piano prima delle misure. Ogni avvio usa una directory
nuova results/JOB_ID/ e rifiuta di sovrascrivere un job esistente:

~~~text
results/JOB_ID/
    cases.tsv       piano effettivamente eseguito
    metadata.txt    comando, risorse Slurm, macchina, commit e hash dei sorgenti
    samples.csv     una riga per ripetizione misurata
~~~

Il plotting non viene lanciato. Questi tre file non devono esistere prima
del job. Nessun dato storico, JSON o file di test è necessario per avviarlo.

## Selezione delle versioni e campagne GPU

| Flag solver | File | Backend |
| --- | --- | --- |
| serial | src/ShallowWater2D.jl | CPU seriale |
| xpu oppure base | src/ShallowWater2D_xPU_MPI.jl | CPU/CUDA |
| xpu_v1 oppure v1 | src/ShallowWater2D_xPU_MPI_v1.jl | CPU/CUDA |
| cpu_v2 oppure cpu | src/ShallowWater2D_CPU_v2.jl | Solo CPU |
| gpu_v2 oppure gpu | src/ShallowWater2D_GPU_v2.jl | Solo CUDA |
| xpu_v2 oppure v2 | src/ShallowWater2D_xPU_MPI_v2.jl | CPU/CUDA, solo su selezione esplicita |

I nomi brevi base/v1/v2 restano nei CSV per compatibilità: **v2 non indica CPU_v2
né GPU_v2**. Il backend si applica soltanto ai solver xPU. Si possono scegliere
solver esclusivi anche in una campagna mista, ad esempio --solvers cpu_v2 gpu_v2.

Confronto corrente su CPU:

~~~bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
    benchmarks/second_benchmarks/suite.slurm \
    --backend cpu --solvers serial xpu xpu_v1 cpu_v2 --serial-baseline
~~~

Confronto su GPU, con riferimento seriale CPU. Richiedere le GPU nelle opzioni
sbatch **prima** del percorso dello script; lo script controlla le risorse prima
di lanciare Julia:

~~~bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 --gpus-per-node=4 \
    benchmarks/second_benchmarks/suite.slurm \
    --backend gpu --solvers serial xpu xpu_v1 gpu_v2 \
    --experiments size strong_mpi weak_mpi --ranks 1 2 4 \
    --nx 1024 4096 --weak-nx 512 --serial-baseline
~~~

I test di thread scaling sono applicabili soltanto alle CPU e vengono omessi
con una spiegazione per i solver CUDA, anche con --experiments all. Su GPU,
strong_mpi e weak_mpi variano il numero di GPU, una per rank; --threads non è
il numero di GPU. --gpu-threads-per-rank imposta i thread host (default 1).
Il caso size usa sempre un rank, un thread host e, su CUDA, una GPU.

Il backend GPU viene sincronizzato prima e dopo il blocco cronometrato tramite
l'interfaccia del solver. La selezione del device precede le allocazioni:
con una sola GPU visibile si usa quella assegnata da Slurm; altrimenti si usa
il rank locale al nodo. Il launcher usa --gpus-per-task=1 e --gpu-bind=single:1,
abilita MPICH_GPU_SUPPORT_ENABLED e IGG_CUDAAWARE_MPI. Le run MPI su GPU
richiedono MPI CUDA-aware nell'uenv.

GPU_v2 supporta ON e OFF. ON richiede MPI e almeno due rank per tutti i solver.
Con both il punto a un rank è misurato una volta, OFF, e fornisce il riferimento
per entrambe le curve. Nei dati storici la baseline ON misurata mantiene la precedenza.

Per raccogliere CPU_v2 e GPU_v2 nello stesso formato:

~~~bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 --gpus-per-node=4 \
    benchmarks/second_benchmarks/suite.slurm \
    --solvers cpu_v2 gpu_v2 --experiments size strong_mpi \
    --nx 1024 4096 --ranks 1 2 4 \
    --threads-per-rank 4 --gpu-threads-per-rank 1 --serial-baseline
~~~

I grafici runtime possono già mostrare entrambe le versioni, con risorse e
backend distinti. Un grafico dedicato al rapporto CPU_v2/GPU_v2 e alla scelta
delle risorse CPU equivalenti resta un lavoro successivo. Per misurare xPU su
entrambi i backend nella stessa campagna usare --backend both.

L'ingresso slurm/benchmark.slurm inoltra le stesse flag alla suite corrente;
il vecchio primo argomento cpu/gpu è accettato come --backend. I vecchi script
in first_benchmarks rimangono storici e non sono usati dal launcher corrente.

## Ispezione senza lanciare benchmark

~~~bash
bash benchmarks/second_benchmarks/suite.slurm --help

bash benchmarks/second_benchmarks/suite.slurm \
    --solvers cpu_v2 --experiments strong_threads \
    --nx 512 1024 --threads 1 2 4 --dry-run
~~~

Questi comandi non richiedono Slurm, Julia o risultati esistenti e non scrivono
campioni. In alternativa, anche su Windows:

~~~bash
python3 benchmarks/second_benchmarks/benchmark_data.py plan --help
python3 benchmarks/second_benchmarks/benchmark_data.py plan --dry-run --solvers cpu_v2 --experiments strong_threads --nx 512 1024 --threads 1 2 4
~~~

## Flag dei benchmark

| Flag | Significato e default |
| --- | --- |
| --solvers | serial, xpu/base, xpu_v1/v1, cpu_v2/cpu, gpu_v2/gpu, xpu_v2/v2; maiuscole accettate. Default: serial+xpu+xpu_v1+CPU_v2 su CPU, +GPU_v2 su GPU, entrambe con backend both. xPU_v2 solo esplicito |
| --backend cpu / gpu / both | Backend dei solver xPU; default cpu. I solver esclusivi conservano il proprio backend |
| --experiments | size, strong_threads, strong_mpi, weak_threads, weak_mpi; default all |
| --experiments strong / weak | Seleziona entrambe le varianti thread e MPI |
| --threads | Thread per il test su un solo rank; default 1 2 4 8 16 32 64 72 |
| --ranks | Processi MPI; default CPU 1 2 4 8 16 32 64, GPU 1 2 4; su CUDA un rank per GPU |
| --threads-per-rank | Thread fissi nelle prove MPI su CPU; default 4 |
| --gpu-threads-per-rank | Thread host nelle prove MPI su GPU; default 1 |
| --nx / --ny | Elenchi delle griglie per size e strong; ny omesso significa griglie quadrate |
| --strong-nx / --strong-ny | Griglie strong specifiche, separate da quelle di size |
| --weak-nx / --weak-ny | Griglia di partenza per worker nel weak scaling; default 512×512 |
| --grid-mode paired | Abbina nx e ny per posizione, oppure tiene fissa la lista lunga 1; default |
| --grid-mode product | Prodotto cartesiano di tutti i valori nx e ny |
| --weak-shape balanced | Aumenta entrambe le dimensioni, fattorizzando i worker; default |
| --weak-shape x / y | Aumenta solo la dimensione selezionata |
| --hide-communication off / on / both | Nessun hiding, solo hiding, oppure entrambe le configurazioni; default off |
| --hide-communication | Senza valore equivale a on |
| --no-hide-communication | Equivale a off |
| --boundary-width BX BY | Larghezze esplicite; altrimenti default del solver: xpu/base (8,2), altri (2,2) |
| --mpi / --no-mpi | Default MPI anche a un rank; --no-mpi è per size/thread scaling |
| --serial-baseline | Aggiunge una misura seriale per ogni griglia globale usata, anche rettangolare |
| --steps | Passi cronometrati; default 200 |
| --warmup-steps | Passi iniziali esclusi dal timer in ogni run; default 20 |
| --warmup-runs | Run complete scartate prima delle ripetizioni; default 2 |
| --repeats | Ripetizioni misurate; default 9, minimo 4 |
| --case | circular_dam_break (default), planar_dam_break, lake_rest |
| --cfl / --lx / --ly | CFL e dimensioni fisiche; default 0.5, 20, 20 |
| --uenv / --view | Ambiente Daint; default julia/26.3:v1 e juliaup |
| --skip-invalid | Salta esplicitamente le decomposizioni impossibili, elencandone le ragioni |
| --dry-run | Stampa il piano senza scrivere file né eseguire benchmark |

Se --nx non è specificato, size usa 128,256,512,1024,2048,4096 e strong usa
4096×4096. --nx cambia entrambi; --strong-nx permette di separarli. Ad esempio:

~~~bash
# Size su tre griglie; strong solo su 2048².
# Aggiungere le altre flag desiderate al comando sbatch.
--nx 128 256 512 --strong-nx 2048

# Rettangoli 256×512 e 512×1024.
--nx 256 512 --ny 512 1024

# Quattro rettangoli, tutte le combinazioni.
--nx 256 512 --ny 512 1024 --grid-mode product
~~~

Quando si specifica --strong-nx senza --strong-ny, le griglie strong sono
quadrate, indipendentemente dalla lista --ny di size.

Per misurare solo il caso a un processo scegliere
--experiments strong_threads weak_threads. Per i soli processi MPI scegliere
--experiments strong_mpi weak_mpi. Il seriale, quando incluso in --solvers,
partecipa a size; --serial-baseline aggiunge le baseline anche per le griglie
usate dagli altri esperimenti. Non ripete una baseline seriale già nel piano.

Il solver xpu/base richiede ny divisibile per i rank. xPU_v1, CPU_v2, GPU_v2
e xPU_v2 supportano blocchi
non uniformi, ma hanno limiti minimi locali; il hiding richiede ulteriore
spazio interno. Il planner rifiuta questi errori prima di eseguire il solver.
Controlla anche che rank e thread rientrino nell'allocazione Slurm. Per cambiare
nodi, CPU riservate, account o durata si usano le normali opzioni sbatch.

## Plot separati, sul cluster o sul PC

È sufficiente copiare il solo samples.csv. Non servono metadata.txt, cases.tsv
o JSON. Dal repository sul PC o sul cluster:

~~~bash
python3 benchmarks/second_benchmarks/plot.py \
    benchmarks/second_benchmarks/results/JOB_ID/samples.csv
~~~

Il comando salva PNG e PDF in results/JOB_ID/plots/. Riconosce le misure
disponibili: non richiede che siano stati eseguiti tutti gli esperimenti o tutti
i solver. I gruppi non disponibili vengono segnalati e saltati.

~~~bash
# Solo runtime, nessuno speedup.
python3 benchmarks/second_benchmarks/plot.py benchmarks/second_benchmarks/results/JOB_ID/samples.csv --plots runtime

# Strong scaling: speedup e runtime.
python3 benchmarks/second_benchmarks/plot.py benchmarks/second_benchmarks/results/JOB_ID/samples.csv --plots strong

# Selezione esplicita, solo PNG, percorso di output personalizzato.
python3 benchmarks/second_benchmarks/plot.py benchmarks/second_benchmarks/results/JOB_ID/samples.csv \
    --plots strong_mpi_runtime serial_speedup_mpi --formats png --out figures
~~~

Sostituire JOB_ID con il numero del job, oppure usare direttamente il percorso
del CSV copiato sul proprio computer.

Le flag del plotter sono:

| Flag | Significato |
| --- | --- |
| --plots all | Tutti i grafici ricavabili dai dati; default |
| --plots runtime | size e i quattro runtime strong/weak |
| --plots strong / weak | Speedup/efficienza e runtime dei rispettivi test |
| --plots speedup / efficiency / serial | Solo la famiglia selezionata |
| --plots NOME ... | Selezione precisa tra gli undici nomi elencati sotto |
| --solvers | Selezione con gli stessi nomi/alias del planner; conserva i riferimenti seriali per i rapporti |
| --backend cpu / gpu / both | Filtro del backend; default both; conserva il riferimento seriale CPU anche per i confronti GPU |
| --hide-communication off / on / both | Filtro; default both |
| --threads-per-rank | Filtro per il confronto MPI con il seriale |
| --formats png pdf svg | Formati da salvare; default png pdf |
| --out | Cartella destinazione; default plots/ accanto al CSV |
| --replace | Consente di aggiornare i grafici selezionati già esistenti |

Nomi precisi: size, strong_threads, strong_mpi, weak_threads, weak_mpi,
strong_threads_runtime, strong_mpi_runtime, weak_threads_runtime,
weak_mpi_runtime, serial_speedup_threads, serial_speedup_mpi.

I runtime sono mediane del tempo dei passi selezionati, in secondi. I grafici
normalizzati richiedono un baseline a un worker; se la lista non contiene 1,
restano disponibili i runtime e i confronti con il seriale. Per questi ultimi
serve una run seriale con la stessa identica griglia, caso, CFL, dominio e
protocollo: --serial-baseline può misurare i riferimenti necessari.

Le curve distinguono solver, backend CPU/CUDA e hiding on/off.
Le legende indicano esplicitamente hiding ON/OFF: le curve ON sono tratteggiate,
le curve OFF continue. I riferimenti ideale/seriale sono puntinati.
Nei grafici MPI, per le curve CUDA il numero di rank coincide con il numero di GPU.
Lo speedup strong usa la baseline dello stesso solver/backend; i confronti col
seriale usano il riferimento CPU sulla stessa griglia.
Le curve hiding on/off sono distinte. Più griglie strong o weak producono
pannelli separati; i grafici rispetto al seriale hanno linee per griglia e
pannelli per solver/configurazione. I marker sono misure effettive; le linee
sono guide visive. Non vengono inventati punti o interpolati campioni.

## Riprodurre la campagna già presente

La campagna storica contiene **114 configurazioni**:
serial/base/v1/v2; size 128²..4096²; strong 4096²; weak 512² celle per worker;
thread 1..72, rank 1..64 con 4 thread/rank; hiding off; circular_dam_break;
200 passi, 20 di warm-up, 2 run scartate, 9 ripetizioni.

~~~bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
    benchmarks/second_benchmarks/suite.slurm \
    --backend cpu --solvers serial xpu xpu_v1 xpu_v2
~~~

Il default corrente sostituisce la vecchia xPU_v2 con CPU_v2: non riproduce
quella campagna. I dati storici v2 identificano sempre ShallowWater2D_xPU_MPI_v2.jl.

Ogni nuovo job rimane separato: non aggiunge righe né sovrascrive campagne
precedenti. Il dataset storico combinato è in results/5469044/samples.csv:
**1026 campioni originali**, provenienti dai job 5463815, 5468869 e 5469044.
Il suo metadata.txt conserva la provenienza in testo, senza essere letto dal
codice. I CSV storici a 15 e 25 colonne restano supportati senza modificarli;
sono campagne CPU. I nuovi CSV hanno 27 colonne, aggiungendo backend e gpus.
Il backend entra nell’identità delle serie: CPU e GPU non vengono aggregati.

## Misurazione e limiti

Ogni configurazione usa un processo Julia nuovo, poi riusa i buffer. Ogni run
riparte dallo stato iniziale. Il timer include CFL, evoluzione e MPI, esclude
reset, diagnostica, I/O e barriera iniziale; si prende il massimo dei rank MPI.
OpenBLAS/OpenMP sono limitati a un thread. Il driver controlla profondità e
volume. Con i warm-up di default la compilazione è riscaldata; azzerando i
warm-up può entrare nel tempo misurato.

Il CSV nuovo registra anche backend, numero di GPU, MPI, hiding, larghezze dei bordi, caso, griglia base
weak, CFL e dominio. I quartili usano interpolazione inclusiva. Le fasce dei
rapporti mantengono fisso il baseline mediano, senza propagarne l'incertezza.
Le ripetizioni interne a un job non stimano la variabilità tra allocazioni.
Per confronti significativi mantenere anche hardware, Julia/MPI e dipendenze
coerenti: metadata.txt e il log Slurm aiutano a verificarli.

La prima campagna in ../first_benchmarks/ rimane separata e invariata.


## Campagna finale su Daint

Dalla root del repository, su un login node:

~~~bash
bash benchmarks/second_benchmarks/final_campaign.sh cpu --dry-run
bash benchmarks/second_benchmarks/final_campaign.sh gpu --dry-run
bash benchmarks/second_benchmarks/final_campaign.sh cpu
bash benchmarks/second_benchmarks/final_campaign.sh gpu
~~~

Ogni comando di invio crea prima un job di validazione su due nodi (4 rank, campi e
aloni confrontati col seriale, ON e OFF). I benchmark dipendono dal successo
del rispettivo job. Per un account diverso impostare SLURM_ACCOUNT.
Il launcher stampa ID e nomi dei job. Ogni CSV appartiene a una singola allocazione.
I job di posizionamento e ibridi si confrontano tramite runtime assoluto.

Il launcher riserva una porzione di socket compatibile con i thread e restringe
ogni processo prima dell’avvio di Julia a core di un solo dominio NUMA misurato
da sysfs. La maschera di ogni rank è nel log. Sulle GPU riserva un socket per
rank e richiede un device per task. Il limite di rank per nodo determina un
numero esatto di nodi per ogni step. Nei job placement si impongono 1, 2 e 4
nodi a parità di 4 rank totali. Le griglie ibride 4032 e 8064 sono divisibili
anche per i 72 rank della decomposizione a slab.

Per i plot con più rank e un solo punto OFF a un rank usare il plotter corrente:

~~~bash
python3 benchmarks/second_benchmarks/plot.py benchmarks/second_benchmarks/results/JOB_ID/samples.csv
~~~


Per ispezionare l’overlap CUDA/MPI sulla timeline, con Nsight Systems (nsys)
disponibile nella view del job, inviare una misura breve separata:

~~~bash
SWE_TRACE_GPU=1 SWE_NUMA=1 SWE_RANKS_PER_NODE=4 \
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 -N1 --gpus-per-node=4 \
    benchmarks/second_benchmarks/suite.slurm --backend gpu --solvers gpu_v2 \
    --experiments strong_mpi --strong-nx 8192 --ranks 4 --hide-communication both \
    --steps 20 --warmup-steps 5 --warmup-runs 1 --repeats 4
~~~

Aprire i file trace-CASE-RANK.nsys-rep accanto al CSV. Confrontare nello stesso rank
l’intervallo dei kernel interni di flusso e profondità con quello di pack, MPI
e unpack. La durata di una chiamata MPI può includere attese. Usare le campagne
senza profiler per il confronto dei tempi.

Per confrontare insieme i solver misurati in job separati, passare il primo CSV
come argomento e gli altri con `--also CSV2 CSV3 --out CARTELLA`. Usare job
con lo stesso protocollo e la stessa politica di posizionamento. Tenere i tre
job placement separati, perché misurano gli stessi rank su numeri di nodi diversi.
