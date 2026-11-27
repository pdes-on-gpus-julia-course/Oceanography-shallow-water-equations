# Recupero temporaneo del job 5463815

Il job originale aveva un limite di **4 ore**. Ha completato 36 configurazioni
(324 campioni), poi scritto 2 dei 9 campioni di strong_threads/v1 a 16 thread.
Restano 42 configurazioni, includendo quella parziale da ripetere integralmente.
Lo script di pianificazione/unione usa solo la libreria standard ed è compatibile
con Python 3.6, presente come `python3` sul cluster.

## Lancio su Daint

Dalla root della stessa repo sul cluster, conservando la cartella originale
`benchmarks/second_benchmarks/results/5463815` e l'ambiente Julia già utilizzato:

```bash
sbatch --uenv-passthrough=ignore benchmarks/second_benchmarks/recover_5463815.slurm
```

L'array contiene 11 job, con concorrenza massima 1 e **4 ore per ciascun job**:

| Indice | Configurazioni |
| --- | --- |
| 0 | strong/weak v1 a 16 thread (2 punti) |
| 1–3 | strong/weak base e v1 a 32, 64, 72 thread (4 punti per job) |
| 4–10 | strong/weak base e v1 a 1, 2, 4, 8, 16, 32, 64 rank MPI; 4 thread/rank (4 punti per job) |

Il job permette qualsiasi nodo Daint GH200 con lo stesso hardware originale:
288 CPU, nodo esclusivo, tutta la memoria, nessun SMT, stesso binding e
distribuzione degli step. Non impone il nodo fisico nid006496; ogni elemento
dell'array può ricevere un nodo diverso, registrato nei metadati.
Restano invariati 200 passi misurati, 20 passi di warm-up per run, 2 run scartate,
9 ripetizioni, driver Julia e impostazioni CPU/MPI. Ogni punto riparte in un
processo Julia nuovo, esattamente come nella suite originale.

Prima di misurare si verificano sorgenti contro il commit originale, driver,
Project, Julia 1.12.7, CPU neoverse-v2 e CRAY MPICH 8.1.32.110. I confronti dei
file ignorano solo la differenza CRLF/LF introdotta dal trasferimento Windows.
Il commit attuale può differire, purché i sorgenti misurati siano identici.
Non eseguire aggiornamenti dei pacchetti: l'originale non ha salvato un Manifest,
quindi non possiamo verificare tutte le versioni delle dipendenze del vecchio job.
Si conserva lo stesso hardware, ma un nuovo job non riproduce lo stato termico
o il rumore di sistema dell'allocazione precedente.

Output separati, senza modificare il CSV originale:
`benchmarks/second_benchmarks/results/recovery_5463815/<array-id>_<indice>/samples.csv`.
Ogni cartella conserva metadati, hardware, casi eseguiti e script.
I log sono `swe_recover.<array-id>_<indice>.out/.err` nella root.

Per controllare il piano senza eseguire Julia:

```bash
python3 benchmarks/second_benchmarks/recover_5463815.py plan
python3 benchmarks/second_benchmarks/recover_5463815.py plan --group 0
```

## Unione dopo il completamento dei job

Sostituire `1234567` con l'ID dell'array restituito da sbatch:

```bash
python3 benchmarks/second_benchmarks/recover_5463815.py merge \
  benchmarks/second_benchmarks/results/recovery_5463815/1234567_*/samples.csv \
  --out benchmarks/second_benchmarks/results/completed_5463815/samples.csv

python3 benchmarks/second_benchmarks/plot.py \
  benchmarks/second_benchmarks/results/completed_5463815/samples.csv
```

L'unione conserva i 324 campioni completi originali e usa i 378 nuovi campioni.
Esclude i 2 vecchi campioni del punto parziale: totale **702 righe / 78 punti**.
Rifiuta punti mancanti, duplicati, protocolli diversi, campioni incompleti e
output già esistenti. Crea anche `samples.provenance.csv` con la provenienza
di ogni punto: i risultati appartengono alla stessa campagna, ma a job diversi.
Prima di usarli, controllare anche i log e le informazioni di placement.

Se un elemento dell'array fallisce, rilanciare solo quell'indice, per esempio:

```bash
sbatch --uenv-passthrough=ignore --array=7 benchmarks/second_benchmarks/recover_5463815.slurm
```

Per l'unione passare esplicitamente i CSV completi degli indici riusciti e
quello del nuovo job, escludendo il CSV incompleto o sostituito. Non passare
due tentativi dello stesso indice. Non modificare l'originale durante il recupero.

Questi tre file `recover_5463815.slurm`, `recover_5463815.py` e questo documento
sono dedicati a questa operazione e possono essere eliminati dopo il recupero.
La suite permanente non è stata modificata; il suo limite andrà aumentato
se si vorrà rilanciare la campagna intera in un unico job.
