# AUGUstus-Training auf einem anderen Rechner

Trainiert wird der Teil von AUGUstus, der nicht Vision- oder Sprachmodell ist (Action-Head, 25,2 Mio.
Parameter), eine Epoche auf unseren CARLA-Daten. Slurm ist dafür nicht nötig.

## Voraussetzungen

| | Bedarf |
|---|---|
| GPU | 48 GB. Gemessen: 37,0 GiB Spitze bei Batch-Größe 2 (RTX PRO 6000 Blackwell) |
| RAM | mindestens 32 GB. Gemessen: 23,5 GiB |
| Platz | ca. 150 GB (Daten 128 GB, Modell 11 GB, Umgebung, Ergebnisse) |
| Software | Linux, Python 3.10, `ffmpeg`, aktueller NVIDIA-Treiber (PyTorch mit CUDA 12.8) |

FlashAttention wird nicht gebraucht, das Modell nutzt `sdpa`.

## 1. Code

```bash
git clone https://github.com/sachmii/finetuning-idp.git
cd finetuning-idp
```

Alle weiteren Befehle laufen aus diesem Ordner.

## 2. Daten und Modell kopieren

Von den Videos werden nur die drei Frontkameras gebraucht. `QUELLE` ist der Ordner auf der ProArt
(oder eine Festplatte mit derselben Struktur), `ZIEL` ein Ordner auf dem Trainingsrechner.

```bash
QUELLE=/bulk/users/swagner
ZIEL=/pfad/zum/ordner
mkdir -p "$ZIEL"

# Videos und Index (ca. 128 GB)
rsync -a --info=progress2 --prune-empty-dirs \
    --include='*/' --include='*_front.mp4' --include='*_front_left.mp4' --include='*_front_right.mp4' \
    --include='labels_index.csv' --include='rig.json' --exclude='*' \
    "$QUELLE/carla_szenarien/" "$ZIEL/carla_szenarien/"

# Ego-Labels (ca. 0,1 GB)
rsync -a --prune-empty-dirs --include='*/' --include='*_ego.csv' --exclude='*' \
    "$QUELLE/carla_szenarien_labels/" "$ZIEL/carla_szenarien_labels/"

# Modell (ca. 11 GB)
rsync -a --info=progress2 --relative "$QUELLE/models/augustus/./source" \
    "$QUELLE/models/augustus/./checkpoints/SFT" "$QUELLE/models/augustus/./backbone" "$ZIEL/augustus/"
```

## 3. Umgebung

```bash
python3.10 -m venv ~/envs/augustus
source ~/envs/augustus/bin/activate
pip install -r requirements-augustus.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

Auf der ProArt kommt PyTorch aus den Systempaketen. Die Installation in eine leere Umgebung wie oben
ist noch nicht ausprobiert. Falls beim Start ein Paket fehlt, bitte nachinstallieren und mir Bescheid
geben.

## 4. Kurzer Probelauf (100 Schritte)

```bash
python3 -u -m scripts.train_augustus \
    --model "$ZIEL/augustus" \
    --video-root "$ZIEL/carla_szenarien" \
    --label-root "$ZIEL/carla_szenarien_labels" \
    --output-dir "$ZIEL/runs/probe" \
    --gpu-memory-fraction 0.95 \
    --lm-weight 0 --limit 200 --val-step 200
```

`--gpu-memory-fraction 0.95` ist wichtig: Der Standardwert ist auf die 96-GB-Karte der ProArt
zugeschnitten und reicht auf 48 GB nicht.

Am Ende stehen die Zeit pro Schritt und der Speicherbedarf in der Ausgabe. Eine ganze Epoche hat
68.198 Schritte, damit lässt sich die Dauer abschätzen. Auf der ProArt waren es 1,3 bis 2,1 s pro
Schritt, also etwa 25 bis 40 Stunden.

## 5. Volles Training

```bash
nohup python3 -u -m scripts.train_augustus \
    --model "$ZIEL/augustus" \
    --video-root "$ZIEL/carla_szenarien" \
    --label-root "$ZIEL/carla_szenarien_labels" \
    --output-dir "$ZIEL/runs/full" \
    --gpu-memory-fraction 0.95 \
    --lm-weight 0 --val-every 5000 \
    > "$ZIEL/train-full.log" 2>&1 &

tail -f "$ZIEL/train-full.log"
```

Alle 5000 Schritte erscheint eine Zeile mit Trainings- und Validierungs-Loss. Alle 500 Schritte wird
`last.pt` gespeichert. Bricht das Training ab, denselben Befehl mit
`--resume "$ZIEL/runs/full/last.pt"` starten und die Ausgabe in eine neue Log-Datei schreiben.

## Was ich zurückbrauche

Den Ordner `runs/full` (`best.pt`, `last.pt`, `config.json`, zusammen unter 1 GB) und die Log-Datei.
