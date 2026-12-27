set -eu
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-scibert.txt
curl -fsSL --retry 4 https://raw.githubusercontent.com/xiangyi-njust/FWS/main/Dataset/Corpus_For_FWS_Recognition.csv -o fws.csv
curl -fsSL --retry 4 https://raw.githubusercontent.com/allenai/multicite/master/data/full-v20210918.json -o mc.json
mkdir -p model
for file in config.json vocab.txt pytorch_model.bin; do
  curl --retry 4 -fsSL "https://huggingface.co/allenai/scibert_scivocab_uncased/resolve/24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1/$file" -o "model/$file"
done
