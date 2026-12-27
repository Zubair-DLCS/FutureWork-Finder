set -eu
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-scibert.txt
curl -fsSL --retry 4 https://raw.githubusercontent.com/xiangyi-njust/FWS/main/Dataset/Corpus_For_FWS_Recognition.csv -o fws.csv
curl -fsSL --retry 4 https://raw.githubusercontent.com/allenai/multicite/master/data/full-v20210918.json -o mc.json
mkdir -p tiny
for file in config.json vocab.txt model.safetensors; do
  curl --retry 4 -fsSL "https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/30b0a37ccaaa32f332884b96992754e246e48c5f/$file" -o "tiny/$file"
done
sha256sum -c <<'HASHES'
508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39  tiny/config.json
7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414  tiny/model.safetensors
07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3  tiny/vocab.txt
HASHES
